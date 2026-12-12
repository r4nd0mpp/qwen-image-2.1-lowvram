"""
Phase 3D: Streaming INT8 ConvRot Qwen3-VL-8B Text Encoder with Persistent Disk Caching.

Streams all 36 decoder layers of `text_encoders/qwen3vl_8b_int8_convrot.safetensors`
(~184 MiB/layer) via NVMe O_DIRECT -> 4-slot Pinned Host RAM -> 2-slot VRAM ring buffer,
reusing our exact `ConvRotInt8Engine` kernel.
- Handles ConvRot-256 un-rotation on `embed_tokens` lookup (reads only prompt rows from disk).
- Bypasses final RMSNorm (matches Qwen-Image-2.1 training: pre-norm layer-35 residual output).
- Drops leading system-prompt tokens exactly as in `QwenImage21Pipeline._get_qwen_prompt_embeds`.
- Caches prompt embeddings to disk (`outputs/prompt_cache/<sha256>.pt`) for instant reuse.
"""

import hashlib
import json
import os
import struct
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.arena_streamer import ALIGN, DTYPE_MAP, StaticArenaStreamer, _align_up
from src.convrot_int8 import ConvRotInt8Engine, build_regular_hadamard
from src.dit_engine import _linear_from_quantized, rms_norm

SYS_PROMPT = "Comprehend and analyze the provided prompt."
PROMPT_TEMPLATE_T2I = (
    f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
PROMPT_TEMPLATE_TI2I = (
    f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
    "<|im_start|>user\n<image1><|vision_start|>{image_pads}<|vision_end|>{prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
IMAGE_TOKEN_ID = 151655


def pack_text_encoder_to_arena(safetensors_path: str, out_dir: str, num_layers: int = 36) -> str:
    """One-time offline packer for `qwen3vl_8b_int8_convrot.safetensors` -> 4K-aligned 36-layer arena."""
    os.makedirs(out_dir, exist_ok=True)
    with open(safetensors_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        hdr.pop("__metadata__", None)
        data_base = 8 + hdr_len

        layers_meta: List[List[Tuple[str, str, List[int], int, int]]] = [[] for _ in range(num_layers)]
        for k, v in sorted(hdr.items()):
            if k.startswith("model.layers."):
                parts = k.split(".")
                lidx = int(parts[2])
                subkey = ".".join(parts[3:])
                if subkey.endswith(".comfy_quant"):
                    continue
                s0, s1 = v["data_offsets"]
                layers_meta[lidx].append((subkey, v["dtype"], v["shape"], s0, s1))

        layout = []
        cur_off = 0
        for subkey, dt, sh, s0, s1 in layers_meta[0]:
            cur_off = _align_up(cur_off, 256)
            nbytes = s1 - s0
            layout.append({"name": subkey, "dtype": dt, "shape": sh, "offset": cur_off, "nbytes": nbytes})
            cur_off += nbytes
        block_stride = _align_up(cur_off, ALIGN)

        arena_path = os.path.join(out_dir, "qwen3vl_layers_arena.bin")
        buf = bytearray(block_stride)
        with open(arena_path, "wb") as out_f:
            for lidx in range(num_layers):
                for item, (subkey, dt, sh, s0, s1) in zip(layout, layers_meta[lidx]):
                    assert item["name"] == subkey and item["nbytes"] == (s1 - s0)
                    f.seek(data_base + s0)
                    raw = f.read(s1 - s0)
                    off = item["offset"]
                    buf[off : off + len(raw)] = raw
                out_f.write(buf)
            out_f.flush()
            os.fsync(out_f.fileno())

        # Store embed_tokens metadata so we can seek only needed rows on demand (0 RAM overhead!)
        emb_w = hdr["model.embed_tokens.weight"]
        emb_s = hdr["model.embed_tokens.weight_scale"]
        embed_meta = {
            "safetensors_path": os.path.abspath(safetensors_path),
            "data_base": data_base,
            "weight_offset": emb_w["data_offsets"][0],
            "weight_shape": emb_w["shape"],
            "scale_offset": emb_s["data_offsets"][0],
            "scale_shape": emb_s["shape"],
        }

    manifest = {
        "num_blocks": num_layers,
        "block_stride": block_stride,
        "layout": layout,
        "arena_file": "qwen3vl_layers_arena.bin",
        "embed_meta": embed_meta,
    }
    manifest_path = os.path.join(out_dir, "qwen3vl_layers_manifest.json")
    with open(manifest_path, "w") as mf:
        json.dump(manifest, mf, indent=2)
    return manifest_path


def _apply_rope_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Standard Qwen3 / Llama half-split RoPE. x: [B, H, S, D], cos/sin: [1, 1, S, D]."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


class Qwen3VLStreamingTextEncoder:
    def __init__(
        self,
        manifest_path: str,
        tokenizer_dir: str,
        cache_dir: str = "outputs/prompt_cache",
        device: str = "cuda:0",
        host_ring_slots: int = 4,
    ):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.manifest_path = manifest_path
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        with open(manifest_path) as f:
            self.manifest = json.load(f)

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        # Derive exact drop_idx from tokenized system message (matches QwenImage21Pipeline)
        sys_str = f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
        self.drop_idx = len(self.tokenizer.encode(sys_str, add_special_tokens=False))

        self.num_heads = 32
        self.num_kv_heads = 8
        self.head_dim = 128
        self.hidden_size = 4096
        self.rope_theta = 5000000.0
        self.host_ring_slots = host_ring_slots

    def _lookup_embed_tokens(self, token_ids: List[int]) -> torch.Tensor:
        """Read only needed rows of ConvRot-256 INT8 embed_tokens from safetensors and un-rotate by H_256."""
        em = self.manifest["embed_meta"]
        dim = em["weight_shape"][1]
        rows_i8 = torch.empty((len(token_ids), dim), dtype=torch.int8)
        rows_sc = torch.empty((len(token_ids), 1), dtype=torch.float32)

        with open(em["safetensors_path"], "rb") as f:
            for idx, tid in enumerate(token_ids):
                f.seek(em["data_base"] + em["weight_offset"] + tid * dim)
                rows_i8[idx] = torch.frombuffer(bytearray(f.read(dim)), dtype=torch.int8)
                f.seek(em["data_base"] + em["scale_offset"] + tid * 4)
                rows_sc[idx] = torch.frombuffer(bytearray(f.read(4)), dtype=torch.float32)

        # Dequantize and un-rotate by H_256 (H_256 is symmetric orthogonal: H_256^-1 == H_256)
        e = (rows_i8.to(self.device).float() * rows_sc.to(self.device)).view(-1, dim // 256, 256)
        h256 = build_regular_hadamard(256, device=self.device, dtype=torch.float32)
        e_unrot = (e @ h256).view(1, len(token_ids), dim).to(self.dtype)
        return e_unrot

    def _build_rope_1d(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32) / self.head_dim)
        )
        pos = torch.arange(seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]

    def _convrot_linear_padded(
        self, convrot: ConvRotInt8Engine, x_2d: torch.Tensor, w_i8: torch.Tensor, w_scale: torch.Tensor
    ) -> torch.Tensor:
        """Pad M to multiple of 16 for sm_86 torch._int_mm, run ConvRot INT8, slice back."""
        M, K = x_2d.shape
        pad = (16 - (M % 16)) % 16
        if M < 16:
            pad = 16 - M
        x_in = F.pad(x_2d, (0, 0, 0, pad)) if pad else x_2d
        y = convrot.linear(x_in, w_i8, w_scale)
        return y[:M] if pad else y

    @torch.inference_mode()
    def encode_prompt(self, prompt: str, use_cache: bool = True) -> Tuple[torch.Tensor, float, bool]:
        """Encode prompt -> [1, L_kept, 4096] bf16 (on CPU for clean VRAM handoff). Returns (embeds, elapsed_s, cache_hit)."""
        key = hashlib.sha256(f"qwen3vl_v1|{prompt}".encode("utf-8")).hexdigest()[:16]
        cache_path = os.path.join(self.cache_dir, f"{key}.pt")
        if use_cache and os.path.exists(cache_path):
            t0 = time.perf_counter()
            emb = torch.load(cache_path, map_location="cpu", weights_only=True)
            return emb, time.perf_counter() - t0, True

        t0 = time.perf_counter()
        formatted = PROMPT_TEMPLATE_T2I.format(prompt if prompt else " ")
        token_ids = self.tokenizer.encode(formatted, add_special_tokens=False)
        S = len(token_ids)

        h = self._lookup_embed_tokens(token_ids)  # [1, S, 4096] bf16
        cos, sin = self._build_rope_1d(S)

        streamer = StaticArenaStreamer(self.manifest_path, device=str(self.device), host_ring_slots=self.host_ring_slots)
        convrot = ConvRotInt8Engine(device=self.device, dtype=self.dtype)

        # Pad length for _int_mm (requires M >= 16 and M % 8 == 0)
        M_pad = ((S + 15) // 16) * 16
        pad_n = M_pad - S

        try:
            for _, blk in streamer.stream_blocks():
                # --- Self-Attention ---
                h_norm = rms_norm(h, blk["input_layernorm.weight"], eps=1e-6)
                x_in = F.pad(h_norm.view(S, self.hidden_size), (0, 0, 0, pad_n)) if pad_n else h_norm.view(S, self.hidden_size)
                xq, xs = convrot.quantize_convrot_256(x_in)

                q = _linear_from_quantized(xq, xs, blk["self_attn.q_proj.weight"], blk["self_attn.q_proj.weight_scale"], self.dtype)[:S]
                k = _linear_from_quantized(xq, xs, blk["self_attn.k_proj.weight"], blk["self_attn.k_proj.weight_scale"], self.dtype)[:S]
                v = _linear_from_quantized(xq, xs, blk["self_attn.v_proj.weight"], blk["self_attn.v_proj.weight_scale"], self.dtype)[:S]

                q = q.view(1, S, self.num_heads, self.head_dim)
                k = k.view(1, S, self.num_kv_heads, self.head_dim)
                v = v.view(1, S, self.num_kv_heads, self.head_dim)

                q = rms_norm(q, blk["self_attn.q_norm.weight"], eps=1e-6).transpose(1, 2)
                k = rms_norm(k, blk["self_attn.k_norm.weight"], eps=1e-6).transpose(1, 2)
                v = v.transpose(1, 2)

                q = _apply_rope_1d(q, cos, sin)
                k = _apply_rope_1d(k, cos, sin)

                # Expand GQA 8 -> 32 heads
                k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
                v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                attn_out = attn_out.transpose(1, 2).reshape(S, self.hidden_size)
                o_out = self._convrot_linear_padded(convrot, attn_out, blk["self_attn.o_proj.weight"], blk["self_attn.o_proj.weight_scale"])
                h = h + o_out.view(1, S, self.hidden_size)

                # --- SwiGLU MLP ---
                h_norm2 = rms_norm(h, blk["post_attention_layernorm.weight"], eps=1e-6)
                x_in2 = F.pad(h_norm2.view(S, self.hidden_size), (0, 0, 0, pad_n)) if pad_n else h_norm2.view(S, self.hidden_size)
                xq2, xs2 = convrot.quantize_convrot_256(x_in2)
                gate = _linear_from_quantized(xq2, xs2, blk["mlp.gate_proj.weight"], blk["mlp.gate_proj.weight_scale"], self.dtype)[:S]
                up = _linear_from_quantized(xq2, xs2, blk["mlp.up_proj.weight"], blk["mlp.up_proj.weight_scale"], self.dtype)[:S]
                mid = F.silu(gate) * up
                down = self._convrot_linear_padded(convrot, mid, blk["mlp.down_proj.weight"], blk["mlp.down_proj.weight_scale"])
                h = h + down.view(1, S, self.hidden_size)

            torch.cuda.current_stream(self.device).wait_stream(streamer.comp_stream)
            torch.cuda.synchronize(self.device)
        finally:
            streamer.close()
            del convrot
            torch.cuda.empty_cache()

        # Pre-final-norm output, drop leading system prompt tokens
        emb = h[:, self.drop_idx :, :].contiguous().cpu()
        if use_cache:
            torch.save(emb, cache_path)
        return emb, time.perf_counter() - t0, False

    def _build_mrope_3d(
        self,
        token_ids: List[int],
        grid_thw: torch.Tensor,
        text_encoder_config_path: str,
        x_ref: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build exact Qwen3-VL interleaved 3D M-RoPE (cos, sin) for TI2I sequences."""
        from transformers import Qwen3VLConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

        S = len(token_ids)
        vis_indices = [i for i, tid in enumerate(token_ids) if tid == IMAGE_TOKEN_ID]
        pos = torch.zeros((3, 1, S), dtype=torch.long, device=self.device)
        if not vis_indices:
            seq = torch.arange(S, dtype=torch.long, device=self.device)
            pos[0, 0] = seq
            pos[1, 0] = seq
            pos[2, 0] = seq
        else:
            vis_start = vis_indices[0]
            vis_end = vis_indices[-1] + 1
            llm_h = int(grid_thw[0, 1].item()) // 2
            llm_w = int(grid_thw[0, 2].item()) // 2
            # Prefix text tokens
            if vis_start > 0:
                pre = torch.arange(vis_start, dtype=torch.long, device=self.device)
                pos[:, 0, :vis_start] = pre.unsqueeze(0)
            # 2D spatial grid for image tokens
            h_grid = torch.arange(llm_h, dtype=torch.long, device=self.device).unsqueeze(1).expand(llm_h, llm_w).reshape(-1)
            w_grid = torch.arange(llm_w, dtype=torch.long, device=self.device).unsqueeze(0).expand(llm_h, llm_w).reshape(-1)
            pos[0, 0, vis_start:vis_end] = vis_start
            pos[1, 0, vis_start:vis_end] = vis_start + h_grid
            pos[2, 0, vis_start:vis_end] = vis_start + w_grid
            # Suffix text tokens
            st_idx = vis_start + max(llm_h, llm_w)
            rem = S - vis_end
            if rem > 0:
                suf = torch.arange(rem, dtype=torch.long, device=self.device) + st_idx
                pos[:, 0, vis_end:] = suf.unsqueeze(0)

        cfg = Qwen3VLConfig.from_json_file(text_encoder_config_path)
        rotary = Qwen3VLTextRotaryEmbedding(config=cfg.text_config).to(self.device)
        cos, sin = rotary(x_ref, pos)
        return cos.unsqueeze(1), sin.unsqueeze(1)

    @torch.inference_mode()
    def encode_prompt_ti2i(
        self,
        prompt: str,
        image,
        text_encoder_config_path: str,
        use_cache: bool = True,
        max_pixels: int = 512 * 512,
    ) -> Tuple[torch.Tensor, float, bool]:
        """
        True Qwen3-VL Vision-Encoder TI2I encoding:
        1. Runs `model.visual.*` (~1.07 GiB VRAM) to get `image_embeds` + 3 DeepStack tensors, then unloads vision tower.
        2. Streams all 36 ConvRot-INT8 text layers with 3D M-RoPE + DeepStack injection at layers 0, 1, 2.
        Returns `(embeds [1, L_kept, 4096] bf16 on CPU, elapsed_s, cache_hit)`.
        """
        from src.vision_encoder import encode_vision_tokens

        img_rgb = image.convert("RGB")
        img_hash = hashlib.sha256(img_rgb.tobytes()).hexdigest()[:16]
        key = hashlib.sha256(f"qwen3vl_ti2i_v1|{img_hash}|{max_pixels}|{prompt}".encode("utf-8")).hexdigest()[:16]
        cache_path = os.path.join(self.cache_dir, f"{key}.pt")
        if use_cache and os.path.exists(cache_path):
            t0 = time.perf_counter()
            emb = torch.load(cache_path, map_location="cpu", weights_only=True)
            return emb, time.perf_counter() - t0, True

        t0 = time.perf_counter()
        st_path = self.manifest["embed_meta"]["safetensors_path"]
        image_embeds, deepstack_features, grid_thw = encode_vision_tokens(
            st_path,
            text_encoder_config_path,
            img_rgb,
            device=str(self.device),
            max_pixels=max_pixels,
        )
        n_vis = int(image_embeds.shape[0])
        formatted = PROMPT_TEMPLATE_TI2I.format(image_pads="<|image_pad|>" * n_vis, prompt=prompt)
        token_ids = self.tokenizer.encode(formatted, add_special_tokens=False)
        S = len(token_ids)

        h = self._lookup_embed_tokens(token_ids)  # [1, S, 4096] bf16
        vis_mask = torch.tensor([tid == IMAGE_TOKEN_ID for tid in token_ids], dtype=torch.bool, device=self.device)
        if int(vis_mask.sum().item()) != n_vis:
            raise ValueError(f"Vision token count mismatch: mask={int(vis_mask.sum().item())} vs embeds={n_vis}")
        h[0, vis_mask, :] = image_embeds.to(device=self.device, dtype=self.dtype)

        cos, sin = self._build_mrope_3d(token_ids, grid_thw, text_encoder_config_path, h)

        streamer = StaticArenaStreamer(self.manifest_path, device=str(self.device), host_ring_slots=self.host_ring_slots)
        convrot = ConvRotInt8Engine(device=self.device, dtype=self.dtype)
        M_pad = ((S + 15) // 16) * 16
        pad_n = M_pad - S

        try:
            for layer_idx, blk in streamer.stream_blocks():
                h_norm = rms_norm(h, blk["input_layernorm.weight"], eps=1e-6)
                x_in = F.pad(h_norm.view(S, self.hidden_size), (0, 0, 0, pad_n)) if pad_n else h_norm.view(S, self.hidden_size)
                xq, xs = convrot.quantize_convrot_256(x_in)

                q = _linear_from_quantized(xq, xs, blk["self_attn.q_proj.weight"], blk["self_attn.q_proj.weight_scale"], self.dtype)[:S]
                k = _linear_from_quantized(xq, xs, blk["self_attn.k_proj.weight"], blk["self_attn.k_proj.weight_scale"], self.dtype)[:S]
                v = _linear_from_quantized(xq, xs, blk["self_attn.v_proj.weight"], blk["self_attn.v_proj.weight_scale"], self.dtype)[:S]

                q = q.view(1, S, self.num_heads, self.head_dim)
                k = k.view(1, S, self.num_kv_heads, self.head_dim)
                v = v.view(1, S, self.num_kv_heads, self.head_dim)

                q = rms_norm(q, blk["self_attn.q_norm.weight"], eps=1e-6).transpose(1, 2)
                k = rms_norm(k, blk["self_attn.k_norm.weight"], eps=1e-6).transpose(1, 2)
                v = v.transpose(1, 2)

                q = _apply_rope_1d(q, cos, sin)
                k = _apply_rope_1d(k, cos, sin)

                k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
                v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                attn_out = attn_out.transpose(1, 2).reshape(S, self.hidden_size)
                o_out = self._convrot_linear_padded(convrot, attn_out, blk["self_attn.o_proj.weight"], blk["self_attn.o_proj.weight_scale"])
                h = h + o_out.view(1, S, self.hidden_size)

                h_norm2 = rms_norm(h, blk["post_attention_layernorm.weight"], eps=1e-6)
                x_in2 = F.pad(h_norm2.view(S, self.hidden_size), (0, 0, 0, pad_n)) if pad_n else h_norm2.view(S, self.hidden_size)
                xq2, xs2 = convrot.quantize_convrot_256(x_in2)
                gate = _linear_from_quantized(xq2, xs2, blk["mlp.gate_proj.weight"], blk["mlp.gate_proj.weight_scale"], self.dtype)[:S]
                up = _linear_from_quantized(xq2, xs2, blk["mlp.up_proj.weight"], blk["mlp.up_proj.weight_scale"], self.dtype)[:S]
                mid = F.silu(gate) * up
                down = self._convrot_linear_padded(convrot, mid, blk["mlp.down_proj.weight"], blk["mlp.down_proj.weight_scale"])
                h = h + down.view(1, S, self.hidden_size)

                if layer_idx < len(deepstack_features):
                    h[0, vis_mask, :] = h[0, vis_mask, :] + deepstack_features[layer_idx].to(device=self.device, dtype=self.dtype)

            torch.cuda.current_stream(self.device).wait_stream(streamer.comp_stream)
            torch.cuda.synchronize(self.device)
        finally:
            streamer.close()
            del convrot
            torch.cuda.empty_cache()

        emb = h[:, self.drop_idx :, :].contiguous().cpu()
        if use_cache:
            torch.save(emb, cache_path)
        return emb, time.perf_counter() - t0, False
