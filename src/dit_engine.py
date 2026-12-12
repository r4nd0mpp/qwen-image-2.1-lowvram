"""
Phase 3C: Standalone Low-VRAM Qwen-Image-2.1-Turbo Single-Stream DiT Engine.

Combines:
  - Phase 3A: StaticArenaStreamer (NVMe O_DIRECT -> 4-slot Pinned RAM -> 2-slot VRAM)
  - Phase 3B: ConvRotInt8Engine (Triton H_16⊗H_16 + dynamic INT8 + TN _int_mm + fused BF16 epilogue)
              with shared activation quantization across Q/K/V and Gate/Proj (4 rotations/block instead of 7)
  - Phase 3C: Fused Triton AdaLN-Zero / tanh-residual / SwiGLU + 3D RoPE + Block-Causal FlashAttention-2
              with Prefix KV Cache reuse across denoising steps 1..7.

Architecture matches `QwenImage21Transformer2DModel` (diffusers main, Qwen-Image-2.1-Turbo).
"""

import math
import os
import time
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from src.arena_streamer import StaticArenaStreamer
from src.convrot_int8 import ConvRotInt8Engine, _dequant_i32_epilogue_kernel, fused_int8_gemm_bf16
from src.fused_ops import fused_adaln_modulate, fused_rmsnorm_rope_bhsd, fused_swiglu, fused_tanh_residual
from src.sage_attention import sage_attention_int8
from src.w4a4_kernel import w4a4_gemm_bf16, quantize_convrot_256_s4
from src.nf4_arena import NF4Unpacker
from src.lora_loader import DiTLoRAAdapter
import triton


SAMPLE_SIGMAS_TURBO = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]


def _linear_from_quantized(
    xq: torch.Tensor,
    xs: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run TN INT8 GEMM + fused BF16 dequant epilogue reusing pre-rotated/quantized (xq, xs)."""
    M, K = xq.shape
    N = w_i8.shape[0]
    ws = w_scale.reshape(-1)
    # Hybrid dispatch: Triton fused INT8 GEMM + BF16 epilogue beats CUTLASS + separate
    # epilogue when N >= K (Q/K/V/Out & MLP gate/proj) and eliminates the [M, N] INT32 buffer.
    if (
        out_dtype == torch.bfloat16
        and N >= K
        and M >= 64
        and (K % 128 == 0)
        and (N % 128 == 0)
    ):
        return fused_int8_gemm_bf16(xq, xs, w_i8, ws, out=out)

    if M <= 16 or (M % 8 != 0):
        M_pad = max(32, ((M + 15) // 16) * 16)
        pad = M_pad - M
        xq_p = torch.nn.functional.pad(xq, (0, 0, 0, pad))
        xs_p = torch.nn.functional.pad(xs, (0, pad))
        c_i32 = torch._int_mm(xq_p, w_i8.t())[:M]
    else:
        c_i32 = torch._int_mm(xq, w_i8.t())
    y = torch.empty((M, N), device=xq.device, dtype=out_dtype) if out is None else out.view(M, N)
    BLOCK_M, BLOCK_N = 32, 128
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _dequant_i32_epilogue_kernel[grid](
        c_i32, xs, ws, y,
        M, N,
        c_i32.stride(0), c_i32.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return y


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, zero_centered: bool = False) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = (weight.float() + 1.0) if zero_centered else weight.float()
    return (xf * rrms * w).to(dt)


def apply_rotary_emb_complex(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """x: [B, S, H, D], freqs_cis: [S, D//2] complex64."""
    x_c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    out = torch.view_as_real(x_c * freqs_cis.unsqueeze(0).unsqueeze(2)).flatten(3)
    return out.to(x.dtype)


class QwenImage21Rope:
    def __init__(self, theta: int = 10000, axes_dim: Tuple[int, int, int] = (16, 56, 56), device="cuda"):
        self.device = torch.device(device)
        pos_index = torch.arange(8192, device=self.device)
        neg_index = torch.arange(1024, device=self.device).flip(0) * -1 - 1
        self.freqs = [
            torch.cat([self._rope_params(pos_index, d, theta), self._rope_params(neg_index, d, theta)], dim=0)
            for d in axes_dim
        ]

    @staticmethod
    def _rope_params(index: torch.Tensor, dim: int, theta: int) -> torch.Tensor:
        freqs = torch.outer(
            index.float(),
            1.0 / torch.pow(theta, torch.arange(0, dim, 2, device=index.device, dtype=torch.float32).div(dim)),
        )
        return torch.polar(torch.ones_like(freqs), freqs)

    def __call__(self, img_shapes: List[Tuple[int, int, int]], image_pad_mask: torch.Tensor) -> torch.Tensor:
        frame_idx, img_h_idx, img_w_idx = [], [], []
        cursor, pos = 0, 0
        total_len = image_pad_mask.shape[-1]
        is_img = image_pad_mask.tolist()

        for _, h, w in img_shapes:
            blk_start = is_img.index(True, cursor)
            tlen = blk_start - cursor
            frame_idx.extend(range(pos, pos + tlen))
            pos += tlen
            cursor = blk_start + h * w
            frame_idx.extend([pos] * (h * w))
            pos += max(h, w)
            img_h_idx.extend([hi for hi in range(-(h - h // 2), h // 2) for _ in range(w)])
            img_w_idx.extend([wi for _ in range(h) for wi in range(-(w - w // 2), w // 2)])

        if cursor < total_len:
            frame_idx.extend(range(pos, pos + total_len - cursor))

        f_t = torch.tensor(frame_idx, dtype=torch.long, device=self.device)
        h_t = f_t.clone()
        w_t = f_t.clone()
        h_t[image_pad_mask] = torch.tensor(img_h_idx, dtype=torch.long, device=self.device)
        w_t[image_pad_mask] = torch.tensor(img_w_idx, dtype=torch.long, device=self.device)
        return torch.cat([self.freqs[0][f_t], self.freqs[1][h_t], self.freqs[2][w_t]], dim=-1)


class QwenImage21DiTEngine:
    def __init__(self, manifest_path: str, device: str = "cuda:0", host_ring_slots: int = 4, ram_cache_blocks: int = 0, lora_path: Optional[str] = None, lora_strength: float = 1.0):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.streamer = StaticArenaStreamer(manifest_path, device=device, host_ring_slots=host_ring_slots, ram_cache_blocks=ram_cache_blocks)
        self.resident = self.streamer.load_resident()
        self.convrot = ConvRotInt8Engine(device=device, dtype=self.dtype)
        qfmt = self.streamer.manifest.get("quant_format")
        self.is_nf4 = qfmt in (
            "nf4_g128_convrot256",
            "hybrid_attn_nf4_mlp_w4a4_r32_convrot256",
            "svdquant_hybrid_w4a4_r32_convrot256",
        )
        self.is_w4a4_attn = qfmt == "svdquant_w4a4_r32_convrot256"
        self.is_w4a4_mlp_up = qfmt in (
            "svdquant_w4a4_r32_convrot256",
            "hybrid_attn_nf4_mlp_w4a4_r32_convrot256",
            "svdquant_hybrid_w4a4_r32_convrot256",
        )
        self.is_w4a4_mlp_down = qfmt in (
            "svdquant_w4a4_r32_convrot256",
            "hybrid_attn_nf4_mlp_w4a4_r32_convrot256",
        )
        self.nf4 = NF4Unpacker(device=device) if self.is_nf4 else None
        self.lora = DiTLoRAAdapter(lora_path, strength=lora_strength, device=device, dtype=self.dtype) if lora_path else None
        self.rope = QwenImage21Rope(theta=10000, axes_dim=(16, 56, 56), device=device)

        # Precompute sinusoidal timestep frequencies (dim=256, max_period=10000)
        half = 128
        self.time_freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=self.device) / half
        )
        self.num_layers = self.streamer.num_blocks
        self.num_heads = 32
        self.head_dim = 128
        self.hidden_dim = 4096

    def _timestep_embed(self, timestep: torch.Tensor) -> torch.Tensor:
        # timestep: [N] in [0, 1] -> scale by 1000
        args = (timestep.float() * 1000.0)[:, None] * self.time_freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(self.dtype)
        h = F.linear(emb, self.resident["time_text_embed.timestep_embedder.linear_1.weight"])
        h = F.silu(h)
        h = F.linear(h, self.resident["time_text_embed.timestep_embedder.linear_2.weight"])
        return h

    def _txt_in(self, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        h = rms_norm(encoder_hidden_states, self.resident["txt_in.text_norm.weight"], eps=1e-6, zero_centered=True)
        h = F.linear(h, self.resident["txt_in.in_layer.weight"])
        h = F.gelu(h, approximate="tanh")
        h = F.linear(h, self.resident["txt_in.out_layer.weight"])
        return h

    def _compute_modulation(self, temb: torch.Tensor) -> torch.Tensor:
        return F.linear(F.silu(temb), self.resident["modulation.1.weight"])

    def _w(self, blk: dict, prefix: str):
        if self.is_nf4:
            return self.nf4.unpack_to_int8(blk[f"{prefix}.weight_nf4"], blk[f"{prefix}.weight_gscale"])
        return blk[f"{prefix}.weight"], blk[f"{prefix}.weight_scale"]

    def _linear_w4a4(self, x_s4: torch.Tensor, xs: torch.Tensor, x_orig: torch.Tensor, blk: dict, prefix: str) -> torch.Tensor:
        out = w4a4_gemm_bf16(x_s4, blk[f"{prefix}.weight_s4"], xs, blk[f"{prefix}.weight_s4_scale"])
        h_low = torch.mm(x_orig, blk[f"{prefix}.svd_v"].t())
        out.addmm_(h_low, blk[f"{prefix}.svd_u"].t())
        return out

    @torch.inference_mode()
    def forward_step(
        self,
        latents: torch.Tensor,               # [1, M_img, 64] bf16
        encoder_hidden_states: torch.Tensor, # [1, L_txt, 4096] bf16 (pre-projected or raw)
        timestep_val: float,                 # sigma in [0, 1]
        img_h: int,
        img_w: int,
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        kv_cache_mode: Optional[str] = None, # "extract" | "cached" | None
        preprojected_txt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run one full 32-layer denoising step streaming weights from NVMe O_DIRECT."""
        M_img = img_h * img_w
        assert latents.shape == (1, M_img, 64)

        # 1. Input projections
        img_h_states = F.linear(latents, self.resident["img_in.weight"])  # [1, M_img, 4096]
        txt_len = encoder_hidden_states.shape[1]

        # Build joint mask & RoPE (T2I layout: [text (txt_len), target image (M_img)])
        image_pad_mask = torch.cat(
            [
                torch.zeros(txt_len, dtype=torch.bool, device=self.device),
                torch.ones(M_img, dtype=torch.bool, device=self.device),
            ],
            dim=0,
        )
        rotary_emb = self.rope([(1, img_h, img_w)], image_pad_mask)  # [txt_len + M_img, 64]

        # Timestep + shared modulation: row 0 = real t, row 1 = t=0
        t_vec = torch.tensor([timestep_val, 0.0], device=self.device, dtype=self.dtype)
        temb = self._timestep_embed(t_vec)             # [2, 4096]
        modulation = self._compute_modulation(temb)    # [2, 16384]
        mod1, mod2 = modulation.chunk(2, dim=-1)       # each [2, 8192]
        scale1, gate1 = mod1.chunk(2, dim=-1)          # each [2, 4096]
        scale2, gate2 = mod2.chunk(2, dim=-1)          # each [2, 4096]

        if kv_cache_mode == "cached":
            # Only target image tokens run through the 32 blocks!
            h = img_h_states
            rot_cur = rotary_emb[txt_len:]
            use_mask = False
            target_mask = None
        else:
            txt_proj = preprojected_txt if preprojected_txt is not None else self._txt_in(encoder_hidden_states)
            h = torch.cat([txt_proj, img_h_states], dim=1)  # [1, txt_len + M_img, 4096]
            rot_cur = rotary_emb
            use_mask = True
            target_mask = image_pad_mask  # True for target image, False for text prefix

        # Causal mask for text segment during prefill (T2I: single text segment [0:txt_len])
        # Note: torch SDPA supports is_causal=True natively for [0:txt_len] with zero mask memory!
        S_cur = h.shape[1]
        rot_cos = rot_cur.real.contiguous()
        rot_sin = rot_cur.imag.contiguous()

        for bidx, blk in self.streamer.stream_blocks():
            # --- Attention sublayer ---
            h_mod = fused_adaln_modulate(
                h,
                scale1[0],
                scale1[1] if use_mask else None,
                target_mask,
                eps=1e-6,
            )
            # Shared ConvRot-256 + dynamic INT8 quant ONCE for Q, K, V
            h_mod_2d = h_mod.view(S_cur, self.hidden_dim)
            if self.is_w4a4_attn:
                xq, xs = quantize_convrot_256_s4(h_mod_2d, self.convrot.h16)
                q = self._linear_w4a4(xq, xs, h_mod_2d, blk, "attn.to_q")
                k = self._linear_w4a4(xq, xs, h_mod_2d, blk, "attn.to_k")
                v = self._linear_w4a4(xq, xs, h_mod_2d, blk, "attn.to_v")
            else:
                xq, xs = self.convrot.quantize_convrot_256(h_mod_2d)
                q = _linear_from_quantized(xq, xs, *self._w(blk, "attn.to_q"), self.dtype)
                k = _linear_from_quantized(xq, xs, *self._w(blk, "attn.to_k"), self.dtype)
                v = _linear_from_quantized(xq, xs, *self._w(blk, "attn.to_v"), self.dtype)
            if self.lora is not None:
                self.lora.apply(bidx, "attn.to_q", h_mod_2d, q)
                self.lora.apply(bidx, "attn.to_k", h_mod_2d, k)
                self.lora.apply(bidx, "attn.to_v", h_mod_2d, v)

            # Fused QK-Norm + 3D RoPE + BHSD transpose directly into FlashAttention-2 layout
            q_bh = fused_rmsnorm_rope_bhsd(
                q.view(S_cur, self.num_heads, self.head_dim),
                blk["attn.norm_q.weight"],
                rot_cos,
                rot_sin,
                eps=1e-6,
            )
            k_bh = fused_rmsnorm_rope_bhsd(
                k.view(S_cur, self.num_heads, self.head_dim),
                blk["attn.norm_k.weight"],
                rot_cos,
                rot_sin,
                eps=1e-6,
            )
            v_bh = v.view(1, S_cur, self.num_heads, self.head_dim).transpose(1, 2)

            use_sage = (os.environ.get("QWEN21_ATTN_BACKEND", "sage_int8") == "sage_int8") and (self.dtype == torch.bfloat16)
            if kv_cache_mode == "extract" and kv_cache is not None:
                # Cache prefix K, V in [1, H, txt_len, D]
                kv_cache[bidx] = (k_bh[:, :, :txt_len].clone(), v_bh[:, :, :txt_len].clone())
                # Segment 0: text prefix (strictly causal)
                out_txt = F.scaled_dot_product_attention(
                    q_bh[:, :, :txt_len], k_bh[:, :, :txt_len], v_bh[:, :, :txt_len], is_causal=True
                )
                # Segment 1: target image (bidirectional over [prefix, target])
                q_img = q_bh[:, :, txt_len:]
                out_img = sage_attention_int8(q_img, k_bh, v_bh) if (use_sage and q_img.shape[2] >= 256) else F.scaled_dot_product_attention(q_img, k_bh, v_bh, is_causal=False)
                attn_out = torch.cat([out_txt, out_img], dim=2)
            elif kv_cache_mode == "cached" and kv_cache is not None:
                ck, cv = kv_cache[bidx]
                k_full = torch.cat([ck, k_bh], dim=2)
                v_full = torch.cat([cv, v_bh], dim=2)
                attn_out = sage_attention_int8(q_bh, k_full, v_full) if (use_sage and q_bh.shape[2] >= 256) else F.scaled_dot_product_attention(q_bh, k_full, v_full, is_causal=False)
            else:
                out_txt = F.scaled_dot_product_attention(
                    q_bh[:, :, :txt_len], k_bh[:, :, :txt_len], v_bh[:, :, :txt_len], is_causal=True
                )
                q_img = q_bh[:, :, txt_len:]
                out_img = sage_attention_int8(q_img, k_bh, v_bh) if (use_sage and q_img.shape[2] >= 256) else F.scaled_dot_product_attention(q_img, k_bh, v_bh, is_causal=False)
                attn_out = torch.cat([out_txt, out_img], dim=2)

            del q_bh, k_bh, v_bh, q, k, v, xq, xs
            attn_out = attn_out.transpose(1, 2).reshape(S_cur, self.hidden_dim)
            if self.is_w4a4_attn:
                xq_o, xs_o = quantize_convrot_256_s4(attn_out, self.convrot.h16)
                attn_proj_2d = self._linear_w4a4(xq_o, xs_o, attn_out, blk, "attn.to_out.0")
                del xq_o, xs_o
            else:
                attn_proj_2d = self.convrot.linear(
                    attn_out, *self._w(blk, "attn.to_out.0")
                )
            if self.lora is not None:
                self.lora.apply(bidx, "attn.to_out.0", attn_out, attn_proj_2d)
            attn_proj = attn_proj_2d.view(1, S_cur, self.hidden_dim)
            del attn_out
            h = fused_tanh_residual(
                h, attn_proj, gate1[0], gate1[1] if use_mask else None, target_mask, inplace=True
            )
            del attn_proj

            # --- SwiGLU MLP sublayer ---
            h_mod2 = fused_adaln_modulate(
                h,
                scale2[0],
                scale2[1] if use_mask else None,
                target_mask,
                eps=1e-6,
            )
            # Token-chunked SwiGLU MLP when S_cur > 4096 (slashes peak int32/BF16 MLP activations 4-8x,
            # unlocking 1536x1536 and 2048x2048 natively on 4 GB VRAM with zero overhead at <=1024x1024).
            h_mod2_2d = h_mod2.view(S_cur, self.hidden_dim)
            if S_cur <= 4608:
                if self.is_w4a4_mlp_up:
                    xq2, xs2 = quantize_convrot_256_s4(h_mod2_2d, self.convrot.h16)
                    g_out = self._linear_w4a4(xq2, xs2, h_mod2_2d, blk, "img_mlp.gate_layer")
                    p_out = self._linear_w4a4(xq2, xs2, h_mod2_2d, blk, "img_mlp.proj")
                    del xq2, xs2
                    if self.lora is not None:
                        self.lora.apply(bidx, "img_mlp.gate_layer", h_mod2_2d, g_out)
                        self.lora.apply(bidx, "img_mlp.proj", h_mod2_2d, p_out)
                    if self.is_w4a4_mlp_down:
                        mlp_mid = fused_swiglu(g_out, p_out, inplace_gate=True)
                        del p_out
                        xq_m, xs_m = quantize_convrot_256_s4(mlp_mid, self.convrot.h16)
                        h_low_m = torch.mm(mlp_mid, blk["img_mlp.out.svd_v"].t())
                        if self.lora is None:
                            del mlp_mid, g_out
                        mlp_out_2d = w4a4_gemm_bf16(
                            xq_m, blk["img_mlp.out.weight_s4"], xs_m, blk["img_mlp.out.weight_s4_scale"]
                        )
                        del xq_m, xs_m
                        mlp_out_2d.addmm_(h_low_m, blk["img_mlp.out.svd_u"].t())
                        del h_low_m
                        if self.lora is not None:
                            self.lora.apply(bidx, "img_mlp.out", mlp_mid, mlp_out_2d)
                            del mlp_mid, g_out
                    elif self.lora is None:
                        xq_m, xs_m = self.convrot.quantize_swiglu_convrot_256(g_out, p_out)
                        del g_out, p_out
                        mlp_out_2d = _linear_from_quantized(
                            xq_m, xs_m, *self._w(blk, "img_mlp.out"), self.dtype
                        )
                    else:
                        mlp_mid = fused_swiglu(g_out, p_out, inplace_gate=True)
                        mlp_out_2d = self.convrot.linear(
                            mlp_mid, *self._w(blk, "img_mlp.out")
                        )
                        self.lora.apply(bidx, "img_mlp.out", mlp_mid, mlp_out_2d)
                else:
                    xq2, xs2 = self.convrot.quantize_convrot_256(h_mod2_2d)
                    g_out = _linear_from_quantized(
                        xq2, xs2, *self._w(blk, "img_mlp.gate_layer"), self.dtype
                    )
                    p_out = _linear_from_quantized(
                        xq2, xs2, *self._w(blk, "img_mlp.proj"), self.dtype
                    )
                    if self.lora is not None:
                        self.lora.apply(bidx, "img_mlp.gate_layer", h_mod2_2d, g_out)
                        self.lora.apply(bidx, "img_mlp.proj", h_mod2_2d, p_out)
                    if self.lora is None:
                        xq_m, xs_m = self.convrot.quantize_swiglu_convrot_256(g_out, p_out)
                        del g_out, p_out
                        mlp_out_2d = _linear_from_quantized(
                            xq_m, xs_m, *self._w(blk, "img_mlp.out"), self.dtype
                        )
                    else:
                        mlp_mid = fused_swiglu(g_out, p_out, inplace_gate=True)
                        mlp_out_2d = self.convrot.linear(
                            mlp_mid, *self._w(blk, "img_mlp.out")
                        )
                        self.lora.apply(bidx, "img_mlp.out", mlp_mid, mlp_out_2d)
                mlp_out = mlp_out_2d.view(1, S_cur, self.hidden_dim)
            else:
                mlp_out_2d = torch.empty((S_cur, self.hidden_dim), device=self.device, dtype=self.dtype)
                chunk = 2048
                for s0 in range(0, S_cur, chunk):
                    s1 = min(s0 + chunk, S_cur)
                    h_ch = h_mod2_2d[s0:s1]
                    if self.is_w4a4_mlp_up:
                        xq2, xs2 = quantize_convrot_256_s4(h_ch, self.convrot.h16)
                        g_out = self._linear_w4a4(xq2, xs2, h_ch, blk, "img_mlp.gate_layer")
                        p_out = self._linear_w4a4(xq2, xs2, h_ch, blk, "img_mlp.proj")
                        del xq2, xs2
                    else:
                        xq2, xs2 = self.convrot.quantize_convrot_256(h_ch)
                        g_out = _linear_from_quantized(
                            xq2, xs2, *self._w(blk, "img_mlp.gate_layer"), self.dtype
                        )
                        p_out = _linear_from_quantized(
                            xq2, xs2, *self._w(blk, "img_mlp.proj"), self.dtype
                        )
                        del xq2, xs2
                    if self.is_w4a4_mlp_down:
                        mlp_mid = fused_swiglu(g_out, p_out, inplace_gate=True)
                        del p_out
                        xq_m, xs_m = quantize_convrot_256_s4(mlp_mid, self.convrot.h16)
                        h_low_m = torch.mm(mlp_mid, blk["img_mlp.out.svd_v"].t())
                        del mlp_mid, g_out
                        out_ch = w4a4_gemm_bf16(
                            xq_m, blk["img_mlp.out.weight_s4"], xs_m, blk["img_mlp.out.weight_s4_scale"]
                        )
                        out_ch.addmm_(h_low_m, blk["img_mlp.out.svd_u"].t())
                        mlp_out_2d[s0:s1] = out_ch
                        del xq_m, xs_m, h_low_m, out_ch
                    else:
                        xq_m, xs_m = self.convrot.quantize_swiglu_convrot_256(g_out, p_out)
                        del g_out, p_out
                        mlp_out_2d[s0:s1] = _linear_from_quantized(
                            xq_m, xs_m, *self._w(blk, "img_mlp.out"), self.dtype
                        )
                        del xq_m, xs_m
                mlp_out = mlp_out_2d.view(1, S_cur, self.hidden_dim)
            del h_mod2, h_mod2_2d
            h = fused_tanh_residual(
                h, mlp_out, gate2[0], gate2[1] if use_mask else None, target_mask, inplace=True
            )
            del mlp_out

        # Ensure compute stream is synced before final resident layers on default stream
        torch.cuda.current_stream(self.device).wait_stream(self.streamer.comp_stream)

        # Final norm_out + proj_out (only need target image tokens!)
        h_img = h[:, -M_img:]
        out_scale = F.linear(F.silu(temb[0]), self.resident["norm_out.linear.weight"])  # [4096]
        h_img = fused_adaln_modulate(h_img, out_scale, eps=1e-6)
        noise_pred = F.linear(h_img, self.resident["proj_out.weight"])  # [1, M_img, 64]
        return noise_pred

    @torch.inference_mode()
    def sample_turbo(
        self,
        encoder_hidden_states: torch.Tensor,
        height: int = 1024,
        width: int = 1024,
        seed: int = 1001,
        sigmas: Optional[List[float]] = None,
        use_kv_cache: bool = True,
        init_latents: Optional[torch.Tensor] = None,
        strength: float = 0.7,
    ) -> Tuple[torch.Tensor, dict]:
        """Run full or partial (Img2Img) FlowMatch Euler Turbo denoising loop."""
        img_h, img_w = height // 16, width // 16
        M_img = img_h * img_w
        sigmas = list(sigmas or SAMPLE_SIGMAS_TURBO)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn((1, 1, 64, img_h, img_w), generator=gen, dtype=self.dtype).to(self.device)
        noise = noise.view(1, 64, M_img).transpose(1, 2).contiguous()

        if init_latents is not None:
            s_clamped = max(0.15, min(1.0, float(strength)))
            n_run = max(1, min(len(sigmas), int(round(s_clamped * len(sigmas)))))
            sigmas = sigmas[-n_run:]
            sigma0 = sigmas[0]
            z0 = init_latents.to(device=self.device, dtype=torch.float32).view(1, 64, M_img).transpose(1, 2).contiguous()
            latents = ((1.0 - sigma0) * z0 + sigma0 * noise.float()).to(self.dtype)
        else:
            latents = noise

        sigmas_with_zero = sigmas + [0.0]

        preproj_txt = self._txt_in(encoder_hidden_states.to(self.device, self.dtype))
        kv_cache = [None] * self.num_layers if use_kv_cache else None

        torch.cuda.reset_peak_memory_stats(self.device)
        step_times = []
        t_start = time.perf_counter()

        for i, sigma in enumerate(sigmas):
            t0 = time.perf_counter()
            kv_mode = "extract" if (use_kv_cache and i == 0) else ("cached" if use_kv_cache else None)
            noise_pred = self.forward_step(
                latents=latents,
                encoder_hidden_states=encoder_hidden_states,
                timestep_val=sigma,
                img_h=img_h,
                img_w=img_w,
                kv_cache=kv_cache,
                kv_cache_mode=kv_mode,
                preprojected_txt=preproj_txt,
            )
            dt = sigmas_with_zero[i + 1] - sigma
            latents = (latents.float() + dt * noise_pred.float()).to(self.dtype)
            torch.cuda.synchronize(self.device)
            step_times.append(time.perf_counter() - t0)
            if progress_cb is not None:
                progress_cb('Denoising', step_idx + 1, len(active_sigmas), f'step {step_idx + 1}/{len(active_sigmas)}')

        total_s = time.perf_counter() - t_start
        peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / 1024**2
        # Unpack to [1, 64, 1, img_h, img_w] for VAE decode
        latents_5d = latents.transpose(1, 2).reshape(1, 64, 1, img_h, img_w).contiguous()
        stats = {
            "total_denoise_s": total_s,
            "step_times_s": step_times,
            "mean_step_s": sum(step_times) / len(step_times),
            "cached_step_s": sum(step_times[1:]) / max(1, len(step_times) - 1),
            "peak_vram_mb": peak_vram_mb,
        }
        return latents_5d, stats

    def close(self):
        self.streamer.close()


def _bench_real_weights():
    def get_rss_swap():
        rss = swap = 0.0
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1024.0
                elif line.startswith("VmSwap:"):
                    swap = int(line.split()[1]) / 1024.0
        return rss, swap

    manifest = os.path.join(os.environ.get("QWEN21_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))), "models/arena_dit/dit_blocks_manifest.json")
    engine = QwenImage21DiTEngine(manifest, device="cuda:0", host_ring_slots=4)
    # Synthetic 64-token prompt embedding for end-to-end DiT timing
    enc = torch.randn(1, 64, 4096, device="cuda:0", dtype=torch.bfloat16) * 0.5
    # Warmup 1 step to JIT-compile Triton kernels
    _ = engine.forward_step(
        torch.randn(1, 4096, 64, device="cuda:0", dtype=torch.bfloat16),
        enc, 1.0, 64, 64, kv_cache=[None] * 32, kv_cache_mode="extract"
    )
    torch.cuda.synchronize()

    latents, stats = engine.sample_turbo(enc, height=1024, width=1024, seed=1001, use_kv_cache=True)
    rss, swap = get_rss_swap()
    print(f"=== REAL 32L Qwen-Image-2.1-Turbo 8-Step 1024x1024 Benchmark ===")
    print(f"Total 8-step denoise : {stats['total_denoise_s']:.3f} s")
    print(f"Step 0 (prefill)     : {stats['step_times_s'][0]:.3f} s")
    print(f"Steps 1-7 (KV-cached): {stats['cached_step_s']:.3f} s/step")
    print(f"Peak VRAM            : {stats['peak_vram_mb']:.1f} MiB")
    print(f"Process RSS / Swap   : {rss:.1f} MiB / {swap:.1f} MiB")
    print(f"Latents shape/finite : {tuple(latents.shape)} | finite={torch.isfinite(latents).all().item()}")
    engine.close()


if __name__ == "__main__":
    _bench_real_weights()
