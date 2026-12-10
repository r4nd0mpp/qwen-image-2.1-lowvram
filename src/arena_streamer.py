"""
Phase 3A: Static-Arena 3-Tier Async Streamer for Qwen-Image-2.1-Turbo (INT8 ConvRot).

Packs the 32 transformer blocks of `qwen-image-2.1-turbo-int8_convrot.safetensors` into a
single 4K-aligned contiguous binary arena (`dit_blocks_arena.bin` + `dit_blocks_manifest.json`)
plus a small resident safetensors (`dit_resident_bf16.safetensors`, ~259 MiB).

At runtime, streams blocks directly from NVMe via O_DIRECT:
    NVMe (O_DIRECT, 0 page cache)
      -> 4-slot Pinned Host RAM Ring Buffer (~833 MiB)
      -> 2-slot VRAM Ring Buffer (~417 MiB)
      -> GPU Compute Stream (overlapped via CUDA events)

Total steady-state footprint: < 1.0 GiB VRAM (weights + buffers), < 1.8 GiB RSS, 0 MiB swap.
"""

import ctypes
import json
import os
import queue
import struct
import threading
from typing import Dict, Iterator, List, Tuple

import torch

ALIGN = 4096
DTYPE_MAP = {
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
}


def _align_up(n: int, align: int = ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def pack_safetensors_to_arena(safetensors_path: str, out_dir: str, num_blocks: int = 32) -> str:
    """
    One-time offline packer: reads `qwen-image-2.1-turbo-int8_convrot.safetensors`
    sequentially (low RAM: processes 1 block at a time) and writes:
      - `dit_blocks_arena.bin`: 4K-aligned contiguous blocks (each padded to equal block_stride)
      - `dit_blocks_manifest.json`: tensor offsets, shapes, and dtypes relative to each block
      - `dit_resident_bf16.pt`: the 9 non-block BF16 tensors (~259 MiB)
    """
    os.makedirs(out_dir, exist_ok=True)
    with open(safetensors_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        hdr.pop("__metadata__", None)
        data_base = 8 + hdr_len

        # Separate per-block vs resident tensors
        blocks_meta: List[List[Tuple[str, str, List[int], int, int]]] = [[] for _ in range(num_blocks)]
        resident_keys: List[str] = []
        for k, v in sorted(hdr.items()):
            if k.startswith("transformer_blocks."):
                parts = k.split(".")
                bidx = int(parts[1])
                subkey = ".".join(parts[2:])
                if subkey.endswith(".comfy_quant"):
                    continue  # metadata only, not needed in hot GPU arena
                s0, s1 = v["data_offsets"]
                blocks_meta[bidx].append((subkey, v["dtype"], v["shape"], s0, s1))
            else:
                resident_keys.append(k)

        # Build canonical layout from block 0 (all 32 blocks have identical tensor layout)
        layout = []
        cur_off = 0
        for subkey, dt, sh, s0, s1 in blocks_meta[0]:
            cur_off = _align_up(cur_off, 256)  # 256-byte GPU tensor alignment
            nbytes = s1 - s0
            layout.append({"name": subkey, "dtype": dt, "shape": sh, "offset": cur_off, "nbytes": nbytes})
            cur_off += nbytes
        block_stride = _align_up(cur_off, ALIGN)

        arena_path = os.path.join(out_dir, "dit_blocks_arena.bin")
        buf = bytearray(block_stride)
        with open(arena_path, "wb") as out_f:
            for bidx in range(num_blocks):
                # Zero padding region
                for item, (subkey, dt, sh, s0, s1) in zip(layout, blocks_meta[bidx]):
                    assert item["name"] == subkey and item["nbytes"] == (s1 - s0), f"Layout mismatch at block {bidx} {subkey}"
                    f.seek(data_base + s0)
                    raw = f.read(s1 - s0)
                    off = item["offset"]
                    buf[off : off + len(raw)] = raw
                out_f.write(buf)
            out_f.flush()
            os.fsync(out_f.fileno())

        # Save resident non-block tensors (~259 MiB)
        resident = {}
        for k in resident_keys:
            v = hdr[k]
            s0, s1 = v["data_offsets"]
            dt, _ = DTYPE_MAP[v["dtype"]]
            f.seek(data_base + s0)
            raw = bytearray(f.read(s1 - s0))
            resident[k] = torch.frombuffer(raw, dtype=dt).clone().view(v["shape"])
        resident_path = os.path.join(out_dir, "dit_resident_bf16.pt")
        torch.save(resident, resident_path)

    manifest = {
        "num_blocks": num_blocks,
        "block_stride": block_stride,
        "layout": layout,
        "arena_file": "dit_blocks_arena.bin",
        "resident_file": "dit_resident_bf16.pt",
    }
    manifest_path = os.path.join(out_dir, "dit_blocks_manifest.json")
    with open(manifest_path, "w") as mf:
        json.dump(manifest, mf, indent=2)
    return manifest_path


class StaticArenaStreamer:
    """
    3-tier NVMe O_DIRECT -> Pinned Host Ring -> 2-slot VRAM Ring async streamer.
    Yields `(block_idx, block_tensors_dict)` on `comp_stream` with zero-copy GPU views.
    """

    def __init__(
        self,
        manifest_path: str,
        device: str = "cuda:0",
        host_ring_slots: int = 4,
        ram_cache_blocks: int = 0,
    ):
        self.device = torch.device(device)
        self.base_dir = os.path.dirname(manifest_path)
        with open(manifest_path) as f:
            self.manifest = json.load(f)

        self.num_blocks = self.manifest["num_blocks"]
        self.block_stride = self.manifest["block_stride"]
        self.layout = self.manifest["layout"]
        self.arena_path = os.path.join(self.base_dir, self.manifest["arena_file"])
        self.host_ring_slots = host_ring_slots

        # Static pinned host ring buffer + static 2-slot VRAM ring buffer
        self.host_ring = [
            torch.empty(self.block_stride, dtype=torch.uint8, pin_memory=True)
            for _ in range(host_ring_slots)
        ]
        self.vram_ring = [
            torch.empty(self.block_stride, dtype=torch.uint8, device=self.device)
            for _ in range(2)
        ]
        self.vram_views = [self._build_views(slot) for slot in self.vram_ring]

        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.comp_stream = torch.cuda.Stream(device=self.device)
        self._ready_vram = [torch.cuda.Event() for _ in range(2)]
        self._done_vram = [torch.cuda.Event() for _ in range(2)]
        self._h2d_done = [torch.cuda.Event() for _ in range(host_ring_slots)]

        self._libc = ctypes.CDLL("libc.so.6", use_errno=True)
        self._libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
        self._libc.pread.restype = ctypes.c_ssize_t

        self.ram_cache_blocks = max(0, min(int(ram_cache_blocks), self.num_blocks))
        self.ram_cache: List[torch.Tensor] = [
            torch.empty(self.block_stride, dtype=torch.uint8, pin_memory=True)
            for _ in range(self.ram_cache_blocks)
        ]

        self._use_o_direct = all(buf.data_ptr() % ALIGN == 0 for buf in self.host_ring) and all(
            buf.data_ptr() % ALIGN == 0 for buf in self.ram_cache
        )
        flags = os.O_RDONLY | (os.O_DIRECT if self._use_o_direct else 0)
        self._fd = os.open(self.arena_path, flags)

        # Populate pinned RAM cache once via O_DIRECT (zero OS page cache bloat)
        for bidx in range(self.ram_cache_blocks):
            ptr = self.ram_cache[bidx].data_ptr()
            file_off = bidx * self.block_stride
            got = 0
            while got < self.block_stride:
                n = self._libc.pread(self._fd, ctypes.c_void_p(ptr + got), self.block_stride - got, file_off + got)
                if n <= 0:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err))
                got += n

    def _build_views(self, flat_u8: torch.Tensor) -> Dict[str, torch.Tensor]:
        views = {}
        for item in self.layout:
            dt, _ = DTYPE_MAP[item["dtype"]]
            off = item["offset"]
            nb = item["nbytes"]
            views[item["name"]] = flat_u8[off : off + nb].view(dt).view(item["shape"])
        return views

    def load_resident(self) -> Dict[str, torch.Tensor]:
        res_path = os.path.join(self.base_dir, self.manifest["resident_file"])
        state = torch.load(res_path, map_location=self.device, weights_only=True)
        return state

    def stream_blocks(self) -> Iterator[Tuple[int, Dict[str, torch.Tensor]]]:
        """Iterate over all blocks (0..num_blocks-1) overlapped with NVMe + PCIe prefetch."""
        free_q: queue.Queue = queue.Queue()
        ready_q: queue.Queue = queue.Queue()
        for s in range(self.host_ring_slots):
            free_q.put(s)
            self._h2d_done[s].record(self.copy_stream)
        for e in self._done_vram:
            e.record(self.comp_stream)

        io_err: List[BaseException] = []
        stop_ev = threading.Event()

        def _io_worker():
            try:
                for bidx in range(self.ram_cache_blocks, self.num_blocks):
                    if stop_ev.is_set():
                        return
                    hslot = free_q.get()
                    if hslot is None or stop_ev.is_set():
                        return
                    self._h2d_done[hslot].synchronize()
                    ptr = self.host_ring[hslot].data_ptr()
                    file_off = bidx * self.block_stride
                    got = 0
                    while got < self.block_stride:
                        n = self._libc.pread(
                            self._fd,
                            ctypes.c_void_p(ptr + got),
                            self.block_stride - got,
                            file_off + got,
                        )
                        if n <= 0:
                            err = ctypes.get_errno()
                            raise OSError(err, os.strerror(err))
                        got += n
                    if not self._use_o_direct:
                        os.posix_fadvise(self._fd, file_off, self.block_stride, os.POSIX_FADV_DONTNEED)
                    ready_q.put((bidx, hslot))
            except BaseException as e:
                io_err.append(e)
                ready_q.put(None)

        th = threading.Thread(target=_io_worker, daemon=True) if self.ram_cache_blocks < self.num_blocks else None
        if th is not None:
            th.start()

        def _schedule_h2d(target_bidx: int, vslot: int, wait_done: bool):
            if target_bidx < self.ram_cache_blocks:
                with torch.cuda.stream(self.copy_stream):
                    if wait_done:
                        self.copy_stream.wait_event(self._done_vram[vslot])
                    self.vram_ring[vslot].copy_(self.ram_cache[target_bidx], non_blocking=True)
                    self._ready_vram[vslot].record(self.copy_stream)
            else:
                item = ready_q.get()
                if item is None:
                    raise io_err[0]
                _, hslot = item
                with torch.cuda.stream(self.copy_stream):
                    if wait_done:
                        self.copy_stream.wait_event(self._done_vram[vslot])
                    self.vram_ring[vslot].copy_(self.host_ring[hslot], non_blocking=True)
                    self._h2d_done[hslot].record(self.copy_stream)
                    self._ready_vram[vslot].record(self.copy_stream)
                free_q.put(hslot)

        try:
            # Kick off block 0 H2D
            _schedule_h2d(0, 0, wait_done=False)

            for bidx in range(self.num_blocks):
                cur, nxt = bidx & 1, (bidx + 1) & 1
                if bidx + 1 < self.num_blocks:
                    _schedule_h2d(bidx + 1, nxt, wait_done=True)

                with torch.cuda.stream(self.comp_stream):
                    self.comp_stream.wait_event(self._ready_vram[cur])
                    yield bidx, self.vram_views[cur]
                    self._done_vram[cur].record(self.comp_stream)
        finally:
            stop_ev.set()
            try:
                free_q.put_nowait(None)
            except Exception:
                pass
            if th is not None:
                th.join(timeout=5.0)

    def close(self):
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
