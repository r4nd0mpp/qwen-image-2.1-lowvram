import ctypes
import os
import queue
import tempfile
import threading
import time
import torch
import torch.nn.functional as F

# Exact Qwen-Image-2.1-Turbo block linear shapes (N, K) row-major INT8 -> .t() is col-major for TN _int_mm
D = 4096
MLP = 12288
BLOCK_SHAPES = [
    (D, D),      # attn.to_q       (16 MiB)
    (D, D),      # attn.to_k       (16 MiB)
    (D, D),      # attn.to_v       (16 MiB)
    (D, D),      # attn.to_out.0   (16 MiB)
    (MLP, D),    # img_mlp.gate    (48 MiB)
    (MLP, D),    # img_mlp.proj    (48 MiB)
    (D, MLP),    # img_mlp.out     (48 MiB)
]
BLOCK_BYTES = sum(n * k for n, k in BLOCK_SHAPES)  # 208 MiB exact
NUM_LAYERS = 32


def get_rss_and_swap_mb():
    rss = swap = 0.0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
            elif line.startswith("VmSwap:"):
                swap = int(line.split()[1]) / 1024.0
    return rss, swap


def slice_block_views(flat_u8):
    views = []
    off = 0
    for n, k in BLOCK_SHAPES:
        sz = n * k
        views.append(flat_u8[off : off + sz].view(torch.int8).view(n, k))
        off += sz
    return views


def make_test_file(path, num_blocks=8):
    # Write non-zero pattern once so NVMe actually allocates & reads real blocks
    chunk = os.urandom(4 * 1024 * 1024)
    chunks_per_block = BLOCK_BYTES // len(chunk)
    with open(path, "wb") as f:
        for _ in range(num_blocks):
            for _ in range(chunks_per_block):
                f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
    # Evict from OS page cache
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def bench_nvme_cold_read(path, num_blocks=8):
    buf = torch.empty(BLOCK_BYTES, dtype=torch.uint8, pin_memory=True)
    mv = memoryview(buf.numpy())
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        t0 = time.perf_counter()
        for b in range(num_blocks):
            off = b * BLOCK_BYTES
            got = 0
            while got < BLOCK_BYTES:
                data = os.pread(fd, BLOCK_BYTES - got, off + got)
                if not data:
                    raise EOFError("short read")
                mv[got : got + len(data)] = data
                got += len(data)
            os.posix_fadvise(fd, off, BLOCK_BYTES, os.POSIX_FADV_DONTNEED)
        dt = time.perf_counter() - t0
    finally:
        os.close(fd)
    total_gb = (num_blocks * BLOCK_BYTES) / 1e9
    print(f"NVMe cold pread -> pinned RAM ({num_blocks} x 208 MiB): {dt:.3f} s | {total_gb/dt:.2f} GB/s | {dt/num_blocks*1000:.1f} ms/block")

    # Also test O_DIRECT into 4K-aligned buffer -> pinned RAM (or directly into pinned RAM if 4K-aligned)
    ptr = buf.data_ptr()
    if ptr % 4096 == 0:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
        libc.pread.restype = ctypes.c_ssize_t
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        try:
            t0 = time.perf_counter()
            for b in range(num_blocks):
                off = b * BLOCK_BYTES
                got = 0
                while got < BLOCK_BYTES:
                    n = libc.pread(fd, ctypes.c_void_p(ptr + got), BLOCK_BYTES - got, off + got)
                    if n <= 0:
                        err = ctypes.get_errno()
                        raise OSError(err, os.strerror(err))
                    got += n
            dt_dir = time.perf_counter() - t0
        finally:
            os.close(fd)
        print(f"NVMe O_DIRECT -> pinned RAM   ({num_blocks} x 208 MiB): {dt_dir:.3f} s | {total_gb/dt_dir:.2f} GB/s | {dt_dir/num_blocks*1000:.1f} ms/block (0 page cache)")
    else:
        print(f"Pinned buffer ptr {hex(ptr)} not 4096-aligned; skipping direct O_DIRECT.")
    del buf


def bench_3tier_pipeline(path, num_file_blocks=8, host_ring_slots=4, include_sdpa=True):
    dev = torch.device("cuda:0")
    M = 4096
    S = 4352  # 4096 image + 256 text tokens

    # Allocate pinned host ring buffer (4 x 208 MiB = 832 MiB)
    host_ring = [torch.empty(BLOCK_BYTES, dtype=torch.uint8, pin_memory=True) for _ in range(host_ring_slots)]
    # Allocate 2-slot VRAM ring buffer (2 x 208 MiB = 416 MiB)
    vram_ring = [torch.empty(BLOCK_BYTES, dtype=torch.uint8, device=dev) for _ in range(2)]
    vram_views = [slice_block_views(slot) for slot in vram_ring]

    x = torch.randint(-127, 127, (M, D), dtype=torch.int8, device=dev)
    x_mlp = torch.randint(-127, 127, (M, MLP), dtype=torch.int8, device=dev)
    q = torch.randn(1, 32, S, 128, device=dev, dtype=torch.float16) if include_sdpa else None
    k = torch.randn(1, 32, S, 128, device=dev, dtype=torch.float16) if include_sdpa else None
    v = torch.randn(1, 32, S, 128, device=dev, dtype=torch.float16) if include_sdpa else None

    def run_layer(views):
        _ = torch._int_mm(x, views[0].t())
        _ = torch._int_mm(x, views[1].t())
        _ = torch._int_mm(x, views[2].t())
        if include_sdpa:
            _ = F.scaled_dot_product_attention(q, k, v)
        _ = torch._int_mm(x, views[3].t())
        _ = torch._int_mm(x, views[4].t())
        _ = torch._int_mm(x, views[5].t())
        _ = torch._int_mm(x_mlp, views[6].t())

    # Warmup
    vram_ring[0].copy_(host_ring[0], non_blocking=False)
    for _ in range(2):
        run_layer(vram_views[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)

    # 1. Resident compute baseline (32 layers, true D=4096)
    t0 = time.perf_counter()
    for _ in range(NUM_LAYERS):
        run_layer(vram_views[0])
    torch.cuda.synchronize()
    t_res = time.perf_counter() - t0

    # 2. 2-tier: Pinned RAM -> 2-slot VRAM async
    copy_s = torch.cuda.Stream(device=dev)
    comp_s = torch.cuda.Stream(device=dev)
    ready_vram = [torch.cuda.Event() for _ in range(2)]
    done_vram = [torch.cuda.Event() for _ in range(2)]
    for e in done_vram:
        e.record(comp_s)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.cuda.stream(copy_s):
        vram_ring[0].copy_(host_ring[0], non_blocking=True)
        ready_vram[0].record(copy_s)
    for i in range(NUM_LAYERS):
        cur, nxt = i & 1, (i + 1) & 1
        if i + 1 < NUM_LAYERS:
            with torch.cuda.stream(copy_s):
                copy_s.wait_event(done_vram[nxt])
                vram_ring[nxt].copy_(host_ring[(i + 1) % host_ring_slots], non_blocking=True)
                ready_vram[nxt].record(copy_s)
        with torch.cuda.stream(comp_s):
            comp_s.wait_event(ready_vram[cur])
            run_layer(vram_views[cur])
            done_vram[cur].record(comp_s)
    torch.cuda.synchronize()
    t_2tier = time.perf_counter() - t0

    # 3. 3-tier: NVMe O_DIRECT -> 4-slot Pinned RAM -> 2-slot VRAM -> GPU Compute
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
    libc.pread.restype = ctypes.c_ssize_t

    free_q = queue.Queue()
    ready_q = queue.Queue()
    for s in range(host_ring_slots):
        free_q.put(s)

    h2d_done = [torch.cuda.Event() for _ in range(host_ring_slots)]
    # Mark all host slots initially free on GPU
    for e in h2d_done:
        e.record(copy_s)
    torch.cuda.synchronize()

    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    io_err = []

    def io_worker():
        try:
            for i in range(NUM_LAYERS):
                slot_idx = free_q.get()
                h2d_done[slot_idx].synchronize()
                ptr = host_ring[slot_idx].data_ptr()
                off = (i % num_file_blocks) * BLOCK_BYTES
                got = 0
                while got < BLOCK_BYTES:
                    n = libc.pread(fd, ctypes.c_void_p(ptr + got), BLOCK_BYTES - got, off + got)
                    if n <= 0:
                        err = ctypes.get_errno()
                        raise OSError(err, os.strerror(err))
                    got += n
                ready_q.put((i, slot_idx))
        except Exception as e:
            io_err.append(e)
            ready_q.put(None)

    for e in done_vram:
        e.record(comp_s)
    torch.cuda.synchronize()

    th = threading.Thread(target=io_worker, daemon=True)
    t0 = time.perf_counter()
    th.start()

    # Prefetch layer 0
    item0 = ready_q.get()
    if item0 is None:
        raise io_err[0]
    _, hslot0 = item0
    with torch.cuda.stream(copy_s):
        vram_ring[0].copy_(host_ring[hslot0], non_blocking=True)
        h2d_done[hslot0].record(copy_s)
        ready_vram[0].record(copy_s)
    free_q.put(hslot0)

    for i in range(NUM_LAYERS):
        cur, nxt = i & 1, (i + 1) & 1
        if i + 1 < NUM_LAYERS:
            item_nxt = ready_q.get()
            if item_nxt is None:
                raise io_err[0]
            _, hslot_nxt = item_nxt
            with torch.cuda.stream(copy_s):
                copy_s.wait_event(done_vram[nxt])
                vram_ring[nxt].copy_(host_ring[hslot_nxt], non_blocking=True)
                h2d_done[hslot_nxt].record(copy_s)
                ready_vram[nxt].record(copy_s)
            free_q.put(hslot_nxt)
        with torch.cuda.stream(comp_s):
            comp_s.wait_event(ready_vram[cur])
            run_layer(vram_views[cur])
            done_vram[cur].record(comp_s)

    torch.cuda.synchronize()
    t_3tier = time.perf_counter() - t0
    th.join()
    os.close(fd)

    peak_vram = torch.cuda.max_memory_allocated(dev) / 1024**2
    rss_mb, swap_mb = get_rss_and_swap_mb()
    label = "GEMM+SDPA" if include_sdpa else "GEMM-only"
    print(f"\n--- 32L True Qwen-2.1 (D=4096, MLP=12288, 208 MiB/blk, {label}) ---")
    print(f"Resident compute (32L)                 : {t_res:.3f} s/step ({t_res/32*1000:.1f} ms/L)")
    print(f"2-Tier Pinned RAM -> VRAM async (32L)  : {t_2tier:.3f} s/step (+{(t_2tier-t_res)/t_res*100:.1f}%)")
    print(f"3-Tier NVMe O_DIRECT -> 4-slot RAM -> VRAM: {t_3tier:.3f} s/step (+{(t_3tier-t_res)/t_res*100:.1f}%)")
    print(f"Peak VRAM: {peak_vram:.1f} MiB | Process RSS: {rss_mb:.1f} MiB | Swap: {swap_mb:.1f} MiB")


def main():
    rss0, swap0 = get_rss_and_swap_mb()
    print(f"Initial RSS: {rss0:.1f} MiB | Swap: {swap0:.1f} MiB | Block size: {BLOCK_BYTES/1024**2:.2f} MiB")
    tmp_dir = "/home/srengg/Documents/qwen-image-2.1-research/outputs"
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_path = os.path.join(tmp_dir, "_nvme_bench_tmp.bin")
    try:
        print("Creating 8-block (1.66 GiB) test file on NVMe...")
        make_test_file(tmp_path, num_blocks=8)
        bench_nvme_cold_read(tmp_path, num_blocks=8)
        bench_3tier_pipeline(tmp_path, num_file_blocks=8, host_ring_slots=4, include_sdpa=True)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    main()
