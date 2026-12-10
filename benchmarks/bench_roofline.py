import time
import torch
import torch.nn.functional as F

def main():
    assert torch.cuda.is_available(), "CUDA not available"
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} | SM {props.major}.{props.minor} | VRAM {props.total_memory / 1024**2:.0f} MiB")

    print("\n--- 1. Pinned PCIe H2D Bandwidth ---")
    for name, mb in [("Q4 block (~128 MB)", 128), ("INT8 block (~224 MB)", 224)]:
        nbytes = mb * 1024 * 1024
        host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        gpu = torch.empty(nbytes, dtype=torch.uint8, device=dev)
        for _ in range(3):
            gpu.copy_(host, non_blocking=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 10
        for _ in range(iters):
            gpu.copy_(host, non_blocking=True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        bw = (nbytes / 1e9) / dt
        print(f"{name:22s}: {dt*1000:6.2f} ms | {bw:5.2f} GB/s")
        del host, gpu
    torch.cuda.empty_cache()

    print("\n--- 2. Tensor Core Roofline (K=3072, N=12288) ---")
    for res_label, M in [("512x512 (M=1024)", 1024), ("1024x1024 (M=4096)", 4096)]:
        K, N = 3072, 12288
        flops = 2 * M * K * N

        a16 = torch.randn(M, K, device=dev, dtype=torch.float16)
        b16 = torch.randn(K, N, device=dev, dtype=torch.float16)
        for _ in range(5):
            _ = torch.mm(a16, b16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            _ = torch.mm(a16, b16)
        torch.cuda.synchronize()
        dt16 = (time.perf_counter() - t0) / iters
        tflops16 = (flops / 1e12) / dt16

        abf = a16.to(torch.bfloat16)
        bbf = b16.to(torch.bfloat16)
        for _ in range(5):
            _ = torch.mm(abf, bbf)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = torch.mm(abf, bbf)
        torch.cuda.synchronize()
        dtbf = (time.perf_counter() - t0) / iters
        tflopsbf = (flops / 1e12) / dtbf

        a8 = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8)
        b8 = torch.randint(-127, 127, (K, N), device=dev, dtype=torch.int8)
        for _ in range(5):
            _ = torch._int_mm(a8, b8)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = torch._int_mm(a8, b8)
        torch.cuda.synchronize()
        dt8 = (time.perf_counter() - t0) / iters
        tops8 = (flops / 1e12) / dt8

        print(f"{res_label:20s} | FP16: {dt16*1000:5.2f} ms ({tflops16:4.1f} TFLOPS) | BF16: {dtbf*1000:5.2f} ms ({tflopsbf:4.1f} TFLOPS) | INT8: {dt8*1000:5.2f} ms ({tops8:4.1f} TOPS) | INT8 vs FP16: {dt16/dt8:.2f}x")
        del a16, b16, abf, bbf, a8, b8
    torch.cuda.empty_cache()

    print("\n--- 3. SDPA / FlashAttention (B=1, H=24, D=128, FP16) ---")
    for res_label, S in [("512x512 (S=1280)", 1280), ("1024x1024 (S=4352)", 4352)]:
        q = torch.randn(1, 24, S, 128, device=dev, dtype=torch.float16)
        k = torch.randn(1, 24, S, 128, device=dev, dtype=torch.float16)
        v = torch.randn(1, 24, S, 128, device=dev, dtype=torch.float16)
        for _ in range(5):
            _ = F.scaled_dot_product_attention(q, k, v)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            _ = F.scaled_dot_product_attention(q, k, v)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        print(f"{res_label:20s}: {dt*1000:6.2f} ms/layer -> 32 layers = {dt*32:.3f} s/step")
        del q, k, v
    torch.cuda.empty_cache()

    print("\n--- 4. 32-Layer INT8 DiT Step (M=4096): Sequential Offload vs Async Double-Buffered ---")
    torch.cuda.reset_peak_memory_stats(dev)
    M, K, N_mlp = 4096, 3072, 12288
    shapes = [
        (K, 3 * K),
        (K, K),
        (K, N_mlp),
        (K, N_mlp),
        (N_mlp, K),
        (K, 20480),
    ]

    def make_host():
        return [torch.randint(-127, 127, s, dtype=torch.int8, pin_memory=True) for s in shapes]

    def make_gpu():
        return [torch.empty(s, dtype=torch.int8, device=dev) for s in shapes]

    host_layers = [make_host() for _ in range(2)]
    slots = [make_gpu(), make_gpu()]
    x = torch.randint(-127, 127, (M, K), dtype=torch.int8, device=dev)
    x_mlp = torch.randint(-127, 127, (M, N_mlp), dtype=torch.int8, device=dev)

    def run_layer_compute(slot):
        _ = torch._int_mm(x, slot[0])
        _ = torch._int_mm(x, slot[1])
        _ = torch._int_mm(x, slot[2])
        _ = torch._int_mm(x, slot[3])
        _ = torch._int_mm(x_mlp, slot[4])
        _ = torch._int_mm(x, slot[5])

    def copy_layer(src, dst):
        for s, d in zip(src, dst):
            d.copy_(s, non_blocking=True)

    copy_layer(host_layers[0], slots[0])
    for _ in range(2):
        run_layer_compute(slots[0])
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(32):
        run_layer_compute(slots[0])
    torch.cuda.synchronize()
    t_compute = time.perf_counter() - t0

    t0 = time.perf_counter()
    for i in range(32):
        copy_layer(host_layers[i % 2], slots[0])
        run_layer_compute(slots[0])
    torch.cuda.synchronize()
    t_seq = time.perf_counter() - t0

    copy_stream = torch.cuda.Stream(device=dev)
    comp_stream = torch.cuda.Stream(device=dev)
    ready_ev = [torch.cuda.Event() for _ in range(2)]
    done_ev = [torch.cuda.Event() for _ in range(2)]
    for ev in done_ev:
        ev.record(comp_stream)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.cuda.stream(copy_stream):
        copy_layer(host_layers[0], slots[0])
        ready_ev[0].record(copy_stream)

    for i in range(32):
        cur = i & 1
        nxt = (i + 1) & 1
        if i + 1 < 32:
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(done_ev[nxt])
                copy_layer(host_layers[(i + 1) % 2], slots[nxt])
                ready_ev[nxt].record(copy_stream)
        with torch.cuda.stream(comp_stream):
            comp_stream.wait_event(ready_ev[cur])
            run_layer_compute(slots[cur])
            done_ev[cur].record(comp_stream)

    torch.cuda.synchronize()
    t_async = time.perf_counter() - t0

    peak_mb = torch.cuda.max_memory_allocated(dev) / 1024**2
    overhead_seq = (t_seq - t_compute) / t_compute * 100
    overhead_async = (t_async - t_compute) / t_compute * 100
    print(f"Resident compute-only (32L): {t_compute:.3f} s/step")
    print(f"Sequential offload    (32L): {t_seq:.3f} s/step (+{overhead_seq:.1f}% offload overhead)")
    print(f"Async double-buffered (32L): {t_async:.3f} s/step (+{overhead_async:.1f}% offload overhead)")
    print(f"Peak VRAM allocated        : {peak_mb:.1f} MiB")

if __name__ == "__main__":
    main()
