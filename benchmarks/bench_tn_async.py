import time
import torch

def main():
    dev = torch.device("cuda:0")
    M, K, N_mlp = 4096, 3072, 12288
    # Store weights as (N, K) row-major -> .t() is (K, N) col-major for TN _int_mm
    nk_shapes = [
        (3 * K, K),   # 28.3 MB
        (K, K),       # 9.4 MB
        (N_mlp, K),   # 37.7 MB
        (N_mlp, K),   # 37.7 MB
        (K, N_mlp),   # 37.7 MB
        (20480, K),   # 62.9 MB -> total ~213.7 MB/layer
    ]

    def make_host():
        return [torch.randint(-127, 127, s, dtype=torch.int8, pin_memory=True) for s in nk_shapes]

    def make_gpu():
        return [torch.empty(s, dtype=torch.int8, device=dev) for s in nk_shapes]

    host_layers = [make_host() for _ in range(2)]
    slots = [make_gpu(), make_gpu()]
    x = torch.randint(-127, 127, (M, K), dtype=torch.int8, device=dev)
    x_mlp = torch.randint(-127, 127, (M, N_mlp), dtype=torch.int8, device=dev)

    def run_layer(slot):
        _ = torch._int_mm(x, slot[0].t())
        _ = torch._int_mm(x, slot[1].t())
        _ = torch._int_mm(x, slot[2].t())
        _ = torch._int_mm(x, slot[3].t())
        _ = torch._int_mm(x_mlp, slot[4].t())
        _ = torch._int_mm(x, slot[5].t())

    def copy_layer(src, dst):
        for s, d in zip(src, dst):
            d.copy_(s, non_blocking=True)

    torch.cuda.reset_peak_memory_stats(dev)
    copy_layer(host_layers[0], slots[0])
    for _ in range(3):
        run_layer(slots[0])
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(32):
        run_layer(slots[0])
    torch.cuda.synchronize()
    t_res = time.perf_counter() - t0

    t0 = time.perf_counter()
    for i in range(32):
        copy_layer(host_layers[i % 2], slots[0])
        run_layer(slots[0])
    torch.cuda.synchronize()
    t_seq = time.perf_counter() - t0

    copy_s = torch.cuda.Stream(device=dev)
    comp_s = torch.cuda.Stream(device=dev)
    ready = [torch.cuda.Event() for _ in range(2)]
    done = [torch.cuda.Event() for _ in range(2)]
    for e in done:
        e.record(comp_s)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.cuda.stream(copy_s):
        copy_layer(host_layers[0], slots[0])
        ready[0].record(copy_s)

    for i in range(32):
        cur, nxt = i & 1, (i + 1) & 1
        if i + 1 < 32:
            with torch.cuda.stream(copy_s):
                copy_s.wait_event(done[nxt])
                copy_layer(host_layers[(i + 1) % 2], slots[nxt])
                ready[nxt].record(copy_s)
        with torch.cuda.stream(comp_s):
            comp_s.wait_event(ready[cur])
            run_layer(slots[cur])
            done[cur].record(comp_s)

    torch.cuda.synchronize()
    t_async = time.perf_counter() - t0

    peak_mb = torch.cuda.max_memory_allocated(dev) / 1024**2
    print(f"32L TN INT8 Resident        : {t_res:.3f} s/step")
    print(f"32L TN INT8 Seq offload     : {t_seq:.3f} s/step (+{(t_seq-t_res)/t_res*100:.1f}%)")
    print(f"32L TN INT8 Async 2-buf     : {t_async:.3f} s/step (+{(t_async-t_res)/t_res*100:.1f}%)")
    print(f"Peak VRAM allocated         : {peak_mb:.1f} MiB")

if __name__ == "__main__":
    main()
