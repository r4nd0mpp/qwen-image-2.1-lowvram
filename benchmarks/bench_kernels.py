import subprocess, threading, time
import torch
import triton
import triton.language as tl

@triton.jit
def matmul_int8_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    GROUP_M = 8
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, acc)

def triton_int8_mm(a, b):
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.int32)
    grid = (triton.cdiv(M, 128) * triton.cdiv(N, 128),)
    matmul_int8_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=128, BLOCK_N=128, BLOCK_K=64,
        num_warps=4, num_stages=3,
    )
    return c

def bench(fn, iters=25, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters

def sample_smi(stop_ev, samples):
    while not stop_ev.is_set():
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.gr,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active",
             "--format=csv,noheader,nounits"],
            text=True
        ).strip()
        samples.append(out)
        time.sleep(0.25)

def main():
    dev = torch.device("cuda:0")
    M, K, N = 4096, 3072, 12288
    flops = 2 * M * K * N

    a16 = torch.randn(M, K, device=dev, dtype=torch.float16)
    b16 = torch.randn(K, N, device=dev, dtype=torch.float16)
    b16_col = torch.randn(N, K, device=dev, dtype=torch.float16).t()

    a8 = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8)
    b8_row = torch.randint(-127, 127, (K, N), device=dev, dtype=torch.int8)
    b8_col = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8).t()

    stop_ev = threading.Event()
    samples = []
    th = threading.Thread(target=sample_smi, args=(stop_ev, samples), daemon=True)
    th.start()

    # 1. FP16 accum FP32 (default)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    dt = bench(lambda: torch.mm(a16, b16))
    print(f"FP16 (FP32 accum, NN)         : {dt*1000:6.2f} ms | {(flops/1e12)/dt:5.1f} TFLOPS")

    # 2. FP16 accum FP16 (reduced precision reduction)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    dt_rp = bench(lambda: torch.mm(a16, b16))
    print(f"FP16 (FP16 accum, NN)         : {dt_rp*1000:6.2f} ms | {(flops/1e12)/dt_rp:5.1f} TFLOPS")

    dt_rp_tn = bench(lambda: torch.mm(a16, b16_col))
    print(f"FP16 (FP16 accum, TN)         : {dt_rp_tn*1000:6.2f} ms | {(flops/1e12)/dt_rp_tn:5.1f} TFLOPS")

    # 3. INT8 _int_mm NN vs TN
    dt_i8_nn = bench(lambda: torch._int_mm(a8, b8_row))
    print(f"INT8 _int_mm (NN, row-major B): {dt_i8_nn*1000:6.2f} ms | {(flops/1e12)/dt_i8_nn:5.1f} TOPS")

    dt_i8_tn = bench(lambda: torch._int_mm(a8, b8_col))
    print(f"INT8 _int_mm (TN, col-major B): {dt_i8_tn*1000:6.2f} ms | {(flops/1e12)/dt_i8_tn:5.1f} TOPS")

    # 4. Triton INT8 GEMM (TN)
    dt_triton = bench(lambda: triton_int8_mm(a8, b8_col))
    print(f"Triton INT8 tl.dot (TN)       : {dt_triton*1000:6.2f} ms | {(flops/1e12)/dt_triton:5.1f} TOPS")

    stop_ev.set()
    th.join()

    print("\n--- Live GPU Telemetry Samples (gr_mhz, mem_mhz, pwr_W, temp_C, throttle_mask) ---")
    for s in samples[:8]:
        print(" ", s)
    if len(samples) > 8:
        print(f"  ... ({len(samples)} total samples) last: {samples[-1]}")

if __name__ == "__main__":
    main()
