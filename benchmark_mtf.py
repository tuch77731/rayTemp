import warp as wp
import numpy as np
import time
from scipy.fft import rfft
import matplotlib.pyplot as plt
from mtf_warp import MTFWarpSolver

# 初始化 Warp
wp.init()

def cpu_mtf(roi):
    # CPU 版 MTF 計算 (模擬 mtf_warp.py 中的邏輯)
    lsf = np.diff(roi, axis=1)
    lsf_avg = np.mean(lsf, axis=0)
    mtf = np.abs(rfft(lsf_avg))
    # mtf /= mtf[0] # 歸一化在 benchmark 中可以省略以減少開銷，或保留以保持公平
    return mtf

def benchmark_mtf(sizes=[512, 1024, 2048, 4096], iterations=50):
    device = "cuda" if wp.get_cuda_devices() else "cpu"
    print(f"Benchmarking on device: {device}")
    print(f"{'Size':<10} | {'CPU (ms)':<10} | {'GPU (ms)':<10} | {'Speedup':<10}")
    print("-" * 50)

    results = []

    for size in sizes:
        W, H = size, size
        roi_np = np.random.rand(H, W).astype(np.float32)
        
        # --- CPU Benchmark ---
        # 預熱
        cpu_mtf(roi_np)
        start_cpu = time.perf_counter()
        for _ in range(iterations):
            _ = cpu_mtf(roi_np)
        end_cpu = time.perf_counter()
        avg_cpu = (end_cpu - start_cpu) / iterations * 1000 # ms

        # --- GPU Benchmark (Warp) ---
        solver = MTFWarpSolver(W, H, device=device)
        # 預熱 (包括編譯)
        solver.solve(roi_np)
        wp.synchronize()
        
        start_gpu = time.perf_counter()
        for _ in range(iterations):
            _ = solver.solve(roi_np)
        wp.synchronize()
        end_gpu = time.perf_counter()
        avg_gpu = (end_gpu - start_gpu) / iterations * 1000 # ms

        speedup = avg_cpu / avg_gpu
        print(f"{str(size)+'x'+str(size):<10} | {avg_cpu:10.2f} | {avg_gpu:10.2f} | {speedup:10.2f}x")
        results.append((size, avg_cpu, avg_gpu))

    return results

if __name__ == "__main__":
    # 執行 Benchmark
    results = benchmark_mtf(sizes=[512, 1024, 2048, 4096], iterations=30)
    
    # 可選：細分 GPU 耗時 (H2D, Kernel, FFT)
    # 這部分可以用更精確的 wp.ScopedTimer 或者手動打點
    print("\nDetailed GPU Breakdown (Size 2048x2048):")
    size = 2048
    solver = MTFWarpSolver(size, size, device="cuda")
    roi_np = np.random.rand(size, size).astype(np.float32)
    
    # 預熱
    solver.solve(roi_np)
    
    t_h2d = 0.0
    t_kernel = 0.0
    t_fft = 0.0
    t_d2h = 0.0
    
    iters = 100
    from mtf_warp import compute_lsf_kernel, project_lsf_kernel
    # 預分配 GPU 陣列
    roi_wp = wp.zeros_like(solver.roi_wp)
    for _ in range(iters):
        # 模擬 solve 內部過程
        t0 = time.perf_counter()
        wp.copy(roi_wp, wp.from_numpy(roi_np, dtype=float, device="cpu"))
        wp.synchronize()
        t1 = time.perf_counter()
        t_h2d += (t1 - t0)
        
        solver.lsf_avg_wp.zero_()
        wp.launch(compute_lsf_kernel, dim=(size, size-1), inputs=[roi_wp, solver.lsf_wp, size, size], device="cuda")
        wp.launch(project_lsf_kernel, dim=(size, size-1), inputs=[solver.lsf_wp, solver.lsf_avg_wp, size, size], device="cuda")
        wp.synchronize()
        t2 = time.perf_counter()
        t_kernel += (t2 - t1)
        
        lsf_avg = solver.lsf_avg_wp.numpy()
        wp.synchronize()
        t3 = time.perf_counter()
        t_d2h += (t3 - t2)
        
        _ = rfft(lsf_avg)
        t4 = time.perf_counter()
        t_fft += (t4 - t3)

    print(f"  H2D Transfer: {t_h2d/iters*1000:.3f} ms")
    print(f"  GPU Kernels:  {t_kernel/iters*1000:.3f} ms")
    print(f"  D2H Transfer: {t_d2h/iters*1000:.3f} ms")
    print(f"  CPU FFT:      {t_fft/iters*1000:.3f} ms")
