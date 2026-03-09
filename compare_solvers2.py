import warp as wp
import numpy as np
import time

wp.init()


# 模擬 LensSurface 的參數
# c: 曲率 (1/R), k: 圓錐常數, a4...a20: 非球面係數
@wp.func
def get_aspheric_z_val(r_sq: float, c: float, k: float, a4: float, a6: float, a8: float, a10: float):
    # 簡化版，只測到 a10
    denom = 1.0 + wp.sqrt(1.0 - (1.0 + k) * c * c * r_sq)
    z_conic = (c * r_sq) / denom
    z_poly = a4 * r_sq * r_sq + a6 * r_sq * r_sq * r_sq + a8 * wp.pow(r_sq, 4.0) + a10 * wp.pow(r_sq, 5.0)
    return z_conic + z_poly


@wp.func
def get_aspheric_dz_dr_val(r: float, c: float, k: float, a4: float, a6: float, a8: float, a10: float):
    r_sq = r * r
    denom = wp.sqrt(1.0 - (1.0 + k) * c * c * r_sq)
    dz_dr_conic = (c * r) / (denom + 1e-12)
    dz_dr_poly = 4.0 * a4 * r * r_sq + 6.0 * a6 * r * r_sq * r_sq + 8.0 * a8 * wp.pow(r, 7.0) + 10.0 * a10 * wp.pow(r,
                                                                                                                    9.0)
    return dz_dr_conic + dz_dr_poly


# --- Newton Solver ---
@wp.func
def solve_newton(ray_org: wp.vec3, ray_dir: wp.vec3, z_surf: float, c: float, k: float, a4: float, a6: float, a8: float,
                 a10: float, max_iter: int, tol: float):
    # 初始猜測值：與頂點切平面的交點
    t = (z_surf - ray_org[2]) / ray_dir[2]

    iters = int(0)
    for i in range(max_iter):
        iters += 1
        pos = ray_org + ray_dir * t
        r_sq = pos[0] * pos[0] + pos[1] * pos[1]
        z_asph = z_surf + get_aspheric_z_val(r_sq, c, k, a4, a6, a8, a10)

        f = pos[2] - z_asph
        if wp.abs(f) < tol:
            return t, float(iters), 1  # 1 = success

        r = wp.sqrt(r_sq)
        dz_dr = get_aspheric_dz_dr_val(r, c, k, a4, a6, a8, a10)
        dr_dt = (pos[0] * ray_dir[0] + pos[1] * ray_dir[1]) / (r + 1e-9)
        df_dt = ray_dir[2] - dz_dr * dr_dt

        dt = f / (df_dt + 1e-9)
        t = t - dt

        # 檢查是否發散 (t 變得過大或 NaN)
        if wp.abs(t) > 1e6 or wp.isnan(t):
            return t, float(iters), 0  # 0 = failure

    return t, float(max_iter), 0


# --- Bisection Solver ---
@wp.func
def eval_f_asph(t_val: float, ray_org: wp.vec3, ray_dir: wp.vec3, z_surf: float, c: float, k: float, a4: float,
                a6: float, a8: float, a10: float):
    pos = ray_org + ray_dir * t_val
    r_sq = pos[0] * pos[0] + pos[1] * pos[1]
    z_asph = z_surf + get_aspheric_z_val(r_sq, c, k, a4, a6, a8, a10)
    return pos[2] - z_asph


@wp.func
def solve_bisection(ray_org: wp.vec3, ray_dir: wp.vec3, z_surf: float, c: float, k: float, a4: float, a6: float,
                    a8: float, a10: float, max_iter: int, tol: float):
    # 優化搜尋範圍 [t0, t1]
    # t_base 是與頂點切平面的距離
    t_base = (z_surf - ray_org[2]) / ray_dir[2]

    # 在 t_base 附近搜尋括號
    # 嘗試 [-1, 1], [-5, 5], [-20, 20] 等範圍
    t0 = t_base
    t1 = t_base
    f0 = eval_f_asph(t_base, ray_org, ray_dir, z_surf, c, k, a4, a6, a8, a10)

    found = int(0)
    search_steps = 10
    step_size = 1.0  # 1mm

    for j in range(1, search_steps + 1):
        # 往正向找
        t_try = t_base + float(j) * step_size
        f_try = eval_f_asph(t_try, ray_org, ray_dir, z_surf, c, k, a4, a6, a8, a10)
        if f0 * f_try < 0.0:
            t0 = t_base
            t1 = t_try
            f1 = f_try
            found = 1
            break
        # 往反向找
        t_try = t_base - float(j) * step_size
        f_try = eval_f_asph(t_try, ray_org, ray_dir, z_surf, c, k, a4, a6, a8, a10)
        if f0 * f_try < 0.0:
            t0 = t_base
            t1 = t_try
            f1 = f_try
            found = 1
            break

    if found == 0:
        return t_base, 0.0, 0

    iters = int(0)
    for i in range(max_iter):
        iters += 1
        tm = 0.5 * (t0 + t1)
        fm = eval_f_asph(tm, ray_org, ray_dir, z_surf, c, k, a4, a6, a8, a10)

        if wp.abs(fm) < tol or wp.abs(t1 - t0) < tol:
            return tm, float(iters), 1

        if f0 * fm < 0.0:
            t1 = tm
            # f1 = fm (f1 沒用到)
        else:
            t0 = tm
            f0 = fm

    return 0.5 * (t0 + t1), float(max_iter), 0


@wp.func
def solve_hybrid(ray_org: wp.vec3, ray_dir: wp.vec3, z_surf: float, c: float, k: float, a4: float, a6: float, a8: float,
                 a10: float, max_iter: int, tol: float):
    # 先用 Newton
    t_n, it_n, s_n = solve_newton(ray_org, ray_dir, z_surf, c, k, a4, a6, a8, a10, 10, tol)
    if s_n == 1:
        return t_n, it_n, 1
    
    # 失敗後回退到二分法
    t_b, it_b, s_b = solve_bisection(ray_org, ray_dir, z_surf, c, k, a4, a6, a8, a10, 50, tol)
    return t_b, it_n + it_b, s_b


@wp.kernel
def kernel_newton(
    ray_orgs: wp.array(dtype=wp.vec3),
    ray_dirs: wp.array(dtype=wp.vec3),
    results: wp.array(dtype=wp.vec3),
    c: float, k: float, a4: float, a6: float, a8: float, a10: float,
    max_iter: int, tol: float
):
    tid = wp.tid()
    org = ray_orgs[tid]
    dir = ray_dirs[tid]
    t, it, s = solve_newton(org, dir, 0.0, c, k, a4, a6, a8, a10, max_iter, tol)
    results[tid] = wp.vec3(t, it, float(s))

@wp.kernel
def kernel_bisection(
    ray_orgs: wp.array(dtype=wp.vec3),
    ray_dirs: wp.array(dtype=wp.vec3),
    results: wp.array(dtype=wp.vec3),
    c: float, k: float, a4: float, a6: float, a8: float, a10: float,
    max_iter: int, tol: float
):
    tid = wp.tid()
    org = ray_orgs[tid]
    dir = ray_dirs[tid]
    t, it, s = solve_bisection(org, dir, 0.0, c, k, a4, a6, a8, a10, max_iter, tol)
    results[tid] = wp.vec3(t, it, float(s))

@wp.kernel
def kernel_hybrid(
    ray_orgs: wp.array(dtype=wp.vec3),
    ray_dirs: wp.array(dtype=wp.vec3),
    results: wp.array(dtype=wp.vec3),
    c: float, k: float, a4: float, a6: float, a8: float, a10: float,
    max_iter: int, tol: float
):
    tid = wp.tid()
    org = ray_orgs[tid]
    dir = ray_dirs[tid]
    t, it, s = solve_hybrid(org, dir, 0.0, c, k, a4, a6, a8, a10, max_iter, tol)
    results[tid] = wp.vec3(t, it, float(s))


def run_benchmark():
    n = 100000 # 增加樣本數以獲得更穩定的計時
    ray_orgs = wp.array(np.array([[0.0, 0.0, -5.0] for _ in range(n)], dtype=np.float32), dtype=wp.vec3)
    angles = np.linspace(-0.8, 0.8, n)
    dirs = []
    for a in angles:
        dirs.append([np.sin(a), 0.0, np.cos(a)])
    ray_dirs = wp.array(np.array(dirs, dtype=np.float32), dtype=wp.vec3)

    results_newton = wp.zeros(n, dtype=wp.vec3)
    results_bisection = wp.zeros(n, dtype=wp.vec3)
    results_hybrid = wp.zeros(n, dtype=wp.vec3)

    c, k = 0.2, -1.0
    a4, a6, a8, a10 = 1e-3, 1e-5, 1e-7, 1e-9
    max_iter, tol = 50, 1e-7

    # 預熱 (包括編譯)
    wp.launch(kernel_newton, dim=n, inputs=[ray_orgs, ray_dirs, results_newton, c, k, a4, a6, a8, a10, max_iter, tol])
    wp.launch(kernel_bisection, dim=n, inputs=[ray_orgs, ray_dirs, results_bisection, c, k, a4, a6, a8, a10, max_iter, tol])
    wp.launch(kernel_hybrid, dim=n, inputs=[ray_orgs, ray_dirs, results_hybrid, c, k, a4, a6, a8, a10, max_iter, tol])
    wp.synchronize()

    iters_list = [1, 5, 10, 50]
    
    print(f"Benchmark for {n} rays with varying max_iter:")
    print(f"{'Method':<15} | {'Max Iter':<8} | {'Time (ms)':<10} | {'Success Rate':<15} | {'Avg Iters':<10}")
    print("-" * 75)

    for mi in iters_list:
        # Newton
        start = time.perf_counter()
        wp.launch(kernel_newton, dim=n, inputs=[ray_orgs, ray_dirs, results_newton, c, k, a4, a6, a8, a10, mi, tol])
        wp.synchronize()
        t_n = (time.perf_counter() - start) * 1000
        
        data_n = results_newton.numpy()
        suc_n = np.sum(data_n[:, 2])
        rate_n = suc_n / n * 100
        avg_it_n = np.mean(data_n[data_n[:, 2] == 1, 1]) if suc_n > 0 else 0
        print(f"{'Newton':<15} | {mi:<8} | {t_n:10.2f} | {rate_n:14.2f}% | {avg_it_n:10.2f}")

        # Bisection
        start = time.perf_counter()
        wp.launch(kernel_bisection, dim=n, inputs=[ray_orgs, ray_dirs, results_bisection, c, k, a4, a6, a8, a10, mi, tol])
        wp.synchronize()
        t_b = (time.perf_counter() - start) * 1000
        
        data_b = results_bisection.numpy()
        suc_b = np.sum(data_b[:, 2])
        rate_b = suc_b / n * 100
        avg_it_b = np.mean(data_b[data_b[:, 2] == 1, 1]) if suc_b > 0 else 0
        print(f"{'Bisection':<15} | {mi:<8} | {t_b:10.2f} | {rate_b:14.2f}% | {avg_it_b:10.2f}")
        print("-" * 75)

    # Hybrid (獨立測試一次，因為內部固定了 max_iter)
    start = time.perf_counter()
    wp.launch(kernel_hybrid, dim=n, inputs=[ray_orgs, ray_dirs, results_hybrid, c, k, a4, a6, a8, a10, 50, tol])
    wp.synchronize()
    t_h = (time.perf_counter() - start) * 1000
    
    data_h = results_hybrid.numpy()
    suc_h = np.sum(data_h[:, 2])
    rate_h = suc_h / n * 100
    avg_it_h = np.mean(data_h[data_h[:, 2] == 1, 1]) if suc_h > 0 else 0
    print(f"{'Hybrid (N10+B50)':<15} | {'-':<8} | {t_h:10.2f} | {rate_h:14.2f}% | {avg_it_h:10.2f}")
    print("-" * 75)


if __name__ == "__main__":
    run_benchmark()