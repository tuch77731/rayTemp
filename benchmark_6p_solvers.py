import warp as wp
import numpy as np
import time
from ray_trace_lens import Ray, LensSurface, get_aspheric_normal, intersect_plane, intersect_sphere, get_aspheric_z, get_aspheric_dz_dr, eval_aspheric_f
from trace_6p_lens import create_6p_lens

wp.init()

# -----------------------------------------------------------------------------
# 專門為 Benchmark 建立的交點函數 (回傳迭代次數)
# -----------------------------------------------------------------------------

@wp.func
def intersect_aspheric_newton_only(ray: Ray, z_surf: float, radius: float, k: float, a4: float, a6: float, a8: float, a10: float, a12: float, a14: float, a16: float, a18: float, a20: float, max_iter: int, tol: float):
    if wp.abs(radius) < 1e-6: return -1.0, 0, 0
    c = 1.0 / radius
    t = float((z_surf - ray.org[2]) / ray.dir[2])
    if t < 0.0:
        t_sphere = intersect_sphere(ray, wp.vec3(0.0, 0.0, z_surf + radius), radius)
        if t_sphere > 0.0: t = t_sphere

    success = int(0)
    final_it = int(0)
    for i in range(max_iter):
        pos = ray.org + ray.dir * t
        r_sq = pos[0]*pos[0] + pos[1]*pos[1]
        z_asph = z_surf + get_aspheric_z(r_sq, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20)
        f = pos[2] - z_asph
        if wp.abs(f) < tol:
            success = 1
            final_it = i + 1
            break
        r = wp.sqrt(r_sq)
        dz_dr = get_aspheric_dz_dr(r, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20)
        dr_dt = (pos[0] * ray.dir[0] + pos[1] * ray.dir[1]) / (r + 1e-9)
        df_dt = ray.dir[2] - dz_dr * dr_dt
        t = t - f / (df_dt + 1e-9)
        if wp.abs(t) > 1e4 or wp.isnan(t): break
    
    if success == 1:
        return t, final_it, 1
    else:
        return -1.0, max_iter, 0

@wp.func
def intersect_aspheric_bisection_only(ray: Ray, z_surf: float, radius: float, k: float, a4: float, a6: float, a8: float, a10: float, a12: float, a14: float, a16: float, a18: float, a20: float, max_iter: int, tol: float):
    if wp.abs(radius) < 1e-6: return -1.0, 0, 0
    c = 1.0 / radius
    t_base = float((z_surf - ray.org[2]) / ray.dir[2])
    f0 = float(eval_aspheric_f(t_base, ray, z_surf, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20))
    t0, t1 = float(t_base), float(t_base)
    found = int(0)
    for j in range(1, 11):
        t_try = t_base + float(j) * 0.5
        if f0 * eval_aspheric_f(t_try, ray, z_surf, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20) < 0.0:
            t0, t1, found = t_base, t_try, 1
            break
        t_try = t_base - float(j) * 0.5
        if f0 * eval_aspheric_f(t_try, ray, z_surf, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20) < 0.0:
            t0, t1, found = t_base, t_try, 1
            break
    if found == 0: return -1.0, 0, 0
    
    success = int(0)
    final_it = int(0)
    for i in range(max_iter):
        tm = 0.5 * (t0 + t1)
        fm = eval_aspheric_f(tm, ray, z_surf, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20)
        if wp.abs(fm) < tol:
            success = 1
            final_it = i + 1
            break
        if f0 * fm < 0.0: t1 = tm
        else:
            t0 = tm
            f0 = fm
    
    if success == 1:
        return tm, final_it, 1
    else:
        return 0.5 * (t0 + t1), max_iter, 1

# -----------------------------------------------------------------------------
# Benchmark Kernels
# -----------------------------------------------------------------------------

@wp.func
def intersect_aspheric_hybrid(ray: Ray, z_surf: float, radius: float, k: float, a4: float, a6: float, a8: float, a10: float, a12: float, a14: float, a16: float, a18: float, a20: float, max_iter: int, tol: float):
    # 1. Newton (10 iters)
    t, it, s = intersect_aspheric_newton_only(ray, z_surf, radius, k, a4, a6, a8, a10, a12, a14, a16, a18, a20, 10, tol)
    if s == 1: return t, it, 1
    # 2. Bisection (30 iters fallback)
    t_b, it_b, s_b = intersect_aspheric_bisection_only(ray, z_surf, radius, k, a4, a6, a8, a10, a12, a14, a16, a18, a20, 30, tol)
    return t_b, it + it_b, s_b

@wp.kernel
def benchmark_6p_kernel(
    rays_org: wp.array(dtype=wp.vec3),
    rays_dir: wp.array(dtype=wp.vec3),
    surfaces: wp.array(dtype=LensSurface),
    num_surfaces: int,
    results: wp.array(dtype=wp.vec3), # (success, total_iters, final_z)
    solver_type: int, # 0: Newton, 1: Bisection, 2: Hybrid
    max_iter: int,
    tol: float
):
    tid = wp.tid()
    curr_org = wp.vec3(rays_org[tid][0], rays_org[tid][1], rays_org[tid][2])
    curr_dir = wp.vec3(rays_dir[tid][0], rays_dir[tid][1], rays_dir[tid][2])
    
    n_curr = float(1.0)
    valid = int(1)
    total_it = int(0)
    
    for i in range(num_surfaces):
        if valid == 0: break
        surf = surfaces[i]
        t = float(-1.0)
        it = int(0)
        s = int(0)
        normal = wp.vec3(0.0, 0.0, 0.0)
        
        if surf.is_aspheric == 1:
            if solver_type == 0:
                t, it, s = intersect_aspheric_newton_only(Ray(org=curr_org, dir=curr_dir), surf.z_pos, surf.radius, surf.k, surf.a4, surf.a6, surf.a8, surf.a10, surf.a12, surf.a14, surf.a16, surf.a18, surf.a20, max_iter, tol)
            elif solver_type == 1:
                t, it, s = intersect_aspheric_bisection_only(Ray(org=curr_org, dir=curr_dir), surf.z_pos, surf.radius, surf.k, surf.a4, surf.a6, surf.a8, surf.a10, surf.a12, surf.a14, surf.a16, surf.a18, surf.a20, max_iter, tol)
            else:
                t, it, s = intersect_aspheric_hybrid(Ray(org=curr_org, dir=curr_dir), surf.z_pos, surf.radius, surf.k, surf.a4, surf.a6, surf.a8, surf.a10, surf.a12, surf.a14, surf.a16, surf.a18, surf.a20, max_iter, tol)
            total_it += it
            if s == 0: valid = 0
            else: normal = get_aspheric_normal(curr_org + curr_dir * t, surf.z_pos, surf.radius, surf.k, surf.a4, surf.a6, surf.a8, surf.a10, surf.a12, surf.a14, surf.a16, surf.a18, surf.a20)
        elif wp.abs(surf.radius) < 1e-6:
            t = (surf.z_pos - curr_org[2]) / curr_dir[2]
            if t < 0.0: valid = 0
            else: normal = wp.vec3(0.0, 0.0, -1.0 if curr_dir[2] > 0.0 else 1.0)
        else:
            t = intersect_sphere(Ray(org=curr_org, dir=curr_dir), wp.vec3(0.0, 0.0, surf.z_pos + surf.radius), surf.radius)
            if t < 0.0: valid = 0
            else:
                hit = curr_org + curr_dir * t
                normal = wp.normalize(hit - wp.vec3(0.0, 0.0, surf.z_pos + surf.radius))
                if surf.radius > 0.0: normal = -normal

        if valid == 1:
            hit_pos = curr_org + curr_dir * t
            if wp.length(wp.vec2(hit_pos[0], hit_pos[1])) > surf.aperture:
                valid = 0
            else:
                n2 = surf.ior
                if wp.dot(curr_dir, normal) > 0.0: normal = -normal
                eta = n_curr / n2
                cos1 = -wp.dot(normal, curr_dir)
                sin2 = eta * eta * (1.0 - cos1 * cos1)
                if sin2 > 1.0: valid = 0
                else:
                    new_dir = wp.normalize(eta * curr_dir + (eta * cos1 - wp.sqrt(1.0 - sin2)) * normal)
                    curr_dir = new_dir
                    curr_org = hit_pos + curr_dir * 1e-4
                    n_curr = n2

    results[tid] = wp.vec3(float(valid), float(total_it), curr_org[2])

def run_benchmark():
    device = "cuda" if wp.get_cuda_devices() else "cpu"
    surfaces_data = create_6p_lens()
    num_surfaces = len(surfaces_data)
    surfaces_wp = wp.array(surfaces_data, dtype=LensSurface, device=device)
    
    n = 1000000
    print(f"6P Lens Solver Benchmark ({n} rays, {device})")
    
    # 準備射線 (混合視場以增加測試多樣性)
    rays_org_np = np.zeros((n, 3), dtype=np.float32)
    rays_dir_np = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        f = (i % 5) * 0.2
        angle = f * np.deg2rad(35.0)
        r = np.sqrt(np.random.rand()) * 0.8
        theta = np.random.rand() * 2.0 * np.pi
        rays_org_np[i] = [r * np.cos(theta), r * np.sin(theta) - 10.1 * np.tan(angle), -10.1]
        rays_dir_np[i] = [0.0, np.sin(angle), np.cos(angle)]
        
    rays_org_wp = wp.from_numpy(rays_org_np, dtype=wp.vec3, device=device)
    rays_dir_wp = wp.from_numpy(rays_dir_np, dtype=wp.vec3, device=device)
    results_wp = wp.zeros(n, dtype=wp.vec3, device=device)
    
    # 預熱
    wp.launch(benchmark_6p_kernel, dim=n, inputs=[rays_org_wp, rays_dir_wp, surfaces_wp, num_surfaces, results_wp, 0, 10, 1e-7], device=device)
    wp.synchronize()

    configs = [
        ("Newton", 0, 10),
        ("Newton", 0, 20),
        ("Bisection", 1, 30),
        ("Bisection", 1, 50),
        ("Hybrid", 2, 0)
    ]
    
    print(f"{'Method':<15} | {'MaxIt':<6} | {'Time (ms)':<10} | {'Success%':<10} | {'AvgIt/Surf':<10}")
    print("-" * 65)
    
    for name, stype, mi in configs:
        start = time.perf_counter()
        wp.launch(benchmark_6p_kernel, dim=n, inputs=[rays_org_wp, rays_dir_wp, surfaces_wp, num_surfaces, results_wp, stype, mi, 1e-7], device=device)
        wp.synchronize()
        end = time.perf_counter()
        
        res = results_wp.numpy()
        success_rate = np.mean(res[:, 0]) * 100
        avg_it = np.mean(res[res[:, 0] == 1, 1]) / 12.0 # 只算非球面 (6片鏡片共12面)
        
        print(f"{name:<15} | {mi:<6} | {(end-start)*1000:10.2f} | {success_rate:9.2f}% | {avg_it:10.2f}")

if __name__ == "__main__":
    run_benchmark()
