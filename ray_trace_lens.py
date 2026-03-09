import warp as wp
import numpy as np
import matplotlib.pyplot as plt

wp.init()

# -----------------------------------------------------------------------------
# 常數與結構定義
# -----------------------------------------------------------------------------

@wp.struct
class Ray:
    org: wp.vec3
    dir: wp.vec3

@wp.struct
class LensSurface:
    radius: float       # 球面半徑 (0 代表平面)
    thickness: float    # 到下一個表面的距離
    ior: float          # 該表面後的折射率
    aperture: float     # 孔徑大小 (半徑)
    z_pos: float        # 表面在 Z 軸的位置
    is_aspheric: int    # 是否為非球面 (0: 否, 1: 是)
    k: float            # 圓錐係數 (Conic constant)
    a4: float           # 4次項係數
    a6: float           # 6次項係數
    a8: float           # 8次項係數
    a10: float          # 10次項係數
    a12: float          # 12次項係數
    a14: float          # 14次項係數
    a16: float          # 16次項係數
    a18: float          # 18次項係數
    a20: float          # 20次項係數

# -----------------------------------------------------------------------------
# Warp 運算核心
# -----------------------------------------------------------------------------

@wp.func
def get_aspheric_z(r_sq: float, c: float, k: float, a4: float, a6: float, a8: float, a10: float, a12: float, a14: float, a16: float, a18: float, a20: float):
    """計算非球面在徑向距離 r 處的 Z 位移"""
    if 1.0 - (1.0 + k) * c * c * r_sq < 0.0:
        return 0.0
    
    z_conic = (c * r_sq) / (1.0 + wp.sqrt(1.0 - (1.0 + k) * c * c * r_sq))
    z_poly = a4 * r_sq * r_sq + a6 * r_sq * r_sq * r_sq + a8 * wp.pow(r_sq, 4.0) + a10 * wp.pow(r_sq, 5.0) + \
             a12 * wp.pow(r_sq, 6.0) + a14 * wp.pow(r_sq, 7.0) + a16 * wp.pow(r_sq, 8.0) + a18 * wp.pow(r_sq, 9.0) + a20 * wp.pow(r_sq, 10.0)
    return z_conic + z_poly

@wp.func
def get_aspheric_dz_dr(r: float, c: float, k: float, a4: float, a6: float, a8: float, a10: float, a12: float, a14: float, a16: float, a18: float, a20: float):
    """計算非球面 Z 對 r 的導數 (用於計算法向量)"""
    r_sq = r * r
    denom = wp.sqrt(1.0 - (1.0 + k) * c * c * r_sq)
    dz_dr_conic = (c * r) / (denom + 1e-12)
    dz_dr_poly = 4.0 * a4 * r * r_sq + 6.0 * a6 * r * r_sq * r_sq + 8.0 * a8 * wp.pow(r, 7.0) + 10.0 * a10 * wp.pow(r, 9.0) + \
                 12.0 * a12 * wp.pow(r, 11.0) + 14.0 * a14 * wp.pow(r, 13.0) + 16.0 * a16 * wp.pow(r, 15.0) + 18.0 * a18 * wp.pow(r, 17.0) + 20.0 * a20 * wp.pow(r, 19.0)
    return dz_dr_conic + dz_dr_poly

@wp.func
def eval_aspheric_f(t: float, ray: Ray, z_surf: float, c: float, k: float, a4: float, a6: float, a8: float, a10: float, a12: float, a14: float, a16: float, a18: float, a20: float):
    pos = ray.org + ray.dir * t
    r_sq = pos[0]*pos[0] + pos[1]*pos[1]
    z_asph = z_surf + get_aspheric_z(r_sq, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20)
    return pos[2] - z_asph

@wp.func
def intersect_aspheric(ray: Ray, z_surf: float, radius: float, k: float, a4: float, a6: float, a8: float, a10: float, a12: float, a14: float, a16: float, a18: float, a20: float):
    """使用 Newton-Raphson 迭代法計算射線與非球面的交點，若失敗則回退至二分法"""
    if wp.abs(radius) < 1e-6:
        return -1.0
        
    c = 1.0 / radius
    
    # 1. 嘗試 Newton 法
    # 初始猜測值：與頂點切平面的交點
    t = (z_surf - ray.org[2]) / ray.dir[2]
    
    if t < 0.0:
        center = wp.vec3(0.0, 0.0, z_surf + radius)
        t_sphere = intersect_sphere(ray, center, radius)
        if t_sphere > 0.0:
            t = t_sphere

    newton_success = int(0)
    for iter in range(10):
        pos = ray.org + ray.dir * t
        r_sq = pos[0]*pos[0] + pos[1]*pos[1]
        z_asph = z_surf + get_aspheric_z(r_sq, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20)
        
        f = pos[2] - z_asph
        if wp.abs(f) < 1e-7:
            newton_success = 1
            break
            
        r = wp.sqrt(r_sq)
        dz_dr = get_aspheric_dz_dr(r, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20)
        dr_dt = (pos[0] * ray.dir[0] + pos[1] * ray.dir[1]) / (r + 1e-9)
        df_dt = ray.dir[2] - dz_dr * dr_dt
        
        dt = f / (df_dt + 1e-9)
        t = t - dt
        
        if wp.abs(t) > 1e4 or wp.isnan(t):
            break

    if newton_success == 1:
        return t

    # 2. Newton 失敗，嘗試二分法 (Fallback)
    t_base = (z_surf - ray.org[2]) / ray.dir[2]
    f0 = eval_aspheric_f(t_base, ray, z_surf, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20)
    
    t0 = t_base
    t1 = t_base
    found_bracket = int(0)
    search_steps = 10
    step_size = 1.0 
    
    for j in range(1, search_steps + 1):
        t_try = t_base + float(j) * step_size
        f_try = eval_aspheric_f(t_try, ray, z_surf, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20)
        if f0 * f_try < 0.0:
            t0 = t_base
            t1 = t_try
            found_bracket = 1
            break
        t_try = t_base - float(j) * step_size
        f_try = eval_aspheric_f(t_try, ray, z_surf, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20)
        if f0 * f_try < 0.0:
            t0 = t_base
            t1 = t_try
            found_bracket = 1
            break
            
    if found_bracket == 1:
        for i in range(30):
            tm = 0.5 * (t0 + t1)
            fm = eval_aspheric_f(tm, ray, z_surf, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20)
            if wp.abs(fm) < 1e-7:
                return tm
            if f0 * fm < 0.0:
                t1 = tm
            else:
                t0 = tm
                f0 = fm
        return 0.5 * (t0 + t1)
            
    return -1.0

@wp.func
def get_aspheric_normal(pos: wp.vec3, z_surf: float, radius: float, k: float, a4: float, a6: float, a8: float, a10: float, a12: float, a14: float, a16: float, a18: float, a20: float):
    """計算非球面在某一點的法向量"""
    c = 1.0 / radius
    r_sq = pos[0]*pos[0] + pos[1]*pos[1]
    r = wp.sqrt(r_sq)
    dz_dr = get_aspheric_dz_dr(r, c, k, a4, a6, a8, a10, a12, a14, a16, a18, a20)
    
    if r < 1e-9:
        return wp.vec3(0.0, 0.0, -1.0 if radius > 0.0 else 1.0)
    
    # 切向量沿徑向為 (x/r, y/r, dz/dr)
    # 法向量與其垂直，梯度為 (-dz/dx, -dz/dy, 1)
    # dz/dx = dz/dr * dr/dx = dz/dr * (x/r)
    nx = -(pos[0] / r) * dz_dr
    ny = -(pos[1] / r) * dz_dr
    nz = 1.0
    
    n = wp.normalize(wp.vec3(nx, ny, nz))
    if radius > 0.0:
        return -n
    return n

@wp.func
def intersect_sphere(ray: Ray, center: wp.vec3, radius: float):
    """計算射線與球面的交點"""
    oc = ray.org - center
    b = wp.dot(oc, ray.dir)
    c = wp.dot(oc, oc) - radius * radius
    h = b * b - c
    
    if h < 0.0:
        return -1.0
    
    h = wp.sqrt(h)
    
    # 根據半徑正負判斷交點 (凸面或凹面)
    if radius > 0.0:
        t = -b - h
    else:
        t = -b + h
        
    return t

@wp.func
def intersect_plane(ray: Ray, z_pos: float):
    """計算射線與 XY 平面的交點"""
    if wp.abs(ray.dir[2]) < 1e-6:
        return -1.0
    t = (z_pos - ray.org[2]) / ray.dir[2]
    return t

@wp.kernel
def trace_rays_kernel(
    rays_org: wp.array(dtype=wp.vec3),
    rays_dir: wp.array(dtype=wp.vec3),
    surfaces: wp.array(dtype=LensSurface),
    num_surfaces: int,
    output_pos: wp.array(dtype=wp.vec2) # 最終成像面上的位置
):
    tid = wp.tid()
    
    curr_org = rays_org[tid]
    curr_dir = rays_dir[tid]
    
    n_curr = float(1.0) # 初始環境折射率 (空氣)
    
    valid = int(1)
    
    for i in range(num_surfaces):
        if valid == 0:
            break
            
        surf = surfaces[i]
        t = -1.0
        normal = wp.vec3(0.0, 0.0, 0.0)
        hit_pos = wp.vec3(0.0, 0.0, 0.0)
        
        if surf.is_aspheric == 1:
            # 非球面
            t = intersect_aspheric(Ray(org=curr_org, dir=curr_dir), surf.z_pos, surf.radius, surf.k, surf.a4, surf.a6, surf.a8, surf.a10, surf.a12, surf.a14, surf.a16, surf.a18, surf.a20)
            if t > 0.0:
                hit_pos = curr_org + curr_dir * t
                normal = get_aspheric_normal(hit_pos, surf.z_pos, surf.radius, surf.k, surf.a4, surf.a6, surf.a8, surf.a10, surf.a12, surf.a14, surf.a16, surf.a18, surf.a20)
        elif wp.abs(surf.radius) < 1e-6:
            # 平面
            t = intersect_plane(Ray(org=curr_org, dir=curr_dir), surf.z_pos)
            if t > 0.0:
                hit_pos = curr_org + curr_dir * t
                normal = wp.vec3(0.0, 0.0, -1.0 if curr_dir[2] > 0.0 else 1.0)
        else:
            # 球面
            center = wp.vec3(0.0, 0.0, surf.z_pos + surf.radius)
            t = intersect_sphere(Ray(org=curr_org, dir=curr_dir), center, surf.radius)
            if t > 0.0:
                hit_pos = curr_org + curr_dir * t
                normal = wp.normalize(hit_pos - center)
                if surf.radius > 0.0:
                    normal = -normal
        
        if t <= 0.0:
            valid = 0
            break
            
        # 檢查孔徑
        if wp.length(wp.vec2(hit_pos[0], hit_pos[1])) > surf.aperture:
            valid = 0
            break
            
        # 折射 (Snell's Law)
        n2 = surf.ior
        
        # 確保法向量與入射方向相反
        if wp.dot(curr_dir, normal) > 0.0:
            normal = -normal
            
        eta = n_curr / n2
        cos_theta1 = -wp.dot(normal, curr_dir)
        sin2_theta2 = eta * eta * (1.0 - cos_theta1 * cos_theta1)
        
        if sin2_theta2 > 1.0:
            # 全反射 (在此模擬中視為無效射線)
            valid = 0
            break
            
        cos_theta2 = wp.sqrt(1.0 - sin2_theta2)
        next_dir = eta * curr_dir + (eta * cos_theta1 - cos_theta2) * normal
        
        curr_org = hit_pos + next_dir * 1e-4 # 稍微偏移避免數值問題
        curr_dir = wp.normalize(next_dir)
        n_curr = n2

    if valid == 1:
        output_pos[tid] = wp.vec2(curr_org[0], curr_org[1])
    else:
        output_pos[tid] = wp.vec2(999.0, 999.0) # 無效標記

# -----------------------------------------------------------------------------
# 模擬執行
# -----------------------------------------------------------------------------

def run_ray_tracing():
    # 定義一個具有 12 個表面的複雜透鏡系統 (例如一個簡單的 6 枚透鏡雙高斯結構)
    # 這裡的參數是示意性的，用於展示系統處理 12 個表面的能力
    surfaces_data = []
    
    # 初始化所有表面
    for _ in range(13):
        surf = LensSurface()
        surf.radius = 0.0
        surf.thickness = 0.0
        surf.ior = 1.0
        surf.aperture = 10.0
        surf.z_pos = 0.0
        surf.is_aspheric = 0
        surf.k = 0.0
        surf.a4 = 0.0
        surf.a6 = 0.0
        surf.a8 = 0.0
        surf.a10 = 0.0
        surf.a12 = 0.0
        surf.a14 = 0.0
        surf.a16 = 0.0
        surf.a18 = 0.0
        surf.a20 = 0.0
        surfaces_data.append(surf)

    # 透鏡 1 (正透鏡)
    surfaces_data[0].radius = 30.0
    surfaces_data[0].thickness = 5.0
    surfaces_data[0].ior = 1.6
    surfaces_data[0].aperture = 15.0
    surfaces_data[0].z_pos = 0.0
    surfaces_data[0].is_aspheric = 1
    surfaces_data[0].k = -0.5
    surfaces_data[0].a4 = 1e-7
    
    surfaces_data[1].radius = -100.0
    surfaces_data[1].thickness = 1.0
    surfaces_data[1].ior = 1.0
    surfaces_data[1].aperture = 15.0
    surfaces_data[1].z_pos = 5.0
    
    # 透鏡 2 (負透鏡)
    surfaces_data[2].radius = 40.0
    surfaces_data[2].thickness = 2.0
    surfaces_data[2].ior = 1.7
    surfaces_data[2].aperture = 12.0
    surfaces_data[2].z_pos = 6.0
    
    surfaces_data[3].radius = 15.0
    surfaces_data[3].thickness = 3.0
    surfaces_data[3].ior = 1.0
    surfaces_data[3].aperture = 12.0
    surfaces_data[3].z_pos = 8.0
    
    # 透鏡 3 (正透鏡)
    surfaces_data[4].radius = 25.0
    surfaces_data[4].thickness = 4.0
    surfaces_data[4].ior = 1.5
    surfaces_data[4].aperture = 10.0
    surfaces_data[4].z_pos = 11.0
    
    surfaces_data[5].radius = -25.0
    surfaces_data[5].thickness = 2.0
    surfaces_data[5].ior = 1.0
    surfaces_data[5].aperture = 10.0
    surfaces_data[5].z_pos = 15.0
    
    # 透鏡 4 (正透鏡)
    surfaces_data[6].radius = 20.0
    surfaces_data[6].thickness = 4.0
    surfaces_data[6].ior = 1.5
    surfaces_data[6].aperture = 10.0
    surfaces_data[6].z_pos = 17.0
    
    surfaces_data[7].radius = -20.0
    surfaces_data[7].thickness = 3.0
    surfaces_data[7].ior = 1.0
    surfaces_data[7].aperture = 10.0
    surfaces_data[7].z_pos = 21.0
    
    # 透鏡 5 (負透鏡)
    surfaces_data[8].radius = -15.0
    surfaces_data[8].thickness = 2.0
    surfaces_data[8].ior = 1.7
    surfaces_data[8].aperture = 12.0
    surfaces_data[8].z_pos = 24.0
    
    surfaces_data[9].radius = -40.0
    surfaces_data[9].thickness = 1.0
    surfaces_data[9].ior = 1.0
    surfaces_data[9].aperture = 12.0
    surfaces_data[9].z_pos = 26.0
    
    # 透鏡 6 (正透鏡)
    surfaces_data[10].radius = 100.0
    surfaces_data[10].thickness = 5.0
    surfaces_data[10].ior = 1.6
    surfaces_data[10].aperture = 15.0
    surfaces_data[10].z_pos = 27.0
    
    surfaces_data[11].radius = -30.0
    surfaces_data[11].thickness = 30.0
    surfaces_data[11].ior = 1.0
    surfaces_data[11].aperture = 15.0
    surfaces_data[11].z_pos = 32.0
    
    # 影像面 (第 13 個表面)
    surfaces_data[12].radius = 0.0
    surfaces_data[12].thickness = 0.0
    surfaces_data[12].ior = 1.0
    surfaces_data[12].aperture = 20.0
    surfaces_data[12].z_pos = 62.0
    
    num_rays = 10000
    device = "cuda" if wp.get_cuda_devices() else "cpu"
    print(f"Tracing {num_rays} rays through a 12-surface lens system on {device}...")
    
    surfaces_wp = wp.array(surfaces_data, dtype=LensSurface, device=device)
    
    # 生成平行入射光
    rays_org_np = np.zeros((num_rays, 3), dtype=np.float32)
    # 在圓形孔徑內均勻分佈
    r = np.sqrt(np.random.rand(num_rays)) * 8.0
    theta = np.random.rand(num_rays) * 2.0 * np.pi
    rays_org_np[:, 0] = r * np.cos(theta)
    rays_org_np[:, 1] = r * np.sin(theta)
    rays_org_np[:, 2] = -10.0 # 從 Z=-10 開始
    
    rays_dir_np = np.zeros((num_rays, 3), dtype=np.float32)
    rays_dir_np[:, 2] = 1.0 # 沿 Z 軸正向
    
    rays_org_wp = wp.from_numpy(rays_org_np, dtype=wp.vec3, device=device)
    rays_dir_wp = wp.from_numpy(rays_dir_np, dtype=wp.vec3, device=device)
    output_pos_wp = wp.zeros(num_rays, dtype=wp.vec2, device=device)
    
    wp.launch(
        kernel=trace_rays_kernel,
        dim=num_rays,
        inputs=[rays_org_wp, rays_dir_wp, surfaces_wp, len(surfaces_data), output_pos_wp],
        device=device
    )
    
    res = output_pos_wp.numpy()
    valid_mask = res[:, 0] < 500.0
    valid_res = res[valid_mask]
    
    print(f"Valid rays: {len(valid_res)} / {num_rays}")
    
    # -------------------------------------------------------------------------
    # 計算 MTF (從 Spot Diagram 生成 PSF)
    # -------------------------------------------------------------------------
    from mtf_warp import MTFWarpSolver
    
    # 建立 2D 直方圖作為 PSF (Point Spread Function)
    grid_size = 512
    # 動態調整範圍
    if len(valid_res) > 0:
        max_r = np.max(np.abs(valid_res))
        limit = max_r * 1.1 if max_r > 0 else 0.05
    else:
        limit = 0.05
        
    print(f"PSF limit: {limit:.6f} mm")
    hist, xedges, yedges = np.histogram2d(
        valid_res[:, 0], valid_res[:, 1], 
        bins=grid_size, 
        range=[[-limit, limit], [-limit, limit]]
    )
    
    # 將 PSF 投影為 LSF (取中間行或平均)
    lsf_from_psf = np.sum(hist, axis=0)
    lsf_from_psf = lsf_from_psf / (np.max(lsf_from_psf) + 1e-9)
    
    # 使用之前的 MTFWarpSolver (雖然現在已經有 1D LSF 了，但為了展示集成)
    # 實際上可以直接對 lsf_from_psf 做 FFT
    from scipy.fft import rfft, rfftfreq
    mtf_values = np.abs(rfft(lsf_from_psf))
    mtf_values /= mtf_values[0]
    
    # 頻率軸 (假設單位是 mm, pixel size = 2*limit/grid_size)
    pixel_size = (2.0 * limit) / grid_size
    freqs = rfftfreq(grid_size, d=pixel_size) # cycles/mm
    
    # 繪製結果
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.scatter(valid_res[:, 0], valid_res[:, 1], s=1, alpha=0.3)
    plt.title("Spot Diagram")
    plt.xlabel("X (mm)")
    plt.ylabel("Y (mm)")
    plt.axis('equal')
    
    plt.subplot(1, 3, 2)
    plt.imshow(hist, extent=[-limit, limit, -limit, limit], cmap='viridis')
    plt.title("PSF (Simulated Image)")
    
    plt.subplot(1, 3, 3)
    plt.plot(freqs, mtf_values)
    plt.title("MTF (from Ray Tracing)")
    plt.xlabel("Frequency (lp/mm)")
    plt.ylabel("MTF")
    plt.xlim(0, 200) # 通常看 200 lp/mm 內
    plt.grid(True)
    
    plt.savefig("ray_trace_mtf_result.png")
    print("Ray tracing MTF result saved to ray_trace_mtf_result.png")
    
    return valid_res

if __name__ == "__main__":
    run_ray_tracing()
