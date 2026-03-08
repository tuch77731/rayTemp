import warp as wp
import numpy as np
import time
from ray_trace_lens import LensSurface, trace_rays_kernel

# 初始化 Warp
wp.init()

def benchmark_ray_tracing(num_rays_list=[10000, 100000, 1000000, 10000000], iters=10):
    device = "cuda" if wp.get_cuda_devices() else "cpu"
    print(f"Ray Tracing Benchmark on {device}")
    print(f"{'Rays':<12} | {'Time (ms)':<10}")
    print("-" * 30)

    # 定義與 ray_trace_lens.py 相同的 12 面透鏡系統 (13 個表面包含影像面)
    surfaces_data = []
    
    def create_surf():
        s = LensSurface()
        s.radius = 0.0
        s.thickness = 0.0
        s.ior = 1.0
        s.aperture = 10.0
        s.z_pos = 0.0
        s.is_aspheric = 0
        s.k = 0.0
        s.a4 = 0.0
        s.a6 = 0.0
        s.a8 = 0.0
        s.a10 = 0.0
        s.a12 = 0.0
        s.a14 = 0.0
        s.a16 = 0.0
        s.a18 = 0.0
        s.a20 = 0.0
        return s

    # 初始化 13 個表面
    for _ in range(13):
        surfaces_data.append(create_surf())

    # 透鏡 1 (正透鏡)
    surfaces_data[0].radius = 30.0; surfaces_data[0].thickness = 5.0; surfaces_data[0].ior = 1.6; surfaces_data[0].aperture = 15.0; surfaces_data[0].z_pos = 0.0; surfaces_data[0].is_aspheric = 1; surfaces_data[0].k = -0.5; surfaces_data[0].a4 = 1e-7
    surfaces_data[1].radius = -100.0; surfaces_data[1].thickness = 1.0; surfaces_data[1].ior = 1.0; surfaces_data[1].aperture = 15.0; surfaces_data[1].z_pos = 5.0
    # 透鏡 2 (負透鏡)
    surfaces_data[2].radius = 40.0; surfaces_data[2].thickness = 2.0; surfaces_data[2].ior = 1.7; surfaces_data[2].aperture = 12.0; surfaces_data[2].z_pos = 6.0
    surfaces_data[3].radius = 15.0; surfaces_data[3].thickness = 3.0; surfaces_data[3].ior = 1.0; surfaces_data[3].aperture = 12.0; surfaces_data[3].z_pos = 8.0
    # 透鏡 3 (正透鏡)
    surfaces_data[4].radius = 25.0; surfaces_data[4].thickness = 4.0; surfaces_data[4].ior = 1.5; surfaces_data[4].aperture = 10.0; surfaces_data[4].z_pos = 11.0
    surfaces_data[5].radius = -25.0; surfaces_data[5].thickness = 2.0; surfaces_data[5].ior = 1.0; surfaces_data[5].aperture = 10.0; surfaces_data[5].z_pos = 15.0
    # 透鏡 4 (正透鏡)
    surfaces_data[6].radius = 20.0; surfaces_data[6].thickness = 4.0; surfaces_data[6].ior = 1.5; surfaces_data[6].aperture = 10.0; surfaces_data[6].z_pos = 17.0
    surfaces_data[7].radius = -20.0; surfaces_data[7].thickness = 3.0; surfaces_data[7].ior = 1.0; surfaces_data[7].aperture = 10.0; surfaces_data[7].z_pos = 21.0
    # 透鏡 5 (負透鏡)
    surfaces_data[8].radius = -15.0; surfaces_data[8].thickness = 2.0; surfaces_data[8].ior = 1.7; surfaces_data[8].aperture = 12.0; surfaces_data[8].z_pos = 24.0
    surfaces_data[9].radius = -40.0; surfaces_data[9].thickness = 1.0; surfaces_data[9].ior = 1.0; surfaces_data[9].aperture = 12.0; surfaces_data[9].z_pos = 26.0
    # 透鏡 6 (正透鏡)
    surfaces_data[10].radius = 100.0; surfaces_data[10].thickness = 5.0; surfaces_data[10].ior = 1.6; surfaces_data[10].aperture = 15.0; surfaces_data[10].z_pos = 27.0
    surfaces_data[11].radius = -30.0; surfaces_data[11].thickness = 30.0; surfaces_data[11].ior = 1.0; surfaces_data[11].aperture = 15.0; surfaces_data[11].z_pos = 32.0
    # 影像面
    surfaces_data[12].radius = 0.0; surfaces_data[12].thickness = 0.0; surfaces_data[12].ior = 1.0; surfaces_data[12].aperture = 20.0; surfaces_data[12].z_pos = 62.0
    
    surfaces_wp = wp.array(surfaces_data, dtype=LensSurface, device=device)

    for num_rays in num_rays_list:
        # 準備射線
        rays_org_np = np.zeros((num_rays, 3), dtype=np.float32)
        rays_dir_np = np.zeros((num_rays, 3), dtype=np.float32)
        
        # 均勻圓形分佈
        r = np.sqrt(np.random.rand(num_rays)) * 5.0
        theta = np.random.rand(num_rays) * 2.0 * np.pi
        rays_org_np[:, 0] = r * np.cos(theta)
        rays_org_np[:, 1] = r * np.sin(theta)
        rays_org_np[:, 2] = -10.0
        rays_dir_np[:, 2] = 1.0

        rays_org_wp = wp.from_numpy(rays_org_np, dtype=wp.vec3, device=device)
        rays_dir_wp = wp.from_numpy(rays_dir_np, dtype=wp.vec3, device=device)
        output_pos_wp = wp.zeros(shape=(num_rays,), dtype=wp.vec2, device=device)

        # 預熱
        num_surfaces = len(surfaces_data)
        wp.launch(trace_rays_kernel, dim=num_rays, inputs=[rays_org_wp, rays_dir_wp, surfaces_wp, num_surfaces, output_pos_wp], device=device)
        wp.synchronize()

        start = time.perf_counter()
        for _ in range(iters):
            wp.launch(trace_rays_kernel, dim=num_rays, inputs=[rays_org_wp, rays_dir_wp, surfaces_wp, num_surfaces, output_pos_wp], device=device)
        wp.synchronize()
        end = time.perf_counter()
        avg_time = (end - start) / iters * 1000

        print(f"{num_rays:<12,} | {avg_time:10.3f} ms")

if __name__ == "__main__":
    benchmark_ray_tracing()
