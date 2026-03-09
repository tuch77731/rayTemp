import warp as wp
import numpy as np
import matplotlib.pyplot as plt
import time
from ray_trace_lens import Ray, LensSurface, trace_rays_kernel

wp.init()

def create_6p_lens():
    # 這裡使用一個典型的手機 6P 鏡頭設計參數 (參考自公開專利數據的簡化版)
    # 單位: mm
    # 12 個表面 (6 片鏡片) + 1 個影像面 + 1 個起始面 (孔徑光闌通常在第一或第二面)
    
    num_surfaces = 14
    surfaces_data = [LensSurface() for _ in range(num_surfaces)]
    
    # Surface 0: Start/Object plane
    surfaces_data[0].radius = 0.0
    surfaces_data[0].thickness = 10.0
    surfaces_data[0].ior = 1.0
    surfaces_data[0].aperture = 20.0 # 增大初始孔徑
    surfaces_data[0].z_pos = -10.0
    
    # Surface 1: L1 Front (Aspheric)
    surfaces_data[1].radius = 1.572
    surfaces_data[1].thickness = 0.552
    surfaces_data[1].ior = 1.544
    surfaces_data[1].aperture = 1.5 # 增加孔徑
    surfaces_data[1].z_pos = 0.0
    surfaces_data[1].is_aspheric = 1
    surfaces_data[1].k = -0.589
    surfaces_data[1].a4 = 0.021
    surfaces_data[1].a6 = 0.015
    surfaces_data[1].a8 = -0.012
    surfaces_data[1].a10 = 0.008

    # Surface 2: L1 Back (Aspheric)
    surfaces_data[2].radius = 5.234
    surfaces_data[2].thickness = 0.050
    surfaces_data[2].ior = 1.0
    surfaces_data[2].aperture = 2.0 # 增加孔徑
    surfaces_data[2].z_pos = 0.552
    surfaces_data[2].is_aspheric = 1
    surfaces_data[2].k = 0.0
    surfaces_data[2].a4 = -0.018
    surfaces_data[2].a6 = 0.025
    surfaces_data[2].a8 = -0.015

    # Surface 3: L2 Front (Aspheric)
    surfaces_data[3].radius = 4.821
    surfaces_data[3].thickness = 0.230
    surfaces_data[3].ior = 1.635
    surfaces_data[3].aperture = 2.0 # 增加孔徑
    surfaces_data[3].z_pos = 0.602
    surfaces_data[3].is_aspheric = 1
    surfaces_data[3].k = 0.0
    surfaces_data[3].a4 = -0.085
    surfaces_data[3].a6 = 0.062
    
    # Surface 4: L2 Back (Aspheric)
    surfaces_data[4].radius = 2.134
    surfaces_data[4].thickness = 0.380
    surfaces_data[4].ior = 1.0
    surfaces_data[4].aperture = 2.0 # 增加孔徑
    surfaces_data[4].z_pos = 0.832
    surfaces_data[4].is_aspheric = 1
    surfaces_data[4].k = -1.2
    surfaces_data[4].a4 = -0.045
    
    # Surface 5: L3 Front
    surfaces_data[5].radius = -15.0
    surfaces_data[5].thickness = 0.250
    surfaces_data[5].ior = 1.635
    surfaces_data[5].aperture = 2.0 # 增加孔徑
    surfaces_data[5].z_pos = 1.212
    surfaces_data[5].is_aspheric = 1
    surfaces_data[5].a4 = 0.012
    
    # Surface 6: L3 Back
    surfaces_data[6].radius = -25.0
    surfaces_data[6].thickness = 0.120
    surfaces_data[6].ior = 1.0
    surfaces_data[6].aperture = 2.0 # 增加孔徑
    surfaces_data[6].z_pos = 1.462
    surfaces_data[6].is_aspheric = 1
    surfaces_data[6].a4 = 0.015

    # Surface 7: L4 Front
    surfaces_data[7].radius = 2.5
    surfaces_data[7].thickness = 0.450
    surfaces_data[7].ior = 1.544
    surfaces_data[7].aperture = 3.0 # 增加孔徑
    surfaces_data[7].z_pos = 1.582
    surfaces_data[7].is_aspheric = 1
    
    # Surface 8: L4 Back
    surfaces_data[8].radius = 8.0
    surfaces_data[8].thickness = 0.150
    surfaces_data[8].ior = 1.0
    surfaces_data[8].aperture = 3.0 # 增加孔徑
    surfaces_data[8].z_pos = 2.032
    surfaces_data[8].is_aspheric = 1

    # Surface 9: L5 Front
    surfaces_data[9].radius = -5.0
    surfaces_data[9].thickness = 0.600
    surfaces_data[9].ior = 1.544
    surfaces_data[9].aperture = 3.0 # 增加孔徑
    surfaces_data[9].z_pos = 2.182
    surfaces_data[9].is_aspheric = 1
    
    # Surface 10: L5 Back
    surfaces_data[10].radius = -2.5
    surfaces_data[10].thickness = 0.200
    surfaces_data[10].ior = 1.0
    surfaces_data[10].aperture = 3.5 # 增加孔徑
    surfaces_data[10].z_pos = 2.782
    surfaces_data[10].is_aspheric = 1

    # Surface 11: L6 Front (Last Lens)
    surfaces_data[11].radius = 1.8
    surfaces_data[11].thickness = 0.500
    surfaces_data[11].ior = 1.544
    surfaces_data[11].aperture = 5.0 # 增加孔徑
    surfaces_data[11].z_pos = 2.982
    surfaces_data[11].is_aspheric = 1
    surfaces_data[11].k = -5.0
    surfaces_data[11].a4 = -0.05
    surfaces_data[11].a6 = 0.01
    
    # Surface 12: L6 Back
    surfaces_data[12].radius = 1.2
    surfaces_data[12].thickness = 0.800
    surfaces_data[12].ior = 1.0
    surfaces_data[12].aperture = 6.0 # 增加孔徑
    surfaces_data[12].z_pos = 3.482
    surfaces_data[12].is_aspheric = 1
    surfaces_data[12].k = -4.0
    surfaces_data[12].a4 = -0.06
    surfaces_data[12].a6 = 0.01

    # Surface 13: Image Plane
    surfaces_data[13].radius = 0.0
    surfaces_data[13].thickness = 0.0
    surfaces_data[13].ior = 1.0
    surfaces_data[13].aperture = 10.0 # 增加孔徑
    surfaces_data[13].z_pos = 4.282
    
    return surfaces_data

def run_6p_simulation():
    device = "cuda" if wp.get_cuda_devices() else "cpu"
    surfaces_data = create_6p_lens()
    num_surfaces = len(surfaces_data)
    surfaces_wp = wp.array(surfaces_data, dtype=LensSurface, device=device)
    
    num_rays = 50000
    print(f"Tracing {num_rays} rays through a 6P mobile lens system on {device}...")

    # 定義不同的視場 (Fields)
    fields = [0.0, 0.3, 0.6, 0.8, 1.0] # 歸一化視場
    max_angle = np.deg2rad(35.0) # 假設半視角 35 度
    
    results_by_field = []
    
    for f_idx, f_val in enumerate(fields):
        angle = f_val * max_angle
        
        # 生成該視場的射線 (在入瞳直徑內均勻分佈)
        # 簡單起見，入瞳設在第一面附近
        rays_org_np = np.zeros((num_rays, 3), dtype=np.float32)
        r = np.sqrt(np.random.rand(num_rays)) * 0.8 # 入瞳半徑約 0.8mm
        theta = np.random.rand(num_rays) * 2.0 * np.pi
        
        # 物點在無窮遠
        # 射線從物空間 (Z=-5) 出發，其 XY 位置應根據視場角度調整，以確保通過孔徑
        # 這裡簡單假設所有射線都能進入第一面
        # 使用正確的視場偏移，使斜射線通過 (0, 0, 0) 附近
        # 修正偏移量：tan(angle) * (z_plane - z_start) = tan(angle) * (-10.1 - (-10.1)) = 0 -> 錯了
        # 我們希望在 Z=0 處，主光線在 (0, 0, 0)
        # 所以在 Z=-10.1 處，Y 應為 -10.1 * tan(angle)
        rays_org_np[:, 0] = r * np.cos(theta)
        rays_org_np[:, 1] = r * np.sin(theta) - 10.1 * np.tan(angle) 
        rays_org_np[:, 2] = -10.1 # 起始位置
        
        rays_dir_np = np.zeros((num_rays, 3), dtype=np.float32)
        rays_dir_np[:, 0] = 0.0
        rays_dir_np[:, 1] = np.sin(angle)
        rays_dir_np[:, 2] = np.cos(angle)
        
        # DEBUG: 檢查第一條射線
        # print(f"Field {f_val}: Ray 0 org={rays_org_np[0]}, dir={rays_dir_np[0]}")
        
        rays_org_wp = wp.from_numpy(rays_org_np, dtype=wp.vec3, device=device)
        rays_dir_wp = wp.from_numpy(rays_dir_np, dtype=wp.vec3, device=device)
        output_pos_wp = wp.zeros(num_rays, dtype=wp.vec2, device=device)
        
        wp.launch(
            kernel=trace_rays_kernel,
            dim=num_rays,
            inputs=[rays_org_wp, rays_dir_wp, surfaces_wp, num_surfaces, output_pos_wp],
            device=device
        )
        
        res = output_pos_wp.numpy()
        valid_mask = res[:, 0] < 500.0
        valid_res = res[valid_mask]
        results_by_field.append(valid_res)
        print(f"Field {f_val:.1f}: {len(valid_res)} / {num_rays} rays traced successfully.")

    # 繪製 Spot Diagram
    plt.figure(figsize=(15, 6))
    for i, res in enumerate(results_by_field):
        plt.subplot(1, 5, i+1)
        if len(res) > 0:
            # 減去質心以觀察像差
            centroid = np.mean(res, axis=0)
            shifted_res = res - centroid
            plt.scatter(shifted_res[:, 0] * 1000, shifted_res[:, 1] * 1000, s=1, alpha=0.2)
            plt.title(f"Field {fields[i]:.1f}")
            plt.xlabel("um")
            plt.ylabel("um")
            plt.axis('equal')
            # 設置固定的範圍以便比較
            # plt.xlim(-50, 50)
            # plt.ylim(-50, 50)
            plt.xlim(-100, 100) # 擴大一點
            plt.ylim(-100, 100)
            plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("6p_lens_spot_diagram.png")
    
    # 打印一些質心位置來觀察畸變或視場位置
    print("\nField Centroids (mm):")
    for i, res in enumerate(results_by_field):
        if len(res) > 0:
            centroid = np.mean(res, axis=0)
            print(f"Field {fields[i]:.1f}: ({centroid[0]:.4f}, {centroid[1]:.4f})")
        else:
            print(f"Field {fields[i]:.1f}: No rays")

    print("6P lens spot diagram saved to 6p_lens_spot_diagram.png")

if __name__ == "__main__":
    run_6p_simulation()
