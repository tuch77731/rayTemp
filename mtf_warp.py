import warp as wp
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
from scipy.optimize import curve_fit

# 初始化 Warp
wp.init()

# -----------------------------------------------------------------------------
# Warp Kernels
# -----------------------------------------------------------------------------

@wp.kernel
def compute_lsf_kernel(
    roi: wp.array2d(dtype=float),
    lsf: wp.array2d(dtype=float),
    width: int,
    height: int
):
    """
    計算每一行的差分 (LSF)，這是一個簡化的斜邊 MTF 核心。
    假設斜邊接近垂直，我們沿著 x 方向計算差分。
    """
    row, col = wp.tid()
    
    if row < height and col < width - 1:
        # 計算相鄰像素的差分
        val = roi[row, col + 1] - roi[row, col]
        # 存儲到 lsf 陣列
        lsf[row, col] = val

@wp.kernel
def project_lsf_kernel(
    lsf: wp.array2d(dtype=float),
    lsf_avg: wp.array(dtype=float),
    width: int,
    height: int
):
    """
    將所有行的 LSF 累加到 lsf_avg，以獲得投影後的 1D LSF。
    使用 wp.atomic_add 進行平行化累加。
    """
    row, col = wp.tid()
    
    if row < height and col < width - 1:
        val = lsf[row, col]
        wp.atomic_add(lsf_avg, col, val)

# -----------------------------------------------------------------------------
# MTF Solver Class
# -----------------------------------------------------------------------------

class MTFWarpSolver:
    def __init__(self, width, height, device="cuda"):
        self.width = width
        self.height = height
        self.device = device
        
        # 分配 Warp 陣列
        self.roi_wp = wp.zeros(shape=(height, width), dtype=float, device=device)
        self.lsf_wp = wp.zeros(shape=(height, width - 1), dtype=float, device=device)
        self.lsf_avg_wp = wp.zeros(shape=(width - 1,), dtype=float, device=device)

    def solve(self, roi_np):
        # 1. 將數據上傳至 GPU
        self.roi_wp = wp.from_numpy(roi_np.astype(np.float32), dtype=float, device=self.device)
        self.lsf_avg_wp.zero_()
        
        # 2. 計算 LSF
        wp.launch(
            kernel=compute_lsf_kernel,
            dim=(self.height, self.width - 1),
            inputs=[self.roi_wp, self.lsf_wp, self.width, self.height],
            device=self.device
        )
        
        # 3. 投影 LSF
        wp.launch(
            kernel=project_lsf_kernel,
            dim=(self.height, self.width - 1),
            inputs=[self.lsf_wp, self.lsf_avg_wp, self.width, self.height],
            device=self.device
        )
        
        # 4. 下載投影結果
        lsf_avg = self.lsf_avg_wp.numpy() / self.height
        
        # 5. 計算 MTF (使用 FFT)
        mtf = np.abs(rfft(lsf_avg))
        mtf = mtf / mtf[0]  # 歸一化
        
        return mtf

# -----------------------------------------------------------------------------
# Utility: Fitting and Data Generation
# -----------------------------------------------------------------------------

def generate_synthetic_edge(width, height, blur=2.0):
    """生成一個帶有模糊的垂直階躍，模擬 ROI"""
    x = np.linspace(-width//2, width//2, width)
    y = np.linspace(-height//2, height//2, height)
    xx, yy = np.meshgrid(x, y)
    
    # 使用 sigmoid 模擬模糊邊緣
    roi = 1.0 / (1.0 + np.exp(-xx / blur))
    # 加入微量雜訊
    roi += np.random.normal(0, 0.01, roi.shape)
    return roi

def mtf_model(f, a, b, c):
    """簡單的 MTF 擬合模型: 指數衰減"""
    return a * np.exp(-b * f) + c

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    W, H = 512, 512
    device = "cuda" if wp.get_cuda_devices() else "cpu"
    print(f"Using Warp device: {device}")
    
    # 1. 生成測試數據
    roi_data = generate_synthetic_edge(W, H, blur=3.0)
    
    # 2. 計算 MTF
    solver = MTFWarpSolver(W, H, device=device)
    mtf_values = solver.solve(roi_data)
    
    # 3. 頻率軸
    freqs = rfftfreq(W - 1, d=1.0)
    
    # 4. 進行 Fitting
    try:
        popt, _ = curve_fit(mtf_model, freqs, mtf_values, p0=[1.0, 10.0, 0.0])
        print(f"Fitting Parameters: a={popt[0]:.4f}, b={popt[1]:.4f}, c={popt[2]:.4f}")
        fitted_mtf = mtf_model(freqs, *popt)
    except Exception as e:
        print(f"Fitting failed: {e}")
        fitted_mtf = None

    # 5. 繪製結果
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(roi_data, cmap='gray')
    plt.title("Synthetic ROI (Slanted Edge)")
    plt.colorbar()
    
    plt.subplot(1, 2, 2)
    plt.plot(freqs, mtf_values, 'b.', label='Warp Calculated MTF')
    if fitted_mtf is not None:
        plt.plot(freqs, fitted_mtf, 'r-', label='Fitted MTF')
    plt.xlabel("Frequency (cycles/pixel)")
    plt.ylabel("MTF")
    plt.ylim(0, 1.1)
    plt.grid(True)
    plt.legend()
    plt.title("MTF Result with Warp Acceleration")
    
    plt.savefig("mtf_warp_result.png")
    print("Results saved to mtf_warp_result.png")
