import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

def generate_slanted_edge(width=256, height=256, angle=5, blur=1.0):
    """
    生成一個斜邊圖像（Slanted Edge）作為測試用。
    angle: 斜邊的角度（以度為單位）。
    blur: 高斯模糊半徑，模擬鏡頭散焦。
    """
    x = torch.linspace(-width//2, width//2, width)
    y = torch.linspace(-height//2, height//2, height)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    
    # 計算斜邊
    angle_rad = np.radians(angle)
    # 旋轉座標系
    dist = xx * np.cos(angle_rad) + yy * np.sin(angle_rad)
    
    # 理想的階躍函數
    edge = torch.where(dist > 0, 1.0, 0.0)
    
    # 模擬模糊 (使用 Gaussian Kernel)
    if blur > 0:
        # 簡單的 1D 卷積模擬模糊，或者直接用 sigmod 模擬
        edge = torch.sigmoid(dist / blur)
        
    return edge

def calculate_mtf(roi, device='cpu'):
    """
    使用 GPU 計算 MTF。
    roi: 2D 圖像 Tensor。
    """
    roi = roi.to(device)
    
    # 1. 計算每一行的導數（LSF）
    # 在這裡我們簡化：假設斜邊接近垂直，計算 x 方向的差分
    lsf = roi[:, 1:] - roi[:, :-1]
    
    # 2. 對 LSF 進行平均（投影）
    # 注意：實際 ISO 12233 會進行 oversampling，這裡先做簡化版本
    lsf_avg = lsf.mean(dim=0)
    
    # 3. FFT 得到 MTF
    mtf = torch.abs(torch.fft.rfft(lsf_avg))
    
    # 4. 歸一化
    mtf = mtf / mtf[0]
    
    return mtf

def fit_mtf(freq, mtf_values):
    """
    對 MTF 進行擬合（例如使用多項式）。
    """
    def model(f, a, b, c):
        return a * np.exp(-b * f) + c
    
    # 將數據轉回 CPU 進行擬合（Scipy curve_fit）
    freq_cpu = freq.cpu().numpy()
    mtf_cpu = mtf_values.cpu().numpy()
    
    popt, _ = curve_fit(model, freq_cpu, mtf_cpu, p0=[1, 1, 0])
    return popt, model(freq_cpu, *popt)

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 生成斜邊
    edge = generate_slanted_edge(blur=2.0).to(device)
    
    # 計算 MTF
    mtf = calculate_mtf(edge, device=device)
    
    # 頻率軸
    n = mtf.shape[0]
    freq = torch.linspace(0, 0.5, n).to(device)
    
    # 擬合
    popt, fitted_mtf = fit_mtf(freq, mtf)
    print(f"Fitted parameters: {popt}")
    
    # 繪圖驗證（如果環境支持）
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(edge.cpu().numpy(), cmap='gray')
    plt.title("Slanted Edge (ROI)")
    
    plt.subplot(1, 2, 2)
    plt.plot(freq.cpu().numpy(), mtf.cpu().numpy(), 'b.', label='Calculated MTF')
    plt.plot(freq.cpu().numpy(), fitted_mtf, 'r-', label='Fitted MTF')
    plt.xlabel("Frequency (cycles/pixel)")
    plt.ylabel("MTF")
    plt.legend()
    plt.title("MTF Calculation and Fitting")
    plt.savefig("mtf_result.png")
    print("Result saved to mtf_result.png")
