import numpy as np
import matplotlib.pyplot as plt
from bm3d import bm3d

from utils.common_utils import get_signal
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as ssim

def np_signal_plot(np_matrix, title, SignalType='Power'):
    plt.clf()
    if SignalType=='Power':
        fig = plt.imshow(np_matrix, interpolation = 'nearest')
    if SignalType=='IQ':
        I = np_matrix[:, :, 0]      # 实部
        Q = np_matrix[:, :, 1]      # 虚部
        power_lin = I**2 + Q**2     # 功率 |Z|^2
        power_db = 10 * np.log10(power_lin + 1e-12)  # 加小值防 log0
        fig = plt.imshow(power_db, interpolation='nearest', cmap='jet')
    fig.axes.get_xaxis().set_visible(False)
    fig.axes.get_yaxis().set_visible(False)
    plt.title(title)
    plt.axis('off')
    plt.pause(5) 

# 计算 SSIM
def calculate_ssim(original, denoised):
    # 找到图像的最大值和最小值
    max_val = np.max(original)
    min_val = np.min(original)
    # 将图像变换到非负范围
    original_shifted = original - min_val
    # 将图像归一化到 [0, 1] 范围内
    original_normalized = original_shifted.astype(np.float64) / (max_val - min_val)
    # 找到图像的最大值和最小值
    max_val = np.max(denoised)
    min_val = np.min(denoised)
    denoised_shifted = denoised - min_val    
    denoised_normalized = denoised_shifted.astype(np.float64) / (max_val - min_val)
    # 计算 SSIM
    if original_normalized.shape[-1] == 2:
        ssim_value1 = ssim(original_normalized[:,:,0], denoised_normalized[:,:,0], data_range=1.0)
        ssim_value2 = ssim(original_normalized[:,:,1], denoised_normalized[:,:,1], data_range=1.0)
        return (ssim_value1+ssim_value2)/2
    return ssim(original_normalized, denoised_normalized, data_range=1.0)

# BM3D 去噪
def denoise_image(noisy_image, lambda_param=0.2):
    denoised_image = bm3d(noisy_image, lambda_param)
    return denoised_image

if __name__ == "__main__":
    # 参数设置
    lambda_param = 0.2  # BM3D 去噪强度参数
    SignalType = 'IQ'  # 信号类型：'Power' 或 'IQ'

    fname = 'data/denoising/Dataset/SignalWithNoise_1.mat'
    noisy_image = get_signal(fname, SignalType=SignalType)
    fname = 'data/denoising/Dataset/Signal_1.mat'
    clean_image = get_signal(fname, SignalType=SignalType)    

    # BM3D 去噪
    denoised_image = denoise_image(noisy_image, lambda_param)

    psrn_noisy = compare_psnr(clean_image, denoised_image)
    ssim_value = calculate_ssim(clean_image, denoised_image)
    np_signal_plot(denoised_image, 'denoised Signal', SignalType=SignalType)
    print(f'PSNR of denoised image: {psrn_noisy:.2f} dB')
    print(f"SSIM between original and denoised image: {ssim_value:.4f}")

