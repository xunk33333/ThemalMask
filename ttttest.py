import numpy as np
from scipy.signal import fftconvolve
import matplotlib.pyplot as plt

# === Step 1: 加载或生成 Green's Function (G) ===
# 假设这是稳态 2D Green's Function 样例（高斯分布模拟热扩散）
def generate_greens_function(size=64, sigma=5):
    x = np.linspace(-size//2, size//2, size)
    y = np.linspace(-size//2, size//2, size)
    X, Y = np.meshgrid(x, y)
    G = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    G /= np.sum(G)  # 归一化
    return G

G = generate_greens_function(size=64, sigma=6)

# === Step 2: 模拟 Chiplet 功耗分布 ===
P = np.zeros((64, 64))
P[30:34, 30:34] = 10.0  # 中心4×4网格，10W
P[10:14, 45:49] = 5.0   # 另一处，5W

# === Step 3: 卷积计算温度分布 ===
# 假设单位Green's Function响应温升为 1°C/W
T = fftconvolve(P, G, mode='same')

# === Step 4: 可视化结果 ===
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.title("功耗分布 (W)")
plt.imshow(P, cmap='hot')
plt.colorbar()

plt.subplot(1,2,2)
plt.title("温度分布 (°C 增量)")
plt.imshow(T, cmap='hot')
plt.colorbar()

# plt.show()  
plt.savefig('thermal_distribution.png') 