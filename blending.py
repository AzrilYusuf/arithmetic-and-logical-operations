import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use('TkAgg')

# Load 2 citra grayscale (harus sama ukuran)
img1 = cv2.imread('./assets/image1.jpg', cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('./assets/image2.jpg', cv2.IMREAD_GRAYSCALE)

# Resize agar sama ukuran jika perlu
img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

# Tampilan citra
plt.subplot(1, 2, 1), plt.imshow(img1, cmap='gray'), plt.title("Citra 1")
plt.subplot(1, 2, 2), plt.imshow(img2, cmap='gray'), plt.title("Citra 2")
plt.show()

# Blending dengan alpha (berat proporsi)
alpha = 0.6
beta = 0.4
blended = cv2.addWeighted(img1, alpha, img2, beta, 0)

plt.imshow(blended, cmap='gray'), plt.title(f"Blended (alpha={alpha}, beta={beta})")
plt.show()

alphas = [0.2, 0.5, 0.8]
for alpha in alphas:
    beta = 1 - alpha
    blended = cv2.addWeighted(img1, alpha, img2, beta, 0)
    plt.imshow(blended, cmap='gray')
    plt.title(f'Alpha: {alpha}, Beta: {beta}')
    plt.show()
