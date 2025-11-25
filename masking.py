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

# Ubah gambar ke biner dulu (thresholding)
_, bin1 = cv2.threshold(img1, 127, 255, cv2.THRESH_BINARY)
_, bin2 = cv2.threshold(img2, 127, 255, cv2.THRESH_BINARY)

# Masking: hanya tampilkan bagian citra 1 yang ditentukan oleh citra 2 (mask)
masked = cv2.bitwise_and(img1, img1, mask=bin2)

plt.imshow(masked, cmap='gray'), plt.title("Masking img1 dengan bin2")
plt.show()

# Baca gambar berwarna (RGB)
img_color = cv2.imread('./assets/image1.jpg')
img_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
img_color = cv2.resize(img_color, (img1.shape[1], img1.shape[0]))

# Pisahkan channel
r, g, b = cv2.split(img_color)

# Masking hanya pada channel Red menggunakan binarized mask
masked_r = cv2.bitwise_and(r, r, mask=bin1)

# Gabungkan kembali dengan channel lain
masked_rgb = cv2.merge([b, g, masked_r])

plt.imshow(masked_rgb)
plt.title("Masking pada channel R (merah)")
plt.show()
