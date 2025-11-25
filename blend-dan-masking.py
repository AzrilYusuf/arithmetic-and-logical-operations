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

# Contoh: Blend citra, lalu masking hasilnya
blend = cv2.addWeighted(img1, 0.5, img2, 0.5, 0)
masked_blend = cv2.bitwise_and(blend, blend, mask=bin1)

plt.imshow(masked_blend, cmap='gray'), plt.title("Masked Blend (bin1)")
plt.show()

# Contoh: Blend citra, lalu masking hasilnya
blend = cv2.addWeighted(img1, 0.5, img2, 0.5, 0)
masked_blend = cv2.bitwise_and(blend, blend, mask=bin1)

plt.imshow(masked_blend, cmap='gray'), plt.title("Masked Blend (bin1)")
plt.show()

# Step 1: Blending
blend = cv2.addWeighted(img1, 0.7, img2, 0.3, 0)

# Step 2: Threshold hasil blending
_, blend_bin = cv2.threshold(blend, 100, 255, cv2.THRESH_BINARY)

# Step 3: Masking citra asli dengan hasil threshold blending
final_result = cv2.bitwise_and(img1, img1, mask=blend_bin)

plt.figure(figsize=(10,3))
plt.subplot(1,3,1), plt.imshow(blend, cmap='gray'), plt.title("Blended")
plt.subplot(1,3,2), plt.imshow(blend_bin, cmap='gray'), plt.title("Biner dari Blended")
plt.subplot(1,3,3), plt.imshow(final_result, cmap='gray'), plt.title("Masking img1 dgn hasil")
plt.show()
