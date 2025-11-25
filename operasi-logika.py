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

# Operasi logika
and_img = cv2.bitwise_and(bin1, bin2)
or_img = cv2.bitwise_or(bin1, bin2)
xor_img = cv2.bitwise_xor(bin1, bin2)
not_img = cv2.bitwise_not(bin1)

# Tampilkan hasil
plt.figure(figsize=(10,8))
plt.subplot(2,2,1), plt.imshow(and_img, cmap='gray'), plt.title("AND")
plt.subplot(2,2,2), plt.imshow(or_img, cmap='gray'), plt.title("OR")
plt.subplot(2,2,3), plt.imshow(xor_img, cmap='gray'), plt.title("XOR")
plt.subplot(2,2,4), plt.imshow(not_img, cmap='gray'), plt.title("NOT (img1)")
plt.show()