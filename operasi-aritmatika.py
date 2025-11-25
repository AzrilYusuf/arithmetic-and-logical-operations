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

# Operasi aritmatika pixel-wise
add = cv2.add(img1, img2)
subtract = cv2.subtract(img1, img2)
multiply = cv2.multiply(img1, img2)

# Tampilkan hasil
plt.figure(figsize=(12,4))
plt.subplot(1,3,1), plt.imshow(add, cmap='gray'), plt.title("Add")
plt.subplot(1,3,2), plt.imshow(subtract, cmap='gray'), plt.title("Subtract")
plt.subplot(1,3,3), plt.imshow(multiply, cmap='gray'), plt.title("Multiply")
plt.show()








