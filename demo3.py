import matplotlib.pyplot as plt
import numpy as np
import urllib.request
import cv2

fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(np.random.randint(0, 255, (10, 10)))
ax.set_xlabel('eje x')
ax.set_ylabel('eje y')

print(fig)
print(ax)

url = 'https://cildata.crbs.ucsd.edu/media/images/13901/13901.tif'
resp = urllib.request.urlopen(url)
image_data = np.asarray(bytearray(resp.read()), dtype="uint8")
image = cv2.imdecode(image_data, cv2.IMREAD_UNCHANGED)

print("--- Imagen en escala de grises ---")
print(image)
print(image.shape)

url_rgb = 'https://github.com/guiwitz/PyImageCourse_beginner/raw/master/images/46658_784_B12_1.tif'
resp_rgb = urllib.request.urlopen(url_rgb)
image_rgb_data = np.asarray(bytearray(resp_rgb.read()), dtype="uint8")
image_rgb = cv2.imdecode(image_rgb_data, cv2.IMREAD_UNCHANGED)
image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_BGR2RGB)

print("--- Imagen RGB ---")
print(image_rgb.shape)

image_channel1 = image_rgb[:, :, 0]
image_channel2 = image_rgb[:, :, 1]
image_channel3 = image_rgb[:, :, 2]

print("--- Canales separados ---")
print(image_channel1)
print(image_channel2)
print(image_channel3)

print("--- Forma normal vs. aplanada (ravel) ---")
print(image_channel1.shape)
print(image_channel1.ravel().shape)

image_nuclei = image_rgb[:, :, 2]   
image_cells = image_rgb[:, :, 0]    

my_otsu_threshold, _ = cv2.threshold(image_nuclei, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("--- Umbral Otsu (núcleos) ---")
print(my_otsu_threshold)
mask_nuclei = image_nuclei > my_otsu_threshold

threshold2, _ = cv2.threshold(image_cells, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("--- Umbral Otsu (células) ---")
print(threshold2)
mask_cells = image_cells > threshold2

both_masks = mask_cells + mask_nuclei
combine_or = np.logical_or(mask_cells, mask_nuclei)

fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(image_rgb)

plt.figure()
plt.hist(image_channel1.ravel())

plt.figure()
plt.imshow(image_channel1)

plt.subplots(figsize=(5, 5))
plt.imshow(image_cells, cmap='gray')

bins = [10, 50, 100, 150, 200, 255]
plt.figure(figsize=(12, 8))
plt.hist(np.ravel(image_nuclei), bins=bins)

plt.subplots(figsize=(10, 10))
plt.imshow(both_masks, cmap='gray')

plt.subplots(figsize=(5, 5))
plt.imshow(mask_cells + mask_nuclei, cmap='gray')

plt.figure(figsize=(5, 5))
plt.imshow(combine_or, cmap='gray')

plt.show()