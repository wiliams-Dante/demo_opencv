import cv2
import numpy as np
import matplotlib.pyplot as plt
import urllib.request

my_address = 'https://cildata.crbs.ucsd.edu/media/images/13901/13901.tif'
my_photo = 'https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSSu26Vn3tD77UX1LPRfy4nxsPc2kL8KZbMOyHm0TTs39v8xdRhVG5bp6wS&s=10'
kurumi = '/home/dante/demo_opencv/kurumi.jpg'

# Abre los enlaces y guarda sus metadatos
resp = urllib.request.urlopen(my_address)
resp_photo = urllib.request.urlopen(my_photo)

# Convierte los bytes descargados en un arreglo de números (0 a 255)
image_data = np.asarray(bytearray(resp.read()), dtype="uint8")
image_data_photo = np.asarray(bytearray(resp_photo.read()), dtype="uint8")

# Decodifica esos bytes en matrices de imagen para OpenCV
image = cv2.imdecode(image_data, cv2.IMREAD_UNCHANGED)    
image_photo = cv2.imdecode(image_data_photo, cv2.IMREAD_COLOR)  

# 4. Leer la imagen guardada en tu disco duro
image_kurumi = cv2.imread(kurumi)

print("--- Respuestas de internet ---")
print(resp)
print(resp_photo)

print("--- Datos crudos descargados (bytes) ---")
print(image_data)
print(image_data_photo)

print("--- Matrices de píxeles ---")
print(image)
print(image_photo)
print(image_kurumi)

print("--- Dimensiones: (alto, ancho, canales) ---")
print(image.shape)
print(image_photo.shape)
print(image_kurumi.shape)

# plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
# plt.imshow(cv2.cvtColor(image_photo, cv2.COLOR_BGR2RGB))
plt.imshow(cv2.cvtColor(image_kurumi, cv2.COLOR_BGR2RGB))

plt.axis('off')  
plt.show()       