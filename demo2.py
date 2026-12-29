import cv2
import numpy as np
import matplotlib.pyplot as plt
import urllib.request

my_address = 'https://cildata.crbs.ucsd.edu/media/images/13901/13901.tif'
kurumi = '/home/dante/demo_opencv/kurumi.jpg'

resp = urllib.request.urlopen(my_address)
image_data = np.asarray(bytearray(resp.read()), dtype="uint8")
image = cv2.imdecode(image_data, cv2.IMREAD_UNCHANGED)

image_kurumi = cv2.imread(kurumi)

print("--- Respuesta y bytes de la TIFF ---")
print(resp)
print(image_data)

print("--- Matriz y dimensiones de la TIFF ---")
print(image)
print(image.shape)

print("--- Matriz aleatoria (randint) ---")
print(np.random.randint(2, 6, (5, 5)))

print("--- Matriz aleatoria (poisson) ---")
print(np.random.poisson(lam=6, size=(6, 5)))

imagen_a_mostrar = image

if len(imagen_a_mostrar.shape) == 3:
    # Si tiene 3 canales (color), convertir de BGR a RGB
    image_rgb = cv2.cvtColor(imagen_a_mostrar, cv2.COLOR_BGR2RGB)
    plt.imshow(image_rgb)
else:
    # Si tiene 2 valores (escala de grises), mostrar directamente
    plt.imshow(imagen_a_mostrar)

# 8. Mostrar recorte y comparación de Kurumi en 3 columnas
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

recorte = image_kurumi[100:300, 400:600]
axes[0].imshow(cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB))

recorte[recorte > 0] = 0
axes[1].imshow(cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB))

axes[2].imshow(cv2.cvtColor(image_kurumi, cv2.COLOR_BGR2RGB))

plt.tight_layout()
plt.show()