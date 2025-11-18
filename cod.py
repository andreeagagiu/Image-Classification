import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.ndimage as sc
from sklearn.cluster import KMeans


def rgb2gri(img_in, format):
    img_in = img_in.astype('float')
    s = img_in.shape
    if len(s) == 3 and s[2] == 3:
        if format == 'png':
            img_out = (0.299 * img_in[:, :, 0] + 0.587 * img_in[:, :, 1] + 0.114 * img_in[:, :, 2]) * 255
        elif format == 'jpg':
            img_out = 0.299 * img_in[:, :, 0] + 0.587 * img_in[:, :, 1] + 0.114 * img_in[:, :, 2]
        img_out = np.clip(img_out, 0, 255)
        img_out = img_out.astype('uint8')
        return img_out
    else:
        print('Conversia nu a putut fi realizata deoarece imaginea de intrare nu este color!')
        return img_in


# Metoda 1 pentru modificarea contrastului
def contrast_liniar_portiuni(img_in, L, a, b, Ta, Tb):
    s = img_in.shape
    img_out = np.empty_like(img_in)
    img_in = img_in.astype(float)
    for i in range(0, s[0]):
        for j in range(0, s[1]):
            if (img_in[i, j] < a):
                img_out[i, j] = (Ta / a) * img_in[i, j]
            if (img_in[i, j] >= a and img_in[i, j] <= b):
                img_out[i, j] = Ta + ((Tb - Ta) / (b - a)) * (img_in[i, j] - a)
            if (img_in[i, j] > b):
                img_out[i, j] = Tb + ((L - 1 - Tb) / (L - 1 - b)) * (img_in[i, j] - b)

    img_out = np.clip(img_out, 0, 255)
    img_out = img_out.astype('uint8')
    return img_out


# Metoda 2 pentru modificarea contrastului
def clipping(img_in, L, a, b, Ta, Tb):
    s = img_in.shape
    img_out = np.empty_like(img_in)
    img_in = img_in.astype(float)
    for i in range(0, s[0]):
        for j in range(0, s[1]):
            if (img_in[i, j] < a):
                img_out[i, j] = 0
            if (img_in[i, j] >= a and img_in[i, j] <= b):
                img_out[i, j] = Ta + ((Tb - Ta) / (b - a)) * (img_in[i, j] - a)
            if (img_in[i, j] > b):
                img_out[i, j] = 0

    img_out = np.clip(img_out, 0, 255)
    img_out = img_out.astype('uint8')
    return img_out


# Metoda 3 pentru modificarea contrastului
def putere(img_in, L, r):
    s = img_in.shape
    img_out = np.empty_like(img_in)
    img_in = img_in.astype(float)
    for i in range(0, s[0]):
        for j in range(0, s[1]):
            img_out[i, j] = (L - 1)(img_in[i, j] / (L - 1)) * r
    img_out = np.clip(img_out, 0, 255)
    img_out = img_out.astype('uint8')
    return img_out


# Segmentare
def binarizare(img_in, L, a, b, Ta, Tb):
    s = img_in.shape
    img_out = img_in
    img_out = img_out.astype(float)
    for i in range(0, s[0]):
        for j in range(s[1]):
            if (img_in[i, j] < a):
                img_out[i, j] = 0
            if (img_in[i, j] >= b):
                img_out[i, j] = 255
    img_out = np.clip(img_out, 0, 255)
    img_out = img_out.astype('uint8')
    return img_out

def deschidere_bn(image):
    element = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    image_modified = contrast_liniar_portiuni(image, 256, 100, 210, 10, 50)
    image_modif = binarizare(image_modified, 256, 100, 100, 0, 255)
    deschidere_clasic = sc.binary_opening(image_modif, structure = element)
    return deschidere_clasic

#contributie personala
def deschidere_cl(image):
    element = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    image_modified = contrast_liniar_portiuni(image, 256, 100, 210, 10, 50)
    pixels = image_modified.reshape(-1,1)
    kmeans = KMeans(n_clusters=2, n_init=10)
    kmeans.fit(pixels)
    image_seg = kmeans.cluster_centers_[kmeans.labels_]
    image_seg = image_seg.reshape(image_modified.shape)
    image_seg_binarizata = binarizare(image_seg, 256, 100, 100, 0, 255)
    deschidere_clustering = sc.binary_opening(image_seg_binarizata, structure = element)
    return deschidere_clustering

cale = r'C:\poze_im\poze_im'
images = os.listdir(cale)
number_of_image = 0

plt.figure(figsize=(10,5))
for img in images:
    number_of_image+=1
    cale_image = os.path.join(cale, img)
    image = plt.imread(cale_image)
    plt.subplot(2,5,number_of_image), plt.imshow(image, cmap='gray'), plt.title(f'Img.{number_of_image}')
plt.subplots_adjust(wspace=0.7)
plt.show()

number_of_image = 0

plt.figure(figsize=(10,5))
for img in images:
    number_of_image+=1
    cale_image = os.path.join(cale, img)
    image = plt.imread(cale_image)
    image_gri = rgb2gri(image, 'jpg')
    plt.subplot(2,5,number_of_image), plt.imshow(deschidere_bn(image_gri), cmap='gray'), plt.title(f'Img.{number_of_image}')
plt.subplots_adjust(wspace=0.7)
plt.show()    

number_of_image = 0

plt.figure(figsize=(10,5))
for img in images:
    number_of_image+=1
    cale_image = os.path.join(cale, img)
    image = plt.imread(cale_image)
    image_gri = rgb2gri(image, 'jpg')
    plt.subplot(2,5,number_of_image), plt.imshow(deschidere_cl(image_gri), cmap='gray'), plt.title(f'Img.{number_of_image}')
plt.subplots_adjust(wspace=0.7)
plt.show()    

number_of_image = 0

for img in images:
    number_of_image += 1
    cale_image = os.path.join(cale, img)
    image = plt.imread(cale_image)
    image_gri = rgb2gri(image, 'jpg')
    #image_modified = contrast_liniar_portiuni(image_gri, 256, 100, 210, 10, 50)
    #image_modified=clipping(image_gri,256,210,256,10,50)
    #image_modified=putere(image_gri,256,8)
    deschidere_clasic = deschidere_bn(image_gri)
    deschidere_clustering = deschidere_cl(image_gri)
    plt.figure('Deschidere cu binarizare clasica')
    plt.subplot(1, 2, 1), plt.imshow(image_gri, cmap='gray'), plt.title(f'Imaginea originală nr.{number_of_image}')
    plt.subplot(1, 2, 2), plt.imshow(deschidere_clasic, cmap='gray'), plt.title(f'Imaginea prelucrată nr.{number_of_image}')
    #plt.subplot(1, 2, 2), plt.imshow(deschidere_clustering, cmap='gray'), plt.title(f'Imaginea prelucrată nr.{number_of_image}')
    plt.show()

