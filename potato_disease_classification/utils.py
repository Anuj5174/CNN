import numpy as np
import cv2

IMG_SIZE = 256

def preprocess_image(image):
    image = np.array(image)

    if image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image.astype("float32")   # NO normalization
    image = np.expand_dims(image, axis=0)

    return image
