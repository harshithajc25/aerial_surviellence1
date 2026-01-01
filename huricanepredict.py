import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# ------------------------------
# LOAD MODEL
# ------------------------------
model = tf.keras.models.load_model("hurricane_damage_classifier.h5", compile=False)


# ------------------------------
# IMAGE PATH (Change this)
# ------------------------------
img_path = r"C:\Users\harsh\Downloads\hurricane\train\damage\-96.9835_28.523515000000003.jpeg"  # <-- change this

# ------------------------------
# PREPROCESS IMAGE
# ------------------------------
IMG_SIZE = (224,224)
img = image.load_img(img_path, target_size=IMG_SIZE)
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array /= 255.0

# ------------------------------
# PREDICT
# ------------------------------
prediction = model.predict(img_array)[0][0]

# ------------------------------
# OUTPUT RESULT
# ------------------------------
if prediction > 0.5:
    print(f"✅ Predicted: HURRICANE DAMAGE ({prediction:.2f})")
else:
    print(f"🌤️ Predicted: NO DAMAGE ({1 - prediction:.2f})")
