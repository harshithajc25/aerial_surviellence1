import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# ------------------------------
# PATHS
# ------------------------------
base_dir = r"C:\Users\harsh\Downloads\hurricane"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")

# ------------------------------
# DATA PREPROCESSING
# ------------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# ------------------------------
# MODEL (Transfer Learning)
# ------------------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Freeze pretrained layers

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# ------------------------------
# TRAINING
# ------------------------------
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)

# ------------------------------
# SAVE MODEL
# ------------------------------
model.save("hurricane_damage_classifier.h5")
print("✅ Model saved as hurricane_damage_classifier.h5")
