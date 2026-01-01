import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import cv2
import time

# Configuration
IMG_HEIGHT = 224  # Slightly smaller for CPU
IMG_WIDTH = 224   # Slightly smaller for CPU
IMG_CHANNELS = 3
BATCH_SIZE = 4    # Reduced for CPU
EPOCHS = 10       # Reduced for initial training
LEARNING_RATE = 1e-4
MODEL_PATH = 'forest_segmentation_model.weights.h5'  # Updated to .weights.h5 extension

# Data directories
DATA_DIR = 'data/boat'
IMAGE_DIR = os.path.join(DATA_DIR, 'images')
MASK_DIR = os.path.join(DATA_DIR, 'masks')

class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, image_filenames, mask_filenames, batch_size, img_size, augment=True):
        self.image_filenames = image_filenames
        self.mask_filenames = mask_filenames
        self.batch_size = batch_size
        self.img_size = img_size
        self.augment = augment
        
    def __len__(self):
        return int(np.ceil(len(self.image_filenames) / self.batch_size))
    
    def __getitem__(self, idx):
        batch_x = self.image_filenames[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_y = self.mask_filenames[idx * self.batch_size:(idx + 1) * self.batch_size]
        
        images = []
        masks = []
        
        for img_path, mask_path in zip(batch_x, batch_y):
            # Load image
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.img_size[1], self.img_size[0]))
            
            # Load mask
            mask = cv2.imread(mask_path, 0)  # Read as grayscale
            mask = cv2.resize(mask, (self.img_size[1], self.img_size[0]), 
                            interpolation=cv2.INTER_NEAREST)
            
            # Data augmentation
            if self.augment:
                img, mask = self.augment_data(img, mask)
            
            # Normalize
            img = img / 255.0
            mask = mask / 255.0
            mask = np.expand_dims(mask, axis=-1)
            
            images.append(img)
            masks.append(mask)
        
        return np.array(images), np.array(masks)
    
    def augment_data(self, img, mask):
        # Random horizontal flip
        if np.random.random() > 0.5:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)
            
        # Random rotation
        if np.random.random() > 0.5:
            angle = np.random.uniform(-10, 10)
            h, w = img.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)
            mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
            
        return img, mask

def build_unet(input_shape):
    inputs = tf.keras.Input(shape=input_shape)
    
    # Downsample
    # Block 1
    conv1 = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv1)
    conv1 = layers.BatchNormalization()(conv1)
    pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)
    
    # Block 2
    conv2 = layers.Conv2D(128, 3, activation='relu', padding='same')(pool1)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv2)
    conv2 = layers.BatchNormalization()(conv2)
    pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)
    
    # Bottleneck
    conv3 = layers.Conv2D(256, 3, activation='relu', padding='same')(pool2)
    conv3 = layers.BatchNormalization()(conv3)
    conv3 = layers.Conv2D(256, 3, activation='relu', padding='same')(conv3)
    conv3 = layers.BatchNormalization()(conv3)
    
    # Upsample
    # Block 4
    up4 = layers.UpSampling2D(size=(2, 2))(conv3)
    up4 = layers.Conv2D(128, 2, activation='relu', padding='same')(up4)
    merge4 = layers.concatenate([conv2, up4], axis=3)
    conv4 = layers.Conv2D(128, 3, activation='relu', padding='same')(merge4)
    conv4 = layers.BatchNormalization()(conv4)
    conv4 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv4)
    conv4 = layers.BatchNormalization()(conv4)
    
    # Block 5
    up5 = layers.UpSampling2D(size=(2, 2))(conv4)
    up5 = layers.Conv2D(64, 2, activation='relu', padding='same')(up5)
    merge5 = layers.concatenate([conv1, up5], axis=3)
    conv5 = layers.Conv2D(64, 3, activation='relu', padding='same')(merge5)
    conv5 = layers.BatchNormalization()(conv5)
    conv5 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv5)
    conv5 = layers.BatchNormalization()(conv5)
    
    # Output
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(conv5)
    
    return models.Model(inputs=inputs, outputs=outputs)

def load_and_prepare_data():
    print("Loading dataset...")
    
    # Get all image and mask filenames
    image_files = sorted([os.path.join(IMAGE_DIR, f) for f in os.listdir(IMAGE_DIR) 
                         if f.endswith(('.png', '.jpg', '.jpeg'))])
    mask_files = sorted([os.path.join(MASK_DIR, f) for f in os.listdir(MASK_DIR) 
                        if f.endswith(('.png', '.jpg', '.jpeg'))])
    
    # Split into train and validation sets
    train_x, val_x, train_y, val_y = train_test_split(
        image_files, mask_files, test_size=0.2, random_state=42
    )
    
    print(f"Training samples: {len(train_x)}")
    print(f"Validation samples: {len(val_x)}")
    
    return (train_x, train_y), (val_x, val_y)

def train():
    # Load data
    (train_x, train_y), (val_x, val_y) = load_and_prepare_data()
    
    # Create data generators
    train_generator = DataGenerator(
        train_x, train_y, BATCH_SIZE, (IMG_HEIGHT, IMG_WIDTH), augment=True
    )
    val_generator = DataGenerator(
        val_x, val_y, BATCH_SIZE, (IMG_HEIGHT, IMG_WIDTH), augment=False
    )
    
    # Build model
    model = build_unet((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    
    # Compile model
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.MeanIoU(num_classes=2)]
    )
    
    # Initialize callbacks list
    from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
    
    callbacks = [
        ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    print("✓ Callbacks initialized")
    
    # Train model
    print("Starting training...")
    start_time = time.time()
    
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    training_time = (time.time() - start_time) / 60
    print(f"\nTraining completed in {training_time:.2f} minutes")
    
    # Save the final model
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    
    # Plot training history
    plot_training_history(history)

def plot_training_history(history):
    # Plot training & validation accuracy values
    plt.figure(figsize=(12, 4))
    
    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='lower right')
    
    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

if __name__ == "__main__":
    # Check for GPU
    print("GPU Available:", tf.config.list_physical_devices('GPU'))
    
    # Start training
    train()
