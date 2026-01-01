import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
import zipfile
import glob

class ForestSegmenter:
    def __init__(self, input_shape=(256, 256, 3), num_classes=5):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.classes = {
            0: 'Background',
            1: 'Trees',
            2: 'Water',
            3: 'Roads',
            4: 'Buildings'
        }
        self.colors = {
            0: [0, 0, 0],      # Black - Background
            1: [34, 139, 34],  # Forest Green - Trees
            2: [65, 105, 225], # Blue - Water
            3: [128, 128, 128],# Gray - Roads
            4: [139, 69, 19]   # Brown - Buildings
        }
        self.model = self.build_unet()
    
    def build_unet(self):
        """Build a U-Net model for semantic segmentation"""
        inputs = tf.keras.Input(shape=self.input_shape)
        
        # Downsample
        c1 = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
        c1 = layers.Conv2D(64, 3, activation='relu', padding='same')(c1)
        p1 = layers.MaxPooling2D((2, 2))(c1)
        
        c2 = layers.Conv2D(128, 3, activation='relu', padding='same')(p1)
        c2 = layers.Conv2D(128, 3, activation='relu', padding='same')(c2)
        p2 = layers.MaxPooling2D((2, 2))(c2)
        
        # Bottleneck
        c3 = layers.Conv2D(256, 3, activation='relu', padding='same')(p2)
        c3 = layers.Conv2D(256, 3, activation='relu', padding='same')(c3)
        
        # Upsample
        u4 = layers.UpSampling2D((2, 2))(c3)
        u4 = layers.concatenate([u4, c2])
        c4 = layers.Conv2D(128, 3, activation='relu', padding='same')(u4)
        c4 = layers.Conv2D(128, 3, activation='relu', padding='same')(c4)
        
        u5 = layers.UpSampling2D((2, 2))(c4)
        u5 = layers.concatenate([u5, c1])
        c5 = layers.Conv2D(64, 3, activation='relu', padding='same')(u5)
        c5 = layers.Conv2D(64, 3, activation='relu', padding='same')(c5)
        
        outputs = layers.Conv2D(self.num_classes, 1, activation='softmax')(c5)
        
        return models.Model(inputs=inputs, outputs=outputs)
    
    def load_and_preprocess_data(self, data_dir):
        """Load and preprocess the dataset"""
        images = []
        masks = []
        
        # Assuming the dataset has 'images' and 'masks' subdirectories
        image_files = sorted(glob.glob(os.path.join(data_dir, 'images', '*.png')))
        mask_files = sorted(glob.glob(os.path.join(data_dir, 'masks', '*.png')))
        
        for img_path, mask_path in zip(image_files, mask_files):
            # Load and resize image
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.input_shape[1], self.input_shape[0]))
            
            # Load and process mask
            mask = cv2.imread(mask_path, 0)  # Read as grayscale
            mask = cv2.resize(mask, (self.input_shape[1], self.input_shape[0]))
            
            # Convert mask to one-hot encoding
            mask_one_hot = tf.keras.utils.to_categorical(mask, self.num_classes)
            
            images.append(img)
            masks.append(mask_one_hot)
        
        return np.array(images) / 255.0, np.array(masks)
    
    def train(self, x_train, y_train, x_val, y_val, epochs=20, batch_size=8):
        """Train the model"""
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                'forest_segmentation.h5',
                save_best_only=True,
                monitor='val_accuracy'
            ),
            tf.keras.callbacks.EarlyStopping(
                patience=5,
                restore_best_weights=True
            )
        ]
        
        history = self.model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks
        )
        
        return history
    
    def predict(self, image):
        """Make prediction on a single image"""
        # Preprocess
        if isinstance(image, str):
            img = cv2.imread(image)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = np.array(image)
        
        original_size = img.shape[:2]
        img = cv2.resize(img, (self.input_shape[1], self.input_shape[0]))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)
        
        # Predict
        pred = self.model.predict(img)[0]
        pred = np.argmax(pred, axis=-1)
        
        # Create colored mask
        colored_mask = np.zeros((*pred.shape, 3), dtype=np.uint8)
        for class_id, color in self.colors.items():
            colored_mask[pred == class_id] = color
        
        return cv2.resize(colored_mask, (original_size[1], original_size[0]))

def main():
    st.title("🌲 Forest Cover Segmentation")
    
    # Initialize segmenter
    if 'segmenter' not in st.session_state:
        st.session_state.segmenter = ForestSegmenter()
    
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "Train", "Segment"])
    
    if page == "Home":
        st.markdown("""
        ## Forest Cover Segmentation System
        
        This system segments different types of land cover in forest areas:
        - 🌳 Trees
        - 🌊 Water bodies
        - 🛣️ Roads
        - 🏠 Buildings
        - ⬛ Background
        
        ### How to use:
        1. **Train**: Train the model on your dataset
        2. **Segment**: Upload an image to get segmentation results
        """)
        
    elif page == "Train":
        st.header("Train the Model")
        
        st.markdown("### Step 1: Prepare Dataset")
        st.info("""
        Please ensure your dataset is organized as:
        ```
        your_dataset/
        ├── images/
        │   ├── 1.png
        │   └── ...
        └── masks/
            ├── 1.png
            └── ...
        ```
        Where masks should be grayscale images with pixel values:
        - 0: Background
        - 1: Trees
        - 2: Water
        - 3: Roads
        - 4: Buildings
        """)
        
        data_dir = st.text_input("Path to dataset directory", "data/forest")
        
        if st.button("Start Training"):
            if os.path.exists(data_dir):
                with st.spinner("Loading and preprocessing data..."):
                    try:
                        # Load and split data
                        x, y = st.session_state.segmenter.load_and_preprocess_data(data_dir)
                        split = int(0.8 * len(x))
                        x_train, x_val = x[:split], x[split:]
                        y_train, y_val = y[:split], y[split:]
                        
                        st.success(f"Loaded {len(x)} images")
                        
                        # Train model
                        with st.spinner("Training model (this may take a while)..."):
                            history = st.session_state.segmenter.train(
                                x_train, y_train, x_val, y_val, epochs=10, batch_size=4
                            )
                        
                        # Plot training history
                        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                        ax1.plot(history.history['accuracy'], label='Training Accuracy')
                        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
                        ax1.set_title('Model Accuracy')
                        ax1.legend()
                        
                        ax2.plot(history.history['loss'], label='Training Loss')
                        ax2.plot(history.history['val_loss'], label='Validation Loss')
                        ax2.set_title('Model Loss')
                        ax2.legend()
                        
                        st.pyplot(fig)
                        st.success("Training completed!")
                        
                    except Exception as e:
                        st.error(f"Error during training: {str(e)}")
            else:
                st.error("Dataset directory not found!")
    
    elif page == "Segment":
        st.header("Segment Forest Image")
        
        st.markdown("### Upload a forest image")
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            # Display original image
            image = Image.open(uploaded_file)
            st.image(image, caption='Original Image', use_column_width=True)
            
            if st.button("Segment Image"):
                with st.spinner("Segmenting..."):
                    try:
                        # Make prediction
                        mask = st.session_state.segmenter.predict(image)
                        
                        # Display results
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.image(image, caption='Original', use_column_width=True)
                        
                        with col2:
                            st.image(mask, caption='Segmentation Mask', use_column_width=True)
                        
                        # Add legend
                        st.markdown("### Legend")
                        cols = st.columns(len(st.session_state.segmenter.classes))
                        for i, (class_id, class_name) in enumerate(st.session_state.segmenter.classes.items()):
                            color = st.session_state.segmenter.colors[class_id]
                            with cols[i]:
                                st.markdown(
                                    f"<div style='background-color:rgb({color[0]},{color[1]},{color[2]}); "
                                    f"padding:10px; text-align:center; color:white; border-radius:5px;'>{class_name}</div>",
                                    unsafe_allow_html=True
                                )
                        
                    except Exception as e:
                        st.error(f"Error during segmentation: {str(e)}")
                        st.warning("Please make sure you have trained the model first.")

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('data/forest/images', exist_ok=True)
    os.makedirs('data/forest/masks', exist_ok=True)
    
    main()
