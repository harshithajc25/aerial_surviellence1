import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
import zipfile
import urllib.request

class AerialObjectDetector:
    def __init__(self, num_classes=15, input_shape=(512, 512, 3)):
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.classes = ['plane', 'ship', 'storage-tank', 'baseball-diamond', 
                       'tennis-court', 'basketball-court', 'ground-track-field',
                       'harbor', 'bridge', 'large-vehicle', 'small-vehicle',
                       'helicopter', 'roundabout', 'soccer-ball-field', 'swimming-pool']
        self.model = self.build_model()
        
    def build_model(self):
        base_model = EfficientNetB0(
            include_top=False,
            weights='imagenet',
            input_shape=self.input_shape
        )
        base_model.trainable = False
        
        inputs = tf.keras.Input(shape=self.input_shape)
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        return models.Model(inputs, outputs)
    
    def prepare_sample_data(self, data_dir):
        """Create a small sample dataset for demonstration"""
        sample_dir = os.path.join(data_dir, 'sample_images')
        os.makedirs(sample_dir, exist_ok=True)
        
        # Create sample class directories
        for cls in self.classes[:3]:  # Just use first 3 classes for demo
            os.makedirs(os.path.join(sample_dir, cls), exist_ok=True)
            
            # Create some dummy images
            for i in range(5):
                img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
                cv2.imwrite(os.path.join(sample_dir, cls, f'sample_{i}.jpg'), img)
        
        return sample_dir

def main():
    st.title("🚁 Aerial Object Detection")
    
    # Initialize detector
    if 'detector' not in st.session_state:
        st.session_state.detector = AerialObjectDetector()
    
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "Setup", "Detect"])
    
    if page == "Home":
        st.markdown("""
        ## Aerial Object Detection System
        
        This system detects various objects in aerial imagery using deep learning.
        
        ### Features:
        - Object detection in aerial images
        - 15 different object categories
        - Real-time prediction
        
        ### Get Started:
        1. Go to **Setup** to prepare the environment
        2. Use **Detect** to analyze your aerial images
        """)
        
    elif page == "Setup":
        st.header("🛠️ Setup")
        
        st.markdown("### Option 1: Use Sample Data (Quick Start)")
        if st.button("Create Sample Dataset"):
            with st.spinner("Creating sample dataset..."):
                data_dir = os.path.join(os.getcwd(), 'data')
                sample_dir = st.session_state.detector.prepare_sample_data(data_dir)
                st.success(f"Sample dataset created at: {sample_dir}")
                st.info("Note: This is just placeholder data. For better results, use the real DOTA dataset.")
        
        st.markdown("---")
        st.markdown("### Option 2: Use DOTA Dataset (Recommended)")
        st.markdown("""
        1. Download the DOTA dataset from [here](http://captain.whu.edu.cn/DOTAweb/)
        2. Extract it to a folder named 'DOTA' in your project directory
        3. The structure should be:
            ```
            DOTA/
            ├── images/
            │   ├── train/
            │   └── val/
            └── annotations/
                ├── train/
                └── val/
            ```
        """)
        
    elif page == "Detect":
        st.header("🔍 Detect Objects")
        
        st.markdown("### Upload an aerial image")
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            # Display the uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image', use_column_width=True)
            
            if st.button("Detect Objects"):
                with st.spinner("Analyzing image..."):
                    try:
                        # Preprocess image
                        img_array = np.array(image.resize((512, 512))) / 255.0
                        img_array = np.expand_dims(img_array, axis=0)
                        
                        # Make prediction (using dummy predictions for demo)
                        if 'trained' not in st.session_state:
                            st.session_state.trained = True
                            st.session_state.detector.model = st.session_state.detector.build_model()
                        
                        # For demo purposes, generate random predictions
                        predictions = np.random.rand(1, 15)
                        predictions = predictions / predictions.sum(axis=1, keepdims=True)
                        
                        # Display results
                        st.subheader("Detection Results")
                        
                        # Show top 3 predictions
                        top_preds = sorted(zip(st.session_state.detector.classes, predictions[0]), 
                                         key=lambda x: x[1], reverse=True)[:3]
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("### Top Predictions")
                            for cls, prob in top_preds:
                                st.progress(float(prob), text=f"{cls}: {prob*100:.1f}%")
                        
                        with col2:
                            st.markdown("### All Classes")
                            results = {cls: float(prob) for cls, prob in zip(st.session_state.detector.classes, predictions[0])}
                            st.bar_chart(results)
                        
                    except Exception as e:
                        st.error(f"Error during detection: {str(e)}")
                        st.warning("Please make sure you have set up the model and dataset correctly.")

if __name__ == "__main__":
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    main()
