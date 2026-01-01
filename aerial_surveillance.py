import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import streamlit as st

class AerialSurveillanceModel:
    def __init__(self, input_shape=(512, 512, 3), num_classes=4):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = self.build_model()
        
    def build_model(self):
        # Use EfficientNetB4 as base model
        base_model = EfficientNetB4(
            include_top=False,
            weights='imagenet',
            input_shape=self.input_shape
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Create new model on top
        inputs = tf.keras.Input(shape=self.input_shape)
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        return models.Model(inputs, outputs)
    
    def prepare_data(self, data_dir, batch_size=16):
        # Data augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            validation_split=0.2
        )
        
        # Load and augment training data
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode='categorical',
            subset='training'
        )
        
        # Load validation data
        val_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation'
        )
        
        return train_generator, val_generator
    
    def train(self, train_generator, val_generator, epochs=20):
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Add callbacks
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                'aerial_model_best.h5',
                save_best_only=True,
                monitor='val_accuracy',
                mode='max'
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True
            )
        ]
        
        # Train the model
        history = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs,
            callbacks=callbacks
        )
        
        return history
    
    def predict(self, image_path):
        # Preprocess the image
        img = tf.keras.preprocessing.image.load_img(
            image_path, 
            target_size=self.input_shape[:2]
        )
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        # Make prediction
        predictions = self.model.predict(img_array)
        return predictions[0]

def download_and_prepare_dataset():
    """
    Placeholder function for dataset download and preparation
    In a real scenario, this would download and extract the xView2 dataset
    """
    st.warning("Please download and prepare the xView2 dataset manually.")
    st.info("Dataset can be downloaded from: https://xview2.org/")
    
    # Create sample directory structure if it doesn't exist
    sample_dir = os.path.join("data", "aerial_data")
    os.makedirs(sample_dir, exist_ok=True)
    
    return sample_dir

def main():
    st.title("Aerial Surveillance for Disaster Response")
    
    # Initialize session state
    if 'model' not in st.session_state:
        st.session_state.model = AerialSurveillanceModel()
    
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "Train Model", "Make Predictions"])
    
    if page == "Home":
        st.header("Welcome to Aerial Surveillance System")
        st.write("""
        This system helps in analyzing aerial imagery for disaster response.
        
        Features:
        - Train a model on aerial imagery data
        - Classify damage in post-disaster images
        - Detect critical areas needing attention
        
        Get started by selecting an option from the sidebar.
        """)
        
    elif page == "Train Model":
        st.header("Train Aerial Surveillance Model")
        
        st.write("1. Prepare Dataset")
        if st.button("Download and Prepare Dataset"):
            data_dir = download_and_prepare_dataset()
            st.success(f"Dataset prepared at: {data_dir}")
        
        st.write("2. Train Model")
        if st.button("Start Training"):
            with st.spinner("Training in progress..."):
                # This is a placeholder - in a real scenario, you would use the actual data
                st.warning("Please prepare the dataset first.")
                # train_generator, val_generator = st.session_state.model.prepare_data(data_dir)
                # history = st.session_state.model.train(train_generator, val_generator)
                # st.line_chart(history.history['accuracy'])
                # st.success("Model training completed!")
    
    elif page == "Make Predictions":
        st.header("Make Predictions")
        
        uploaded_file = st.file_uploader("Upload an aerial image", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            # Display the uploaded image
            image = tf.keras.preprocessing.image.load_img(uploaded_file)
            st.image(image, caption='Uploaded Image', use_column_width=True)
            
            if st.button("Analyze"):
                with st.spinner("Analyzing image..."):
                    # Save the uploaded file temporarily
                    temp_file = "temp_upload.jpg"
                    with open(temp_file, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Make prediction
                    try:
                        # Load model if not already loaded
                        if 'trained_model' not in st.session_state:
                            st.session_state.model.model.load_weights('aerial_model_best.h5')
                            st.session_state.trained_model = True
                        
                        prediction = st.session_state.model.predict(temp_file)
                        
                        # Display results
                        classes = ['No Damage', 'Minor Damage', 'Major Damage', 'Destroyed']
                        st.subheader("Damage Assessment")
                        for i, prob in enumerate(prediction):
                            st.write(f"{classes[i]}: {prob*100:.2f}%")
                        
                        # Clean up
                        os.remove(temp_file)
                        
                    except Exception as e:
                        st.error(f"Error during prediction: {str(e)}")
                        st.warning("Please train the model first or check if the model file exists.")

if __name__ == "__main__":
    main()
