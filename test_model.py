import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from train_segmentation import build_unet, IMG_HEIGHT, IMG_WIDTH, MODEL_PATH

def load_and_prepare_image(image_path):
    """Load and preprocess a single image for prediction"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    original_size = img.shape[:2]  # Store original size
    
    # Resize for the model
    img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img_normalized = img_resized / 255.0
    img_input = np.expand_dims(img_normalized, axis=0)
    
    return img, img_input, original_size

def load_model():
    """Load the trained model"""
    model = build_unet((IMG_HEIGHT, IMG_WIDTH, 3))
    model.load_weights(MODEL_PATH)
    return model

def predict_mask(model, img_input):
    """Generate a mask prediction"""
    prediction = model.predict(img_input)[0]
    # Convert to binary mask (assuming binary segmentation)
    mask = (prediction > 0.5).astype(np.uint8) * 255
    return mask

def display_results(original_img, true_mask, predicted_mask, original_size):
    """Display original image, true mask, and predicted mask"""
    # Resize predictions back to original size
    predicted_mask = cv2.resize(predicted_mask, (original_size[1], original_size[0]))
    
    plt.figure(figsize=(15, 5))
    
    # Original Image
    plt.subplot(1, 3, 1)
    plt.imshow(original_img)
    plt.title('Original Image')
    plt.axis('off')
    
    # True Mask (if available)
    if true_mask is not None:
        plt.subplot(1, 3, 2)
        plt.imshow(true_mask, cmap='gray')
        plt.title('True Mask')
        plt.axis('off')
    
    # Predicted Mask
    plt.subplot(1, 3, 3 if true_mask is None else 3)
    plt.imshow(predicted_mask, cmap='gray')
    plt.title('Predicted Mask')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('prediction_result.png')
    plt.show()

def test_model():
    # Load the model
    print("Loading model...")
    model = load_model()
    
    # Use the specified test image
    test_image_path = r"C:\Users\harsh\Downloads\boat_dataset\Forest Segmented\Forest Segmented\images\96870_sat_84.jpg"
    
    if not os.path.exists(test_image_path):
        print(f"Error: Image not found at {test_image_path}")
        return
        
    print(f"Testing on image: {test_image_path}")
    
    # Try to find corresponding mask
    mask_path = None
    base_name = os.path.splitext(test_image_path)[0]
    if '_sat_' in base_name:
        mask_name = base_name.replace('_sat_', '_mask_') + os.path.splitext(test_image_path)[1]
        mask_path = mask_name
    
    # Load and preprocess the image
    original_img, img_input, original_size = load_and_prepare_image(test_image_path)
    
    # Get prediction
    print("Generating prediction...")
    predicted_mask = predict_mask(model, img_input)
    
    # Load true mask if available
    true_mask = None
    if mask_path and os.path.exists(mask_path):
        true_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    # Display results
    print("Displaying results...")
    display_results(original_img, true_mask, predicted_mask, original_size)
    print("Results saved as 'prediction_result.png'")

if __name__ == "__main__":
    test_model()
