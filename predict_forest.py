import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model

def load_and_prepare_image(image_path, target_size=(224, 224)):
    """Load and preprocess an image for prediction."""
    # Read and resize image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Store original dimensions for later resizing
    original_size = img.shape[:2]  # (height, width)
    
    # Resize and normalize
    img_resized = cv2.resize(img_rgb, target_size)
    img_normalized = img_resized / 255.0
    
    # Add batch dimension
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    return img_batch, img_rgb, original_size

def predict_mask(model, image_path, threshold=0.5):
    """Generate a segmentation mask for the input image."""
    # Preprocess the image
    img_batch, original_img, original_size = load_and_prepare_image(image_path)
    
    # Make prediction
    pred_mask = model.predict(img_batch, verbose=0)[0]
    
    # Apply threshold to get binary mask
    binary_mask = (pred_mask > threshold).astype(np.uint8) * 255
    
    # Resize mask to original image size
    resized_mask = cv2.resize(binary_mask, (original_size[1], original_size[0]), 
                             interpolation=cv2.INTER_NEAREST)
    
    return original_img, resized_mask, pred_mask[..., 0]

def visualize_prediction(original_img, ground_truth_mask, predicted_mask, pred_prob, save_path=None):
    """Visualize the original image, ground truth mask, and predicted mask."""
    plt.figure(figsize=(18, 6))
    
    # Plot original image
    plt.subplot(1, 4, 1)
    plt.imshow(original_img)
    plt.title('Original Image')
    plt.axis('off')
    
    # Plot ground truth mask if available
    if ground_truth_mask is not None:
        plt.subplot(1, 4, 2)
        plt.imshow(ground_truth_mask, cmap='gray')
        plt.title('Ground Truth Mask')
        plt.axis('off')
    
    # Plot predicted mask
    plt.subplot(1, 4, 3 if ground_truth_mask is None else 4)
    plt.imshow(predicted_mask, cmap='gray')
    plt.title('Predicted Mask')
    plt.axis('off')
    
    # Plot prediction probability (heatmap)
    plt.subplot(1, 4, 4 if ground_truth_mask is None else 3)
    plt.imshow(pred_prob, cmap='jet')
    plt.colorbar()
    plt.title('Prediction Probability')
    plt.axis('off')
    
    # Save the figure if path is provided
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    
    plt.tight_layout()
    plt.show()

def main():
    # Load the trained model
    model_path = 'forest_segmentation_model.h5'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
    
    print("Loading model...")
    model = load_model(model_path, compile=False)
    
    # Example usage
    test_image_dir = 'data/boat/images'  # Update this path
    output_dir = 'predictions'
    os.makedirs(output_dir, exist_ok=True)
    
    # Get a few test images
    test_images = [f for f in os.listdir(test_image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:5]
    
    for img_name in test_images:
        img_path = os.path.join(test_image_dir, img_name)
        print(f"\nProcessing: {img_name}")
        
        try:
            # Get corresponding mask path if it exists
            mask_path = os.path.join('data/boat/masks', img_name)
            ground_truth = cv2.imread(mask_path, 0) if os.path.exists(mask_path) else None
            
            # Generate prediction
            original_img, pred_mask, pred_prob = predict_mask(model, img_path)
            
            # Save the prediction
            output_path = os.path.join(output_dir, f'pred_{img_name}')
            
            # Visualize results
            visualize_prediction(
                original_img=original_img,
                ground_truth_mask=ground_truth,
                predicted_mask=pred_mask,
                pred_prob=pred_prob,
                save_path=output_path
            )
            
            print(f"Saved prediction to: {output_path}")
            
        except Exception as e:
            print(f"Error processing {img_name}: {str(e)}")
    
    print("\nPrediction complete!")

if __name__ == "__main__":
    main()
