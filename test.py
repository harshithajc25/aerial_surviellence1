from ultralytics import YOLO

# Load your trained model
model = YOLO("C:/Users/harsh/OneDrive/Documents/miniproject/runs/detect/train4/weights/best.pt")

# Run detection on a single test image
results = model.predict(
    source= "C:/Users/harsh/OneDrive/Documents/miniproject/boat/images/boat1.png"

,  # change this image name
    show=True,   # shows the image with detections
    save=True    # saves result to 'runs/detect/predict' folder
)

print("✅ Detection complete! Check 'runs/detect/predict' for saved results.")
