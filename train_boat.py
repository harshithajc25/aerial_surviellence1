from ultralytics import YOLO

def main():
    # Load model
    model = YOLO("yolov8n.pt")  # you can also use yolov8s.pt, yolov8m.pt, etc.

    # Train model
    model.train(
        data="C:\\Users\\harsh\\OneDrive\\Documents\\miniproject\\boat\\data.yaml",  # your dataset yaml path
        epochs=50,
        imgsz=640,
        batch=8,
        device=0  # GPU 0
    )

if __name__ == "__main__":
    main()
