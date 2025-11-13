from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    name="train_fixed",          
    save_dir="runs/detect/train_fixed",
    exist_ok=True                
)
