import os
import cv2
import pandas as pd
from datetime import datetime
import torch
from ultralytics import YOLO
import numpy as np

MODEL_PATH = "runs/detect/train_fixed/weights/best.pt"
DEVICE = 0 if torch.cuda.is_available() else "cpu"
IMGSZ = int(os.getenv("IMGSZ", "512"))
CONF = float(os.getenv("CONF", "0.3"))
FRAME_SKIP_DEFAULT = int(os.getenv("FRAME_SKIP", "2"))
OPENCV_THREADS = int(os.getenv("OPENCV_THREADS", "0"))

# OpenCV optimizations
cv2.setUseOptimized(True)
if OPENCV_THREADS > 0:
    try:
        cv2.setNumThreads(OPENCV_THREADS)
    except Exception:
        pass

model = YOLO(MODEL_PATH)
# Move model to GPU and use half precision if available for faster inference
if DEVICE != "cpu":
    try:
        model.to("cuda")
        if hasattr(model, "model") and hasattr(model.model, "half"):
            model.model.half()
    except Exception:
        pass

# Warm-up to reduce first-frame latency
try:
    dummy = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
    _ = model.predict(source=dummy, conf=CONF, imgsz=IMGSZ, verbose=False, device=DEVICE)
except Exception:
    pass

def run_detection(source, show_video=True):
    # Use DirectShow for webcam on Windows to reduce latency
    if source == 0:
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)
    log = []

    if not cap.isOpened():
        print(f"❌ Không thể mở video: {source}")
        return

    # Tùy chọn: bỏ qua khung hình để tăng tốc (1 = không bỏ qua)
    frame_skip = FRAME_SKIP_DEFAULT
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Bỏ qua một số khung hình để giảm tải xử lý
        frame_idx += 1
        if frame_skip > 1 and (frame_idx % frame_skip != 0):
            continue

        results = model.predict(source=frame, conf=CONF, imgsz=IMGSZ, verbose=False, device=DEVICE)
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                conf = float(box.conf[0])

                if "Off" in label:
                    log.append({
                        "Thời gian": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Vi phạm": label,
                        "Độ tin cậy": round(conf, 2),
                        "Vị trí": box.xyxy[0].tolist()
                    })

        if show_video:
            annotated = results[0].plot()
            cv2.imshow("Giám sát", annotated)
            if cv2.waitKey(1) == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

    os.makedirs("logs", exist_ok=True)
    df = pd.DataFrame(log)
    df.to_csv("logs/vi_pham.csv", index=False, encoding="utf-8")
    print(f"✅ Đã ghi {len(log)} vi phạm vào logs/vi_pham.csv")