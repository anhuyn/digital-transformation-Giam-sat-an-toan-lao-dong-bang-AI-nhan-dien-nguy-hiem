from datetime import datetime
from flask import Flask, render_template, request, redirect, send_file, Response
from threading import Thread
from collections import deque, Counter
from ultralytics import YOLO
import cv2
import os
import pandas as pd
import torch
import numpy as np
import time

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
LOG_FOLDER = 'logs'
MODEL_PATH = 'runs/detect/train_fixed/weights/best.pt'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else "cpu"
IMGSZ = int(os.getenv("IMGSZ", "320"))
CONF = float(os.getenv("CONF", "0.4"))
FRAME_SKIP_DEFAULT = int(os.getenv("FRAME_SKIP", "2"))
OPENCV_THREADS = int(os.getenv("OPENCV_THREADS", "8"))
WRITE_SKIP = int(os.getenv("WRITE_SKIP", "2"))  # chỉ ghi mỗi N khung để giảm IO
LOG_INTERVAL = float(os.getenv("LOG_INTERVAL", "0.5"))  # tối đa 1 log mỗi 0.5s
LOG_PER_BOX = os.getenv("LOG_PER_BOX", "0") == "1"  # nếu bật, ghi từng đối tượng (không chỉ 1/nhãn)

# OpenCV optimizations
cv2.setUseOptimized(True)
if OPENCV_THREADS > 0:
    try:
        cv2.setNumThreads(OPENCV_THREADS)
    except Exception:
        pass

model = YOLO(MODEL_PATH)
# Use GPU + FP16 if available to speed up inference
if DEVICE != "cpu":
    try:
        model.to("cuda")
        if hasattr(model, "model") and hasattr(model.model, "half"):
            model.model.half()
    except Exception:
        pass

# cuDNN auto-tuner cho kích thước input cố định
try:
    torch.backends.cudnn.benchmark = True
except Exception:
    pass

# Xác định các lớp vi phạm để model chỉ dự đoán các lớp này (giảm thời gian NMS)
VIOLATION_CLASSES = []
try:
    if hasattr(model, 'names') and isinstance(model.names, (list, dict)):
        names = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}
        for idx, name in names.items():
            n = str(name)
            if ('Off' in n) or n.lower().startswith('no_'):
                VIOLATION_CLASSES.append(int(idx))
except Exception:
    VIOLATION_CLASSES = []

# Warm-up to reduce first-frame latency
try:
    dummy = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
    _ = model.predict(source=dummy, conf=CONF, imgsz=IMGSZ, verbose=False, device=DEVICE)
except Exception:
    pass

# Keep track of latest annotated video URLs for result pages
LATEST_ANNOTATED_URL = None
LATEST_ANNOTATED_URL_WEBCAM = None
# Live JPEG frame for webcam streaming (updated during detection)
LAST_FRAME_WEBCAM = None

# In-memory recent events for dashboard (last N records)
RECENT_EVENTS = deque(maxlen=5000)  # each: {ts: epoch, label: str, conf: float}

def run_detection(source_path, is_webcam=False, frame_skip_override=None, write_video=True):
    # Use DirectShow for any integer webcam index on Windows to giảm latency & tăng tương thích
    if isinstance(source_path, int):
        cap = cv2.VideoCapture(source_path, cv2.CAP_DSHOW)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
    else:
        cap = cv2.VideoCapture(source_path)
    log = []
    # Ghi vi phạm
    # - Mặc định: tối đa 1/nhãn trong mỗi LOG_INTERVAL (pending_best_by_label)
    # - Nếu LOG_PER_BOX=1: cho phép nhiều đối tượng/nhãn, dùng IOU để khử trùng trong LOG_INTERVAL
    last_log_time_by_label = {}
    pending_best_by_label = {}  # label -> {label, conf, xyxy}
    recent_boxes_by_label = {}  # label -> list[{ts, xyxy}]
    # Prepare output directory for annotated video per run
    OUTPUT_BASE = os.path.join('static', 'outputs', 'videos')
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S')
    source_label = 'webcam' if is_webcam else 'upload'
    annotated_ext = 'mp4'
    annotated_path = os.path.join(OUTPUT_BASE, f'annotated_{run_id}.{annotated_ext}')
    writer = None if write_video else None
    # Try to determine FPS from source; fallback to 20
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0 or src_fps > 120:
        src_fps = 20.0
    global LATEST_ANNOTATED_URL, LATEST_ANNOTATED_URL_WEBCAM, LAST_FRAME_WEBCAM
    frame_written = 0
    
    if not cap.isOpened():
        print(f"❌ Không thể mở video: {source_path}")
        return
    # Tùy chọn: bỏ qua khung hình để tăng tốc (1 = không bỏ qua)
    frame_skip = int(frame_skip_override) if frame_skip_override else FRAME_SKIP_DEFAULT
    frame_idx = 0
    # Set effective FPS to preserve perceived duration when skipping frames and write skipping
    write_skip = max(1, WRITE_SKIP)
    effective_fps = max(1.0, float(src_fps) / float((frame_skip if frame_skip > 0 else 1) * write_skip))
    print(f"[Writer] src_fps={src_fps}, frame_skip={frame_skip}, effective_fps={effective_fps}")

    while cap.isOpened():
        grabbed = cap.grab()
        if not grabbed:
            break
        # Bỏ qua một số khung hình để giảm tải xử lý (không decode khung bị bỏ qua)
        frame_idx += 1
        if frame_skip > 1 and (frame_idx % frame_skip != 0):
            continue
        # Decode khung hình chỉ khi cần xử lý
        ret, frame = cap.retrieve()
        if not ret or frame is None:
            continue
        # Optional: resize to IMGSZ for faster preprocessing and consistent input
        if IMGSZ > 0:
            frame = cv2.resize(frame, (IMGSZ, IMGSZ), interpolation=cv2.INTER_AREA)

        results = model.predict(
            source=frame,
            conf=CONF,
            imgsz=IMGSZ,
            verbose=False,
            device=DEVICE,
            iou=0.45,
            max_det=50,
            classes=VIOLATION_CLASSES if VIOLATION_CLASSES else None,
        )
        # Draw only violating boxes on frame; always write frame to video
        annotated = frame.copy() if frame is not None else None
        violation_drawn = False
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                conf = float(box.conf[0])

                if "Off" in label and conf >= CONF:
                    xyxy_list = box.xyxy[0].tolist()
                    if LOG_PER_BOX:
                        # Khử trùng theo IOU với các box đã ghi trong LOG_INTERVAL
                        lst = recent_boxes_by_label.setdefault(label, [])
                        # loại bỏ box quá hạn
                        now_ts_local = time.time()
                        recent_boxes_by_label[label] = [b for b in lst if (now_ts_local - b["ts"]) < LOG_INTERVAL]
                        def iou(a, b):
                            ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
                            inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
                            inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
                            iw, ih = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
                            inter = iw * ih
                            area_a = max(0, ax2-ax1) * max(0, ay2-ay1)
                            area_b = max(0, bx2-bx1) * max(0, by2-by1)
                            union = area_a + area_b - inter if (area_a + area_b - inter) > 0 else 1e-6
                            return inter / union
                        is_new = True
                        for b in recent_boxes_by_label[label]:
                            if iou(xyxy_list, b["xyxy"]) >= 0.5:
                                is_new = False
                                break
                        if is_new:
                            # Log NGAY từng đối tượng mới
                            log.append({
                                "Thời gian": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "Vi phạm": label,
                                "Độ tin cậy": round(conf, 2),
                                "Vị trí": xyxy_list,
                                "Nguồn": source_label,
                                "Phiên": run_id,
                            })
                            RECENT_EVENTS.append({
                                "ts": now_ts_local,
                                "label": label,
                                "conf": float(conf),
                                "source": source_label,
                                "run_id": run_id,
                            })
                            recent_boxes_by_label[label].append({"ts": now_ts_local, "xyxy": xyxy_list})
                    else:
                        # Cập nhật vi phạm tốt nhất theo NHÃN trong cửa sổ thời gian
                        best = pending_best_by_label.get(label)
                        if (best is None) or (conf > best["conf"]):
                            pending_best_by_label[label] = {
                                "label": label,
                                "conf": conf,
                                "xyxy": xyxy_list,
                            }
                    # Vẫn vẽ khung để hiển thị trực quan
                    if annotated is not None:
                        try:
                            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            cv2.putText(annotated, f"{label} {conf:.2f}", (x1, max(0, y1 - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                            violation_drawn = True
                        except Exception:
                            pass

        # Sau khi xử lý frame: với mỗi nhãn, nếu qua LOG_INTERVAL thì ghi một mục cho nhãn đó
        now_ts = time.time()
        if pending_best_by_label:
            to_delete = []
            for lbl, best in pending_best_by_label.items():
                last_t = last_log_time_by_label.get(lbl, 0.0)
                if (now_ts - last_t) >= LOG_INTERVAL:
                    log.append({
                        "Thời gian": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Vi phạm": best["label"],
                        "Độ tin cậy": round(best["conf"], 2),
                        "Vị trí": best["xyxy"],
                        "Nguồn": source_label,
                        "Phiên": run_id,
                    })
                    # Push to recent events for dashboard (epoch timestamp)
                    RECENT_EVENTS.append({
                        "ts": now_ts,
                        "label": best["label"],
                        "conf": float(best["conf"]),
                        "source": source_label,
                        "run_id": run_id,
                    })
                    last_log_time_by_label[lbl] = now_ts
                    to_delete.append(lbl)
            for lbl in to_delete:
                pending_best_by_label.pop(lbl, None)

        # Initialize writer lazily and write the frame regardless of violation presence
        if annotated is not None and write_video:
            if writer is None:
                h, w = annotated.shape[:2]
                # Try codecs in order for best browser compatibility
                for codec in ('avc1', 'H264', 'mp4v'):
                    try:
                        fourcc = cv2.VideoWriter_fourcc(*codec)
                        tmp_writer = cv2.VideoWriter(annotated_path, fourcc, effective_fps, (w, h))
                        if tmp_writer.isOpened():
                            writer = tmp_writer
                            print(f"[Writer] Opened with codec={codec}, fps={effective_fps}, size={(w,h)}, path={annotated_path}")
                            break
                        else:
                            tmp_writer.release()
                    except Exception:
                        pass
                # Fallback: try again with mp4v
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    writer = cv2.VideoWriter(annotated_path, fourcc, effective_fps, (w, h))
                    if writer.isOpened():
                        print(f"[Writer] Fallback opened with mp4v, fps={effective_fps}, size={(w,h)}")
            if writer is not None and writer.isOpened():
                # chỉ ghi mỗi WRITE_SKIP khung để giảm IO
                if (frame_idx // max(1, frame_skip)) % write_skip == 0:
                    writer.write(annotated)
                    frame_written += 1
            # Cập nhật khung live cho webcam (MJPEG)
            if is_webcam and annotated is not None:
                try:
                    ok, jpg = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        LAST_FRAME_WEBCAM = jpg.tobytes()
                except Exception:
                    pass
            # If still not opened, attempt AVI fallback (may play in some browsers)
            if write_video and (writer is None or not writer.isOpened()):
                alt_path = os.path.join(OUTPUT_BASE, f'annotated_{run_id}.avi')
                try:
                    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
                    tmp_writer = cv2.VideoWriter(alt_path, fourcc, effective_fps, (w, h))
                    if tmp_writer.isOpened():
                        writer = tmp_writer
                        annotated_path = alt_path
                        annotated_ext = 'avi'
                        print(f"[Writer] AVI fallback opened with MJPG, fps={effective_fps}, path={annotated_path}")
                        writer.write(annotated)
                        frame_written += 1
                except Exception:
                    pass

    cap.release()
    cv2.destroyAllWindows()

    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"vi_pham_{timestamp}.csv"

    if not log:
        df = pd.DataFrame(columns=["Thời gian", "Vi phạm", "Độ tin cậy", "Vị trí", "Nguồn", "Phiên"])
    else:
        df = pd.DataFrame(log)

    df.to_csv(os.path.join(LOG_FOLDER, "vi_pham.csv"), index=False, encoding="utf-8")
    df.to_csv(os.path.join(LOG_FOLDER, filename), index=False, encoding="utf-8")

    print(f"✅ Đã ghi {len(log)} vi phạm vào logs/{filename}")
    if writer is not None:
        try:
            writer.release()
        except Exception:
            pass
    # Expose latest annotated video URL for result page if file is valid
    try:
        if write_video and frame_written > 0 and os.path.exists(annotated_path) and os.path.getsize(annotated_path) > 0:
            cb = int(datetime.now().timestamp())
            rel_name = os.path.basename(annotated_path)
            url = f"/static/outputs/videos/{rel_name}?t={cb}"
            if is_webcam:
                LATEST_ANNOTATED_URL_WEBCAM = url
            else:
                LATEST_ANNOTATED_URL = url
            print(f"[Writer] Done: frames={frame_written}, size={os.path.getsize(annotated_path)} bytes, url={url}")
        else:
            if is_webcam:
                LATEST_ANNOTATED_URL_WEBCAM = None
            else:
                LATEST_ANNOTATED_URL = None
            print("[Writer] No frames written or empty file; video_url is None")
    except Exception:
        if is_webcam:
            LATEST_ANNOTATED_URL_WEBCAM = None
        else:
            LATEST_ANNOTATED_URL = None

@app.route("/", methods=["GET", "POST"])
def index():
    try:
        if request.method == "POST":
            source_type = request.form.get("source_type")
            if source_type == "webcam":
                cam_idx_val = request.form.get("cam_index", "0")
                try:
                    cam_idx = int(cam_idx_val)
                except Exception:
                    cam_idx = 0
                Thread(target=run_detection, args=(cam_idx, True), daemon=True).start()
            elif source_type == "upload":
                file = request.files["video"]
                if file and file.filename != "":
                    filepath = os.path.join(UPLOAD_FOLDER, "video.mp4")
                    file.save(filepath)
                    # Tăng tốc upload: chạy nền, tăng frame skip, tùy chọn tắt ghi video
                    upload_skip = int(os.getenv("UPLOAD_FRAME_SKIP", "4"))
                    upload_write = os.getenv("UPLOAD_WRITE_VIDEO", "1") != "0"
                    Thread(target=run_detection, args=(filepath, False, upload_skip, upload_write), daemon=True).start()
            # Redirect to proper result page
            return redirect("/ket-qua-webcam" if source_type == "webcam" else "/ket-qua")
        return render_template("index.html")
    except Exception as e:
        return f"❌ Lỗi: {e}"

@app.route("/ket-qua")
def ket_qua():
    csv_path = os.path.join(LOG_FOLDER, "vi_pham.csv")
    video_url = LATEST_ANNOTATED_URL
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            violations = df.to_dict(orient="records")
        except pd.errors.EmptyDataError:
            violations = []
    else:
        violations = []
    return render_template("result.html", violations=violations, video_url=video_url)

@app.route("/webcam-start")
def webcam_start():
    try:
        cam_idx = int(request.args.get("cam", "0"))
    except Exception:
        cam_idx = 0
    Thread(target=run_detection, args=(cam_idx, True), daemon=True).start()
    return redirect("/ket-qua-webcam")

@app.route("/ket-qua-webcam")
def ket_qua_webcam():
    csv_path = os.path.join(LOG_FOLDER, "vi_pham.csv")
    video_url = LATEST_ANNOTATED_URL_WEBCAM
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            violations = df.to_dict(orient="records")
        except pd.errors.EmptyDataError:
            violations = []
    else:
        violations = []
    return render_template("result2.html", violations=violations, video_url=video_url)

@app.route('/metrics.json')
def metrics_json():
    try:
        window = float(request.args.get('window', '70'))  # seconds, default ~1m10s
    except Exception:
        window = 70.0
    source_filter = request.args.get('source')  # 'webcam' or 'upload'
    now_ts = time.time()
    cutoff = now_ts - window
    # Filter events within window
    recent = [e for e in list(RECENT_EVENTS) if e.get('ts', 0) >= cutoff and (source_filter is None or e.get('source') == source_filter)]
    total = len(recent)
    by_label = Counter(e['label'] for e in recent)
    top_label = None
    if by_label:
        lbl, cnt = by_label.most_common(1)[0]
        top_label = {"label": lbl, "count": cnt}
    # latest 20 events
    latest = recent[-20:]
    return {
        "window_sec": window,
        "total": total,
        "by_label": dict(by_label),
        "top_label": top_label,
        "latest": latest,
        "video_url_webcam": LATEST_ANNOTATED_URL_WEBCAM,
        "running": LAST_FRAME_WEBCAM is not None,
        "source": source_filter,
    }

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/dashboard-webcam')
def dashboard_webcam():
    return render_template('dashboard.html', initial_source='webcam', show_live=True)

@app.route('/dashboard-upload')
def dashboard_upload():
    return render_template('dashboard2.html')

@app.route('/webcam-stream')
def webcam_stream():
    def gen():
        import time as _t
        boundary = b'--frame\r\n'
        headers = b'Content-Type: image/jpeg\r\n\r\n'
        while True:
            if LAST_FRAME_WEBCAM is not None:
                yield boundary + headers + LAST_FRAME_WEBCAM + b"\r\n"
            _t.sleep(0.05)
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/thong-ke')
def thong_ke():
    # Đọc file log hiện tại và gom theo nhãn, hỗ trợ tham số window (giây)
    csv_path = os.path.join(LOG_FOLDER, "vi_pham.csv")
    total = 0
    by_label = {}
    latest = []
    window = request.args.get('window')
    source_filter = request.args.get('source')
    try:
        df = pd.read_csv(csv_path)
        if not df.empty:
            # Filter by source if requested and column exists
            if source_filter and ('Nguồn' in df.columns):
                df = df[df['Nguồn'] == source_filter]
            if window:
                try:
                    win = float(window)
                    # parse time and filter
                    df['__ts'] = pd.to_datetime(df['Thời gian'])
                    cutoff = pd.Timestamp.now() - pd.Timedelta(seconds=win)
                    df = df[df['__ts'] >= cutoff]
                except Exception:
                    pass
            total = len(df)
            by = df['Vi phạm'].value_counts().to_dict()
            by_label = {str(k): int(v) for k,v in by.items()}
            latest = df.tail(50).to_dict(orient='records')
    except Exception:
        pass
    top_label = None
    if by_label:
        lbl = max(by_label, key=by_label.get)
        top_label = {"label": lbl, "count": by_label[lbl]}
    return render_template('stats.html', total=total, by_label=by_label, top_label=top_label, latest=latest)

@app.route('/thong-ke.json')
def thong_ke_json():
    # JSON tương tự để dùng cho mục đích khác
    csv_path = os.path.join(LOG_FOLDER, "vi_pham.csv")
    total = 0
    by_label = {}
    latest = []
    source_filter = request.args.get('source')
    try:
        df = pd.read_csv(csv_path)
        if not df.empty:
            if source_filter and ('Nguồn' in df.columns):
                df = df[df['Nguồn'] == source_filter]
            total = len(df)
            by = df['Vi phạm'].value_counts().to_dict()
            by_label = {str(k): int(v) for k,v in by.items()}
            latest = df.tail(50).to_dict(orient='records')
    except Exception:
        pass
    top_label = None
    if by_label:
        lbl = max(by_label, key=by_label.get)
        top_label = {"label": lbl, "count": by_label[lbl]}
    return {"total": total, "by_label": by_label, "top_label": top_label, "latest": latest}
@app.route("/download-log")
def download_log():
    csv_path = os.path.join(LOG_FOLDER, "vi_pham.csv")
    if os.path.exists(csv_path):
        return send_file(csv_path, as_attachment=True)
    else:
        return "❌ Không tìm thấy file log.", 404

if __name__ == "__main__":
    app.run(debug=True)