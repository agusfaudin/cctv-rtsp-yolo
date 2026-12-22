import json
import os
import struct
import sys
import time
import math
import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(1)

# COCO class IDs: 0=person, 2=car, 3=motorcycle
TARGET_CLASSES = {
    0: "orang",
    2: "mobil",
    3: "motor",
}

def emit(payload):
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()

class CentroidTracker:
    def __init__(self, max_disappeared=12, max_distance=80):
        self.next_id = 1
        self.objects = {}       # id -> (cx, cy, label)
        self.prev_pos = {}      # id -> (px, py)
        self.disappeared = {}   # id -> count
        self.counted = set()    # ids already counted
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, detections):
        # detections: list of (cx, cy, label, box)
        if len(detections) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self._deregister(oid)
            return []

        if len(self.objects) == 0:
            tracked = []
            for cx, cy, label, box in detections:
                oid = self._register(cx, cy, label)
                tracked.append((oid, cx, cy, label, box, None))
            return tracked

        object_ids = list(self.objects.keys())
        object_pts = [(self.objects[oid][0], self.objects[oid][1]) for oid in object_ids]

        used_rows = set()
        used_cols = set()
        pairs = []

        for r, (ox, oy) in enumerate(object_pts):
            for c, (cx, cy, label, _) in enumerate(detections):
                if self.objects[object_ids[r]][2] != label:
                    continue
                dist = math.hypot(ox - cx, oy - cy)
                if dist <= self.max_distance:
                    pairs.append((dist, r, c))

        pairs.sort(key=lambda x: x[0])
        tracked = []

        for _, r, c in pairs:
            if r in used_rows or c in used_cols:
                continue
            oid = object_ids[r]
            cx, cy, label, box = detections[c]
            prev = (self.objects[oid][0], self.objects[oid][1])
            self.prev_pos[oid] = prev
            self.objects[oid] = (cx, cy, label)
            self.disappeared[oid] = 0
            used_rows.add(r)
            used_cols.add(c)
            tracked.append((oid, cx, cy, label, box, prev))

        for r in range(len(object_ids)):
            if r not in used_rows:
                oid = object_ids[r]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self._deregister(oid)

        for c in range(len(detections)):
            if c not in used_cols:
                cx, cy, label, box = detections[c]
                oid = self._register(cx, cy, label)
                tracked.append((oid, cx, cy, label, box, None))

        return tracked

    def _register(self, cx, cy, label):
        oid = self.next_id
        self.next_id += 1
        self.objects[oid] = (cx, cy, label)
        self.prev_pos[oid] = (cx, cy)
        self.disappeared[oid] = 0
        return oid

    def _deregister(self, oid):
        self.objects.pop(oid, None)
        self.prev_pos.pop(oid, None)
        self.disappeared.pop(oid, None)
        self.counted.discard(oid)

def letterbox(img, new_shape=(320, 320)):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (new_shape[1] - nw) / 2, (new_shape[0] - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, left, top

def read_exact(stream, n):
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)

def process_frame(frame, session, input_name, in_h, in_w, conf_thresh, tracker, orientation, line_pos):
    orig_h, orig_w = frame.shape[:2]
    img, ratio, pad_x, pad_y = letterbox(frame, (in_h, in_w))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    blob = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    blob = np.expand_dims(blob, axis=0)

    outputs = session.run(None, {input_name: blob})[0]
    # YOLOv8 output shape: (1, 84, N) -> transpose to (N, 84)
    preds = np.squeeze(outputs, axis=0).T

    boxes_xywh = []
    scores = []
    class_ids = []

    # Vectorized class filtering for speed
    class_scores = preds[:, 4:]
    # Only check columns 0, 2, 3
    sub_scores = class_scores[:, [0, 2, 3]]
    best_idx = np.argmax(sub_scores, axis=1)
    best_conf = sub_scores[np.arange(len(sub_scores)), best_idx]
    mask = best_conf >= conf_thresh

    filtered_preds = preds[mask]
    filtered_conf = best_conf[mask]
    filtered_cls = np.array([0, 2, 3])[best_idx[mask]]

    for i in range(len(filtered_preds)):
        cx, cy, bw, bh = filtered_preds[i, :4]
        x1 = int(((cx - bw / 2) - pad_x) / ratio)
        y1 = int(((cy - bh / 2) - pad_y) / ratio)
        w = int(bw / ratio)
        h = int(bh / ratio)
        boxes_xywh.append([x1, y1, w, h])
        scores.append(float(filtered_conf[i]))
        class_ids.append(int(filtered_cls[i]))

    detections = []
    out_boxes = []
    if boxes_xywh:
        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_thresh, 0.45)
        for idx in np.array(indices).flatten():
            x, y, w, h = boxes_xywh[idx]
            cls_id = class_ids[idx]
            label = TARGET_CLASSES.get(cls_id)
            if not label:
                continue
            cx = x + w // 2
            cy = y + h // 2
            detections.append((cx, cy, label, (x, y, w, h, round(scores[idx], 2))))

    tracked = tracker.update(detections)
    events = []
    line_y = int(orig_h * line_pos)
    line_x = int(orig_w * line_pos)

    for oid, cx, cy, label, (x, y, w, h, conf), prev in tracked:
        out_boxes.append({
            "id": oid,
            "label": label,
            "conf": conf,
            "x": round(x / orig_w, 4),
            "y": round(y / orig_h, 4),
            "w": round(w / orig_w, 4),
            "h": round(h / orig_h, 4),
        })
        if prev is not None and oid not in tracker.counted:
            px, py = prev
            if orientation == "horizontal":
                if py < line_y <= cy:
                    tracker.counted.add(oid)
                    events.append({"label": label, "direction": "arah1"})
                elif py > line_y >= cy:
                    tracker.counted.add(oid)
                    events.append({"label": label, "direction": "arah2"})
            else:
                if px < line_x <= cx:
                    tracker.counted.add(oid)
                    events.append({"label": label, "direction": "arah1"})
                elif px > line_x >= cx:
                    tracker.counted.add(oid)
                    events.append({"label": label, "direction": "arah2"})

    emit({
        "type": "detections",
        "boxes": out_boxes,
        "events": events,
    })

def run():
    input_mode = os.environ.get("INPUT_MODE", "rtsp").strip().lower()
    rtsp_url = os.environ.get("RTSP_URL", "").strip()
    model_path = os.environ.get("MODEL_PATH", "/home/agusfaudin/cctv-monitor/models/yolov8n.onnx")
    orientation = os.environ.get("LINE_ORIENTATION", "horizontal")
    line_pos = float(os.environ.get("LINE_POSITION", "0.5"))
    conf_thresh = float(os.environ.get("CONF_THRESHOLD", "0.4"))
    detect_fps = max(1.0, min(15.0, float(os.environ.get("DETECT_FPS", "4"))))
    ort_threads = max(1, min(4, int(os.environ.get("ORT_THREADS", "1"))))

    if input_mode != "stdin" and not rtsp_url:
        emit({"type": "error", "message": "RTSP_URL kosong"})
        sys.exit(1)

    if not os.path.exists(model_path):
        emit({"type": "error", "message": f"Model ONNX tidak ditemukan: {model_path}"})
        sys.exit(1)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = ort_threads
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    shape = input_meta.shape
    in_h = int(shape[2]) if isinstance(shape[2], int) else 320
    in_w = int(shape[3]) if isinstance(shape[3], int) else 320

    tracker = CentroidTracker(max_disappeared=6, max_distance=140)

    if input_mode == "stdin":
        emit({"type": "ready", "inputSize": [in_w, in_h], "mode": "stdin"})
        stdin_buf = sys.stdin.buffer
        while True:
            header = read_exact(stdin_buf, 4)
            if not header:
                break
            (frame_len,) = struct.unpack(">I", header)
            if frame_len == 0 or frame_len > 10 * 1024 * 1024:
                continue
            payload = read_exact(stdin_buf, frame_len)
            if not payload:
                break
            frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                emit({"type": "detections", "boxes": [], "events": []})
                continue
            process_frame(frame, session, input_name, in_h, in_w, conf_thresh, tracker, orientation, line_pos)
        return

    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;10000000"
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        emit({"type": "error", "message": "Gagal membuka stream RTSP di detector"})
        sys.exit(1)

    emit({"type": "ready", "inputSize": [in_w, in_h], "mode": "rtsp"})
    min_interval = 1.0 / detect_fps
    last_infer_at = 0.0

    while True:
        # Grab latest frame to minimize latency
        if not cap.grab():
            emit({"type": "error", "message": "Stream RTSP terputus di detector"})
            break
        now = time.monotonic()
        if now - last_infer_at < min_interval:
            time.sleep(0.01)
            continue
        ret, frame = cap.retrieve()
        if not ret or frame is None:
            time.sleep(0.05)
            continue
        last_infer_at = now
        process_frame(frame, session, input_name, in_h, in_w, conf_thresh, tracker, orientation, line_pos)

    cap.release()

if __name__ == "__main__":
    run()
