import base64
import json
import os
import struct
import sys
import time
import math
import cv2
import numpy as np
try:
    import onnxruntime as ort
    try:
        import spacemit_ort  # registers SpaceMITExecutionProvider
    except Exception:
        pass
except ImportError:
    ort = None


class OpenCVDNNWrapper:
    def __init__(self, model_path):
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def run(self, _output_names, feed_dict):
        blob = next(iter(feed_dict.values()))
        self.net.setInput(blob)
        return [self.net.forward()]


cv2.setNumThreads(1)

# COCO class IDs: 0=person, 2=car, 3=motorcycle, 14-23=animals (bird/bat, cat, dog, etc.)
TARGET_CLASS_IDS = (0, 2, 3, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23)
TARGET_CLASS_IDS_ARR = np.array(TARGET_CLASS_IDS, dtype=np.int32)
TARGET_CLASSES = {
    0: "orang",
    2: "mobil",
    3: "motor",
    14: "hewan",  # bird / kelelawar
    15: "hewan",  # cat / kucing
    16: "hewan",  # dog / anjing
    17: "hewan",  # horse / kuda
    18: "hewan",  # sheep / domba
    19: "hewan",  # cow / sapi
    20: "hewan",  # elephant
    21: "hewan",  # bear
    22: "hewan",  # zebra
    23: "hewan",  # giraffe
}
ANIMAL_CLASS_IDS = frozenset((14, 15, 16, 17, 18, 19, 20, 21, 22, 23))
RIDER_VEHICLE_PAIR = frozenset(("orang", "motor"))


def emit(payload):
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def compute_iou(box_a, box_b):
    # Boxes are normalized (x, y, w, h)
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1 = ax1 if ax1 > bx1 else bx1
    iy1 = ay1 if ay1 > by1 else by1
    ix2 = ax2 if ax2 < bx2 else bx2
    iy2 = ay2 if ay2 < by2 else by2

    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


class SmartTracker:
    """
    Normalized, frame- and time-aware tracker with constant-velocity prediction,
    IoU + distance association, and rider/motor class stabilization.
    Safe even at very low CPU FPS (e.g. 0.5-1.5 FPS on Orange Pi Zero 3).
    """

    def __init__(self, max_missed_frames=4, max_disappeared_sec=4.0, base_max_dist=0.35, max_dist_cap=0.68):
        self.next_id = 1
        self.tracks = {}   # id -> dict
        self.counted = set()
        self.max_missed_frames = max_missed_frames
        self.max_disappeared_sec = max_disappeared_sec
        self.base_max_dist = base_max_dist
        self.max_dist_cap = max_dist_cap

    def _effective_label(self, track):
        votes = track["votes"]
        # Bias slightly toward motor when a track has been seen as both rider and motor
        if votes.get("motor", 0) > 0 and votes["motor"] >= votes.get("orang", 0) * 0.5:
            return "motor"
        return max(votes.items(), key=lambda kv: kv[1])[0]

    def _register(self, cx, cy, label, box, now):
        oid = self.next_id
        self.next_id += 1
        votes = {"orang": 0, "mobil": 0, "motor": 0, "hewan": 0}
        votes[label] = 1
        self.tracks[oid] = {
            "cx": cx,
            "cy": cy,
            "prev_cx": cx,
            "prev_cy": cy,
            "vx": 0.0,
            "vy": 0.0,
            "box": box,
            "votes": votes,
            "label": label,
            "last_seen": now,
            "hits": 1,
            "missed": 0,
        }
        return oid

    def _deregister(self, oid):
        self.tracks.pop(oid, None)
        self.counted.discard(oid)

    def _prune(self, now):
        stale = [
            oid for oid, tr in self.tracks.items()
            if tr["missed"] > self.max_missed_frames
            and (now - tr["last_seen"]) > self.max_disappeared_sec
        ]
        for oid in stale:
            self._deregister(oid)

    def update(self, detections, now=None):
        """
        detections: list of (cx_n, cy_n, label, (x_n, y_n, w_n, h_n, conf))
        returns: list of (oid, cx_n, cy_n, effective_label, box, prev_xy_or_None)
        """
        if now is None:
            now = time.monotonic()

        if not detections:
            for tr in self.tracks.values():
                tr["missed"] += 1
            self._prune(now)
            return []

        if not self.tracks:
            tracked = []
            for cx, cy, label, box in detections:
                oid = self._register(cx, cy, label, box, now)
                tracked.append((oid, cx, cy, label, box, None))
            return tracked

        track_ids = list(self.tracks.keys())
        pairs = []

        for r, oid in enumerate(track_ids):
            tr = self.tracks[oid]
            dt = max(0.0, min(2.0, now - tr["last_seen"]))
            pred_x = tr["cx"] + tr["vx"] * dt
            pred_y = tr["cy"] + tr["vy"] * dt
            # Allow larger matching radius when frames are further apart (low FPS / fast motor)
            max_dist = min(self.max_dist_cap, self.base_max_dist + 0.30 * dt)
            tr_label = tr["label"]
            tr_box = tr["box"][:4]

            for c, (cx, cy, label, box) in enumerate(detections):
                same_class = (tr_label == label)
                pair_allowed = same_class or ({tr_label, label} == RIDER_VEHICLE_PAIR)
                if not pair_allowed:
                    continue

                dist = math.hypot(pred_x - cx, pred_y - cy)
                raw_dist = math.hypot(tr["cx"] - cx, tr["cy"] - cy)
                best_dist = min(dist, raw_dist)
                iou = compute_iou(tr_box, box[:4])

                if best_dist > max_dist and iou < 0.15:
                    continue

                # Lower cost is better
                cost = best_dist - (0.18 * iou)
                if not same_class:
                    # Only bridge rider <-> motor when overlap or proximity is strong
                    if iou < 0.15 and best_dist > 0.22:
                        continue
                    cost += 0.08
                pairs.append((cost, r, c))

        pairs.sort(key=lambda x: x[0])
        used_rows = set()
        used_cols = set()
        tracked = []

        for _, r, c in pairs:
            if r in used_rows or c in used_cols:
                continue
            oid = track_ids[r]
            tr = self.tracks[oid]
            cx, cy, label, box = detections[c]
            prev_x, prev_y = tr["cx"], tr["cy"]
            dt = max(0.01, now - tr["last_seen"])

            # EMA velocity smoothing (clamped to avoid outlier spikes)
            inst_vx = max(-2.5, min(2.5, (cx - prev_x) / dt))
            inst_vy = max(-2.5, min(2.5, (cy - prev_y) / dt))
            alpha = 0.55 if tr["hits"] >= 2 else 0.75
            tr["vx"] = alpha * inst_vx + (1.0 - alpha) * tr["vx"]
            tr["vy"] = alpha * inst_vy + (1.0 - alpha) * tr["vy"]

            tr["prev_cx"] = prev_x
            tr["prev_cy"] = prev_y
            tr["cx"] = cx
            tr["cy"] = cy
            tr["box"] = box
            tr["last_seen"] = now
            tr["hits"] += 1
            tr["missed"] = 0
            tr["votes"][label] = tr["votes"].get(label, 0) + 1
            tr["label"] = self._effective_label(tr)

            used_rows.add(r)
            used_cols.add(c)
            tracked.append((oid, cx, cy, tr["label"], box, (prev_x, prev_y)))

        for r, oid in enumerate(track_ids):
            if r not in used_rows:
                self.tracks[oid]["missed"] += 1
        self._prune(now)

        for c in range(len(detections)):
            if c not in used_cols:
                cx, cy, label, box = detections[c]
                oid = self._register(cx, cy, label, box, now)
                tracked.append((oid, cx, cy, label, box, None))

        return tracked


def letterbox(img, new_shape=(320, 320)):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if nw != w or nh != h:
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img
    dw, dh = (new_shape[1] - nw) / 2.0, (new_shape[0] - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return resized, r, left, top
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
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


def load_face_cascade():
    try:
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(cascade_path):
            clf = cv2.CascadeClassifier(cascade_path)
            if not clf.empty():
                return clf
    except Exception:
        pass
    return None


def capture_person_face_b64(frame, x_n, y_n, w_n, h_n, face_cascade):
    """
    Capture clear face/upper-body crop as a JPEG data URI in memory.
    Only invoked when an 'orang' crosses the counting line (negligible CPU cost).
    Returns (data_uri_or_None, crop_type).
    """
    orig_h, orig_w = frame.shape[:2]
    px = max(0, int(x_n * orig_w))
    py = max(0, int(y_n * orig_h))
    pw = max(1, int(w_n * orig_w))
    ph = max(1, int(h_n * orig_h))
    x2 = min(orig_w, px + pw)
    y2 = min(orig_h, py + ph)
    bw = x2 - px
    bh = y2 - py
    if bw < 16 or bh < 16:
        return None, ""

    # Include slight margin around upper body (head, shoulders, chest) for better recognition
    pad_side = int(bw * 0.10)
    pad_top = int(bh * 0.06)
    ux1 = max(0, px - pad_side)
    ux2 = min(orig_w, x2 + pad_side)
    uy1 = max(0, py - pad_top)
    uy2 = min(orig_h, py + max(32, int(bh * 0.58)))
    upper_crop = frame[uy1:uy2, ux1:ux2]
    if upper_crop.size == 0:
        return None, ""

    chosen = upper_crop
    crop_type = "head"

    if face_cascade is not None:
        try:
            # Search face in the top 65% of the upper-body crop
            head_search_h = max(24, int(upper_crop.shape[0] * 0.65))
            gray = cv2.cvtColor(upper_crop[:head_search_h, :], cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=(22, 22),
            )
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                pad_x = int(fw * 0.55)
                pad_y_top = int(fh * 0.45)
                pad_y_bot = int(fh * 0.75)
                cx1 = max(0, fx - pad_x)
                cy1 = max(0, fy - pad_y_top)
                cx2 = min(upper_crop.shape[1], fx + fw + pad_x)
                cy2 = min(upper_crop.shape[0], fy + fh + pad_y_bot)
                face_roi = upper_crop[cy1:cy2, cx1:cx2]
                if face_roi.size > 0:
                    chosen = face_roi
                    crop_type = "face"
        except Exception:
            pass

    ch, cw = chosen.shape[:2]
    longest = max(ch, cw)
    max_side = 480
    min_side = 180
    if longest > max_side:
        scale = max_side / longest
        chosen = cv2.resize(
            chosen,
            (max(1, int(cw * scale)), max(1, int(ch * scale))),
            interpolation=cv2.INTER_AREA,
        )
    elif longest < min_side:
        scale = min(2.0, min_side / longest)
        chosen = cv2.resize(
            chosen,
            (max(1, int(cw * scale)), max(1, int(ch * scale))),
            interpolation=cv2.INTER_LANCZOS4,
        )

    # Skip bilateralFilter to preserve crisp facial details on CCTV crops

    # Boost contrast gently only on dark/low-contrast CCTV crops
    try:
        lab = cv2.cvtColor(chosen, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        mean_l = float(np.mean(l_chan))
        std_l = float(np.std(l_chan))
        if mean_l < 115.0 or std_l < 42.0:
            clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(4, 4))
            l_chan = clahe.apply(l_chan)
            chosen = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    except Exception:
        pass

    # Light unsharp mask to crisp up facial/clothing edges
    try:
        blurred = cv2.GaussianBlur(chosen, (0, 0), sigmaX=0.8)
        chosen = cv2.addWeighted(chosen, 1.35, blurred, -0.35, 0)
    except Exception:
        pass

    ok, buf = cv2.imencode(".jpg", chosen, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        return None, ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", crop_type


def process_frame(frame, session, input_name, in_h, in_w, conf_thresh, tracker, orientation, line_pos, fps_state, face_cascade=None, ignore_bottom_ratio=0.0, face_capture_enabled=False):
    t0 = time.monotonic()
    orig_h, orig_w = frame.shape[:2]
    img, ratio, pad_x, pad_y = letterbox(frame, (in_h, in_w))

    # C++ fused BGR->RGB, HWC->CHW, scale 1/255
    blob = cv2.dnn.blobFromImage(img, scalefactor=1.0 / 255.0, swapRB=True, crop=False)

    outputs = session.run(None, {input_name: blob})[0]
    # Support both (1, 84, N) and (1, N, 84)
    preds = np.squeeze(outputs, axis=0)
    if preds.shape[0] < preds.shape[1] and preds.shape[0] <= 100:
        preds = preds.T

    # Vectorized filtering across target classes (0=orang, 2=mobil, 3=motor)
    sub_scores = preds[:, [4 + cid for cid in TARGET_CLASS_IDS]]
    best_idx = np.argmax(sub_scores, axis=1)
    best_conf = sub_scores[np.arange(len(sub_scores)), best_idx]

    # Slightly lower threshold for motorcycle & animals (handles motion blur, small size & night lighting)
    motor_thresh = max(0.20, min(conf_thresh, conf_thresh * 0.78))
    animal_thresh = max(0.24, min(conf_thresh, conf_thresh * 0.85))
    min_thresh = min(conf_thresh, motor_thresh, animal_thresh)
    mask = best_conf >= min_thresh

    boxes_xywh = []
    scores = []
    class_ids = []

    if np.any(mask):
        f_preds = preds[mask]
        f_conf = best_conf[mask]
        f_cls = TARGET_CLASS_IDS_ARR[best_idx[mask]]

        inv_ratio = 1.0 / ratio
        for i in range(len(f_preds)):
            cls_id = int(f_cls[i])
            conf_val = float(f_conf[i])
            if cls_id == 3:
                if conf_val < motor_thresh:
                    continue
            elif cls_id in ANIMAL_CLASS_IDS:
                if conf_val < animal_thresh:
                    continue
            elif conf_val < conf_thresh:
                continue

            cx, cy, bw, bh = f_preds[i, :4]
            x1 = int(((cx - bw * 0.5) - pad_x) * inv_ratio)
            y1 = int(((cy - bh * 0.5) - pad_y) * inv_ratio)
            w = int(bw * inv_ratio)
            h = int(bh * inv_ratio)
            if w <= 2 or h <= 2:
                continue
            boxes_xywh.append([x1, y1, w, h])
            scores.append(conf_val)
            class_ids.append(cls_id)

    detections = []
    if boxes_xywh:
        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, min_thresh, 0.45)
        if len(indices) > 0:
            inv_w = 1.0 / orig_w
            inv_h = 1.0 / orig_h
            for idx in np.array(indices).flatten():
                x, y, w, h = boxes_xywh[idx]
                cls_id = class_ids[idx]
                label = TARGET_CLASSES.get(cls_id)
                if not label:
                    continue
                x_n = max(0.0, min(1.0, x * inv_w))
                y_n = max(0.0, min(1.0, y * inv_h))
                w_n = max(0.0, min(1.0 - x_n, w * inv_w))
                h_n = max(0.0, min(1.0 - y_n, h * inv_h))
                cx_n = x_n + w_n * 0.5
                cy_n = y_n + h_n * 0.5
                # Ignore objects whose center sits in the bottom exclusion zone (e.g. parked car)
                if ignore_bottom_ratio > 0.0 and cy_n >= (1.0 - ignore_bottom_ratio):
                    continue
                # Reject oversized false-positive motor boxes (e.g. merged with parked car at night)
                if label == "motor" and (w_n > 0.42 or (w_n * h_n) > 0.14):
                    continue
                detections.append((cx_n, cy_n, label, (x_n, y_n, w_n, h_n, round(scores[idx], 2))))

    now = time.monotonic()
    tracked = tracker.update(detections, now=now)
    events = []
    out_boxes = []

    for oid, cx_n, cy_n, label, (x_n, y_n, w_n, h_n, conf), prev in tracked:
        out_boxes.append({
            "id": oid,
            "label": label,
            "conf": conf,
            "x": round(x_n, 4),
            "y": round(y_n, 4),
            "w": round(w_n, 4),
            "h": round(h_n, 4),
        })
        if prev is not None and oid not in tracker.counted:
            px_n, py_n = prev
            direction = None
            if orientation == "horizontal":
                if py_n < line_pos <= cy_n:
                    direction = "arah1"
                elif py_n > line_pos >= cy_n:
                    direction = "arah2"
            else:
                if px_n < line_pos <= cx_n:
                    direction = "arah1"
                elif px_n > line_pos >= cx_n:
                    direction = "arah2"

            if direction is not None:
                tracker.counted.add(oid)
                ev = {"label": label, "direction": direction}
                if label == "orang" and face_capture_enabled:
                    snap, crop_type = capture_person_face_b64(frame, x_n, y_n, w_n, h_n, face_cascade)
                    if snap:
                        ev["snapshot"] = snap
                        ev["cropType"] = crop_type
                events.append(ev)

    infer_ms = (time.monotonic() - t0) * 1000.0
    prev_ts = fps_state["last_ts"]
    if prev_ts > 0.0:
        dt = now - prev_ts
        if dt > 0.0:
            inst_fps = 1.0 / dt
            fps_state["ema_fps"] = 0.3 * inst_fps + 0.7 * fps_state["ema_fps"]
    fps_state["last_ts"] = now

    emit({
        "type": "detections",
        "boxes": out_boxes,
        "events": events,
        "inferMs": round(infer_ms, 1),
        "detectFps": round(fps_state["ema_fps"], 1),
    })


def has_significant_motion(frame, prev_small_gray, ignore_bottom_ratio=0.18, threshold=18, min_changed_ratio=0.004):
    """
    Ultra-fast (~1-2 ms on Orange Pi Zero 3) motion gate on a 160x90 grayscale frame.
    Prevents burning 95% CPU / thermal throttling when the road is completely empty.
    """
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if prev_small_gray is None:
        return True, gray

    h = gray.shape[0]
    active_h = max(16, int(h * (1.0 - max(0.0, min(0.5, ignore_bottom_ratio)))))
    diff = cv2.absdiff(gray[:active_h, :], prev_small_gray[:active_h, :])
    changed = int(np.count_nonzero(diff > threshold))
    total = diff.size
    ratio = (changed / total) if total > 0 else 1.0
    return (ratio >= min_changed_ratio), gray


def run():
    input_mode = os.environ.get("INPUT_MODE", "rtsp").strip().lower()
    rtsp_url = os.environ.get("RTSP_URL", "").strip()
    default_model = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "yolov8n.onnx")
    model_path = os.environ.get("MODEL_PATH", default_model)
    orientation = os.environ.get("LINE_ORIENTATION", "horizontal")
    line_pos = max(0.05, min(0.95, float(os.environ.get("LINE_POSITION", "0.5"))))
    conf_thresh = max(0.15, min(0.95, float(os.environ.get("CONF_THRESHOLD", "0.35"))))
    ignore_bottom_ratio = max(0.0, min(0.5, float(os.environ.get("IGNORE_BOTTOM_RATIO", "0.18"))))
    detect_fps = max(1.0, min(20.0, float(os.environ.get("DETECT_FPS", "4"))))
    ort_threads = max(1, min(8, int(os.environ.get("ORT_THREADS", "3"))))
    motion_gate = os.environ.get("MOTION_GATE", "1").strip() != "0"

    if input_mode != "stdin" and not rtsp_url:
        emit({"type": "error", "message": "RTSP_URL kosong"})
        sys.exit(1)

    if not os.path.exists(model_path):
        emit({"type": "error", "message": f"Model ONNX tidak ditemukan: {model_path}"})
        sys.exit(1)

    if ort is not None:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.intra_op_num_threads = ort_threads
        sess_opts.inter_op_num_threads = 1
        # Avoid busy-wait spinning that starves FFmpeg/Node on 4-core Orange Pi Zero 3
        try:
            sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        except Exception:
            pass

        session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=[ep for ep in ("SpaceMITExecutionProvider", "CPUExecutionProvider") if ep in ort.get_available_providers()])
        input_meta = session.get_inputs()[0]
        input_name = input_meta.name
        shape = input_meta.shape
        in_h = int(shape[2]) if isinstance(shape[2], int) else 320
        in_w = int(shape[3]) if isinstance(shape[3], int) else 320
    else:
        session = OpenCVDNNWrapper(model_path)
        input_name = "images"
        in_h = 640
        in_w = 640

    # Warmup inference so the first real motor isn't delayed by allocator init
    dummy = np.zeros((1, 3, in_h, in_w), dtype=np.float32)
    session.run(None, {input_name: dummy})

    tracker = SmartTracker(max_missed_frames=4, max_disappeared_sec=4.0, base_max_dist=0.35, max_dist_cap=0.68)
    face_capture_enabled = os.environ.get("FACE_CAPTURE_ENABLED", "1").strip() == "1"
    face_cascade = load_face_cascade() if face_capture_enabled else None
    fps_state = {"last_ts": 0.0, "ema_fps": 0.0}
    prev_small_gray = None
    last_full_infer = 0.0
    heartbeat_sec = 5.0

    if input_mode == "stdin":
        emit({"type": "ready", "inputSize": [in_w, in_h], "mode": "stdin", "model": os.path.basename(model_path)})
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
                emit({"type": "detections", "boxes": [], "events": [], "inferMs": 0.0, "detectFps": 0.0})
                continue

            now = time.monotonic()
            should_infer = True
            if motion_gate and not tracker.tracks and (now - last_full_infer) < heartbeat_sec:
                moved, prev_small_gray = has_significant_motion(frame, prev_small_gray, ignore_bottom_ratio)
                should_infer = moved
            else:
                _, prev_small_gray = has_significant_motion(frame, prev_small_gray, ignore_bottom_ratio)

            if not should_infer:
                emit({
                    "type": "detections",
                    "boxes": [],
                    "events": [],
                    "inferMs": 0.0,
                    "detectFps": round(fps_state["ema_fps"], 1),
                    "skipped": True,
                })
                continue

            last_full_infer = now
            process_frame(frame, session, input_name, in_h, in_w, conf_thresh, tracker, orientation, line_pos, fps_state, face_cascade, ignore_bottom_ratio, face_capture_enabled)
        return

    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;10000000"
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        emit({"type": "error", "message": "Gagal membuka stream RTSP di detector"})
        sys.exit(1)

    emit({"type": "ready", "inputSize": [in_w, in_h], "mode": "rtsp", "model": os.path.basename(model_path)})
    min_interval = 1.0 / detect_fps
    last_infer_at = 0.0

    while True:
        if not cap.grab():
            emit({"type": "error", "message": "Stream RTSP terputus di detector"})
            break
        now = time.monotonic()
        if now - last_infer_at < min_interval:
            time.sleep(0.005)
            continue
        ret, frame = cap.retrieve()
        if not ret or frame is None:
            time.sleep(0.02)
            continue
        last_infer_at = now
        process_frame(frame, session, input_name, in_h, in_w, conf_thresh, tracker, orientation, line_pos, fps_state, face_cascade, ignore_bottom_ratio, face_capture_enabled)

    cap.release()


if __name__ == "__main__":
    run()
