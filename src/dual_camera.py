import cv2
import numpy as np
import time
import threading
from collections import defaultdict, deque
import RPi.GPIO as GPIO
import tflite_runtime.interpreter as tflite
import subprocess
import re

# ================== KONFIG ==================
MODEL_PATH = "best_int8.tflite"

CAM0_DEV = "/dev/video0"
CAM1_DEV = "/dev/video2"

# Kamera capture settings
CAP_WIDTH = 640
CAP_HEIGHT = 480
CAP_FPS = 30
CAP_FOURCC = "MJPG"
CAP_BUFFERSIZE = 1

# Detection settings
IOU_THRES = 0.45

# Display
ENABLE_DISPLAY = True
DISPLAY_EVERY_N_FRAMES = 1        # naikkan 2/3/4 kalau VNC patah-patah
PRINT_STATS_EVERY_SEC = 1.0       # terminal stats 1x/detik (optional)

# Buzzer
BUZZER_PIN = 16
BUZZER_ACTIVE_HIGH = True
BUZZER_MIN_ON_SEC = 0.30
BUZZER_CLEAR_SEC = 0.50

# Temporal smoothing (per camera)
WINDOW_SEC = 0.8
MIN_HITS_IN_WINDOW = 1
VIOLATION_HOLD_SEC = 1.00

# Small object tracking
SMALL_OBJ_MEMORY_FRAMES = 5
SMALL_OBJ_MIN_HITS = 2

CLASS_NAMES = [
    'Fall-Detected', 'Gloves', 'Goggles', 'Hardhat', 'Ladder', 'Mask',
    'NO-Gloves', 'NO-Goggles', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest',
    'Person', 'Safety Cone', 'Safety Vest'
]

NO_CLASSES = {'NO-Hardhat', 'NO-Safety Vest', 'NO-Mask', 'NO-Gloves', 'NO-Goggles'}
IGNORE_CLASSES = {'Fall-Detected', 'Ladder', 'Safety Cone'}
SMALL_OBJECT_CLASSES = {'Goggles', 'Gloves', 'Mask', 'NO-Gloves', 'NO-Goggles', 'NO-Mask'}


# ================== UTILS ==================
def class_threshold(name: str) -> float:
    if name in SMALL_OBJECT_CLASSES:
        return 0.01
    if name in {'NO-Hardhat', 'NO-Safety Vest'}:
        return 0.18
    if name in {'Hardhat', 'Safety Vest'}:
        return 0.22
    if name == 'Person':
        return 0.10
    return 0.15


class SmallObjectTracker:
    def __init__(self, memory_frames=5, min_hits=2):
        self.memory_frames = memory_frames
        self.min_hits = min_hits
        self.history = defaultdict(lambda: deque(maxlen=memory_frames))

    def update(self, detected_classes):
        for cls_name in SMALL_OBJECT_CLASSES:
            self.history[cls_name].append(cls_name in detected_classes)

    def is_present(self, cls_name):
        if cls_name not in SMALL_OBJECT_CLASSES:
            return False
        hist = self.history[cls_name]
        if len(hist) < self.memory_frames:
            return False
        return sum(hist) >= self.min_hits

    def get_stable_detections(self):
        return {c for c in SMALL_OBJECT_CLASSES if self.is_present(c)}


def buzzer_off_level():
    return GPIO.LOW if BUZZER_ACTIVE_HIGH else GPIO.HIGH

def buzzer_on_level():
    return GPIO.HIGH if BUZZER_ACTIVE_HIGH else GPIO.LOW

def init_buzzer():
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(BUZZER_PIN, GPIO.OUT, initial=buzzer_off_level())

def buzzer_on():
    GPIO.output(BUZZER_PIN, buzzer_on_level())

def buzzer_off():
    GPIO.output(BUZZER_PIN, buzzer_off_level())


def get_cpu_temp_c():
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"]).decode("utf-8", errors="ignore")
        m = re.search(r"temp=([0-9.]+)", out)
        if m:
            return float(m.group(1))
    except Exception:
        pass
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            return float(f.read().strip()) / 1000.0
    except Exception:
        return None


# ================== MODEL ==================
def init_interpreter():
    itp = tflite.Interpreter(model_path=MODEL_PATH, num_threads=4)
    itp.allocate_tensors()
    in_det = itp.get_input_details()
    out_det = itp.get_output_details()

    in_h = int(in_det[0]["shape"][1])
    in_w = int(in_det[0]["shape"][2])
    in_dtype = in_det[0]["dtype"]

    out_q = out_det[0].get("quantization", (1.0, 0))
    return itp, in_det, out_det, in_w, in_h, in_dtype, out_q


def letterbox_image(image_rgb, new_w, new_h):
    h, w, _ = image_rgb.shape
    scale = min(new_w / w, new_h / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((new_h, new_w, 3), dtype=resized.dtype)
    pad_x = (new_w - nw) // 2
    pad_y = (new_h - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw, :] = resized
    return canvas, scale, pad_x, pad_y


def ensure_preds_shape(preds):
    if preds.ndim == 3:
        preds = preds[0]
    if preds.shape[0] == 18 and preds.shape[1] == 8400:
        preds = preds.transpose(1, 0)
    elif preds.shape[0] == 8400 and preds.shape[1] == 18:
        pass
    else:
        if preds.shape[0] < preds.shape[1]:
            preds = preds.transpose(1, 0)
    return preds


def decode_with_per_class_threshold(preds, in_w, in_h, scale, pad_x, pad_y, orig_w, orig_h):
    if preds.size == 0:
        return [], [], []

    cls_scores = preds[:, 4:]
    cls_id = np.argmax(cls_scores, axis=1)
    conf = cls_scores[np.arange(cls_scores.shape[0]), cls_id].astype(np.float32)

    keep_mask = np.zeros_like(conf, dtype=bool)
    for i in range(conf.shape[0]):
        name = CLASS_NAMES[int(cls_id[i])]
        if conf[i] >= class_threshold(name):
            keep_mask[i] = True

    if not np.any(keep_mask):
        return [], [], []

    preds = preds[keep_mask]
    cls_id = cls_id[keep_mask]
    conf = conf[keep_mask]

    xywh = preds[:, :4].astype(np.float32)
    x = xywh[:, 0] * in_w
    y = xywh[:, 1] * in_h
    w = xywh[:, 2] * in_w
    h = xywh[:, 3] * in_h

    x1 = x - w / 2
    y1 = y - h / 2
    x2 = x + w / 2
    y2 = y + h / 2

    x1 = (x1 - pad_x) / scale
    y1 = (y1 - pad_y) / scale
    x2 = (x2 - pad_x) / scale
    y2 = (y2 - pad_y) / scale

    x1 = np.clip(x1, 0, orig_w - 1).astype(int)
    y1 = np.clip(y1, 0, orig_h - 1).astype(int)
    x2 = np.clip(x2, 0, orig_w - 1).astype(int)
    y2 = np.clip(y2, 0, orig_h - 1).astype(int)

    boxes_xywh = np.stack([x1, y1, (x2 - x1), (y2 - y1)], axis=1).tolist()

    idxs = cv2.dnn.NMSBoxes(
        boxes_xywh,
        conf.tolist(),
        score_threshold=0.0,
        nms_threshold=IOU_THRES
    )
    if idxs is None or len(idxs) == 0:
        return [], [], []

    idxs = idxs.flatten()
    final_boxes = [(int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i])) for i in idxs]
    final_confs = [float(conf[i]) for i in idxs]
    final_cls = [int(cls_id[i]) for i in idxs]
    return final_boxes, final_confs, final_cls


# ================== THREADED CAPTURE ==================
class FrameGrabber(threading.Thread):
    def __init__(self, dev_path: str, name: str):
        super().__init__(daemon=True)
        self.dev_path = dev_path
        self.name = name
        self.cap = None
        self.lock = threading.Lock()
        self.latest = None
        self.latest_ts = 0.0
        self.running = False

    def open(self):
        cap = cv2.VideoCapture(self.dev_path, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAP_FPS)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, CAP_BUFFERSIZE)
        except Exception:
            pass
        if CAP_FOURCC:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAP_FOURCC))
            except Exception:
                pass

        if not cap.isOpened():
            raise RuntimeError(f"[FATAL] Cannot open {self.name} at {self.dev_path}")

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(f"[FATAL] Cannot read first frame from {self.name} at {self.dev_path}")

        self.cap = cap
        with self.lock:
            self.latest = frame
            self.latest_ts = time.time()

    def run(self):
        self.running = True
        while self.running:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self.lock:
                    self.latest = frame
                    self.latest_ts = time.time()
            else:
                time.sleep(0.005)

    def get_latest(self):
        with self.lock:
            if self.latest is None:
                return None, 0.0
            return self.latest.copy(), self.latest_ts

    def stop(self):
        self.running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


# ================== PER-CAM STATE ==================
def make_cam_state(label: str):
    return {
        "label": label,
        "tracker": SmallObjectTracker(SMALL_OBJ_MEMORY_FRAMES, SMALL_OBJ_MIN_HITS),

        "last_boxes": [],
        "last_confs": [],
        "last_cls": [],

        "violation_hits_ts": [],
        "violation_latch_until": 0.0,

        # perf
        "infer_calls": 0,
        "infer_sum_s": 0.0,
        "post_calls": 0,
        "post_sum_s": 0.0,
        "lat_calls": 0,
        "lat_sum_ms": 0.0,
        "lat_min_ms": float("inf"),
        "lat_max_ms": 0.0,
    }


def update_smoothing(st, now):
    st["violation_hits_ts"] = [t for t in st["violation_hits_ts"] if (now - t) <= WINDOW_SEC]
    valid = (len(st["violation_hits_ts"]) >= MIN_HITS_IN_WINDOW)
    if valid:
        st["violation_latch_until"] = max(st["violation_latch_until"], now + VIOLATION_HOLD_SEC)
    return (now <= st["violation_latch_until"])


def run_inference_on_frame(frame_bgr, now, st, itp, in_det, out_det, in_w, in_h, out_q):
    orig_h, orig_w = frame_bgr.shape[:2]

    t0 = time.time()
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_lb, scale, pad_x, pad_y = letterbox_image(img_rgb, in_w, in_h)

    # INT8 input
    inp = img_lb.astype(np.uint8)
    inp = np.expand_dims(inp, axis=0)

    itp.set_tensor(in_det[0]["index"], inp)
    itp.invoke()

    out_qscale, out_qzero = out_q
    out_u8 = itp.get_tensor(out_det[0]["index"])
    out_f32 = (out_u8.astype(np.float32) - float(out_qzero)) * float(out_qscale)

    infer_dt = time.time() - t0
    st["infer_sum_s"] += infer_dt
    st["infer_calls"] += 1

    t1 = time.time()
    preds = ensure_preds_shape(out_f32)
    boxes, confs, cls_ids = decode_with_per_class_threshold(
        preds, in_w, in_h, scale, pad_x, pad_y, orig_w, orig_h
    )

    detected_this_frame = set()
    final_boxes, final_confs, final_cls = [], [], []

    for b, c, cid in zip(boxes, confs, cls_ids):
        name = CLASS_NAMES[cid]
        if name in IGNORE_CLASSES:
            continue
        final_boxes.append(b)
        final_confs.append(c)
        final_cls.append(cid)
        detected_this_frame.add(name)

        if name in NO_CLASSES and name not in SMALL_OBJECT_CLASSES:
            st["violation_hits_ts"].append(now)

    st["last_boxes"], st["last_confs"], st["last_cls"] = final_boxes, final_confs, final_cls

    st["tracker"].update(detected_this_frame)
    stable_small = st["tracker"].get_stable_detections()

    for cls_name in stable_small:
        if cls_name in NO_CLASSES:
            st["violation_hits_ts"].append(now)

    post_dt = time.time() - t1
    st["post_sum_s"] += post_dt
    st["post_calls"] += 1

    lat_ms = (infer_dt + post_dt) * 1000.0
    st["lat_sum_ms"] += lat_ms
    st["lat_calls"] += 1
    st["lat_min_ms"] = min(st["lat_min_ms"], lat_ms)
    st["lat_max_ms"] = max(st["lat_max_ms"], lat_ms)

    return stable_small


def draw_minimal(frame_bgr, st, stable_small, violation_active):
    """
    Minimal overlay:
    - bbox + label (warna hijau/merah)
    - teks: FPS, Status, Violation (akan ditambah di panel global)
    """
    out = frame_bgr.copy()

    # Draw boxes + class name
    for (x1, y1, x2, y2), score, cid in zip(st["last_boxes"], st["last_confs"], st["last_cls"]):
        name = CLASS_NAMES[cid]
        if name in IGNORE_CLASSES:
            continue

        color = (0, 255, 0)
        if name in NO_CLASSES:
            color = (0, 0, 255)

        label = f"{name} {score:.2f}"

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, label, (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return out


def split_screen(left_bgr, right_bgr):
    h = min(left_bgr.shape[0], right_bgr.shape[0])
    if left_bgr.shape[0] != h:
        left_bgr = cv2.resize(left_bgr, (int(left_bgr.shape[1] * (h / left_bgr.shape[0])), h))
    if right_bgr.shape[0] != h:
        right_bgr = cv2.resize(right_bgr, (int(right_bgr.shape[1] * (h / right_bgr.shape[0])), h))
    return np.hstack([left_bgr, right_bgr])


# ================== MAIN ==================
def run():
    print("[INFO] Init buzzer + dual cam (threaded capture + alternate inference) [MINIMAL OVERLAY]...")
    init_buzzer()
    for _ in range(2):
        buzzer_on(); time.sleep(0.15)
        buzzer_off(); time.sleep(0.15)

    itp0, in0, out0, in_w, in_h, in_dtype, out_q0 = init_interpreter()
    itp1, in1, out1, in_w1, in_h1, in_dtype1, out_q1 = init_interpreter()

    print(f"[INFO] Model: {MODEL_PATH} | Input: {in_w}x{in_h} dtype={in_dtype}")
    print(f"[INFO] CAM0={CAM0_DEV} | CAM1={CAM1_DEV} | CAP={CAP_WIDTH}x{CAP_HEIGHT}@{CAP_FPS} FOURCC={CAP_FOURCC}")
    print("[INFO] Alternate inference: ON (infer 1 cam per loop)")

    g0 = FrameGrabber(CAM0_DEV, "CAM0")
    g1 = FrameGrabber(CAM1_DEV, "CAM1")
    g0.open(); g1.open()
    g0.start(); g1.start()
    print("[INFO] Both camera threads running.")

    st0 = make_cam_state("CAM0")
    st1 = make_cam_state("CAM1")

    buzzer_active = False
    buzzer_on_since = 0.0
    last_safe_since = time.time()

    t_start = time.time()
    loops_total = 0

    last_print_t = time.time()
    last_print_loops = 0

    last_temp_t = 0.0
    cpu_temp = None
    cpu_temp_max = None

    stable0 = set()
    stable1 = set()

    toggle = 0

    try:
        while True:
            now = time.time()
            loops_total += 1

            f0, _ = g0.get_latest()
            f1, _ = g1.get_latest()
            if f0 is None or f1 is None:
                time.sleep(0.001)
                continue

            # alternate inference
            if toggle == 0:
                stable0 = run_inference_on_frame(f0, now, st0, itp0, in0, out0, in_w, in_h, out_q0)
            else:
                stable1 = run_inference_on_frame(f1, now, st1, itp1, in1, out1, in_w, in_h, out_q1)
            toggle ^= 1

            # smoothing
            viol0 = update_smoothing(st0, now)
            viol1 = update_smoothing(st1, now)
            any_violation = (viol0 or viol1)

            # buzzer global
            if any_violation:
                last_safe_since = now
                if not buzzer_active:
                    buzzer_on()
                    buzzer_active = True
                    buzzer_on_since = now
            else:
                if buzzer_active:
                    safe_dur = now - last_safe_since
                    on_dur = now - buzzer_on_since
                    if safe_dur >= BUZZER_CLEAR_SEC and on_dur >= BUZZER_MIN_ON_SEC:
                        buzzer_off()
                        buzzer_active = False

            # display minimal
            do_show = ENABLE_DISPLAY and (loops_total % max(1, DISPLAY_EVERY_N_FRAMES) == 0)
            if do_show:
                a0 = draw_minimal(f0, st0, stable0, viol0)
                a1 = draw_minimal(f1, st1, stable1, viol1)
                panel = split_screen(a0, a1)

                # === HANYA 3 TEKS DI PANEL: FPS, STATUS, VIOLATION ===
                elapsed = now - t_start
                fps_avg = loops_total / elapsed if elapsed > 0 else 0.0

                status = "VIOLATION" if any_violation else "SAFE"
                viol_set = set()
                # tampilkan ringkas violation dari dua cam berdasarkan latch (hits)
                # (untuk hemat, kita pakai NO_CLASSES yang sedang aktif dari last detections)
                for cid in st0["last_cls"]:
                    n = CLASS_NAMES[cid]
                    if n in NO_CLASSES:
                        viol_set.add(n)
                for cid in st1["last_cls"]:
                    n = CLASS_NAMES[cid]
                    if n in NO_CLASSES:
                        viol_set.add(n)

                viol_text = " | ".join(sorted(viol_set)) if viol_set else "-"

                cv2.putText(panel, f"FPS: {fps_avg:.2f}", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(panel, f"Status: {status}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(panel, f"Violation: {viol_text}", (10, 76),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cv2.imshow("PPE Dual Camera (INT8) - Minimal Overlay", panel)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

            # CPU temp max 1x/detik (buat summary terminal)
            t_now = time.time()
            if (t_now - last_temp_t) >= 1.0:
                cpu_temp = get_cpu_temp_c()
                last_temp_t = t_now
                if cpu_temp is not None:
                    cpu_temp_max = cpu_temp if cpu_temp_max is None else max(cpu_temp_max, cpu_temp)

            # terminal stats (optional, 1x/detik)
            if PRINT_STATS_EVERY_SEC and (t_now - last_print_t) >= PRINT_STATS_EVERY_SEC:
                sec = t_now - t_start
                fps_avg = loops_total / sec if sec > 0 else 0.0
                fps_win = (loops_total - last_print_loops) / (t_now - last_print_t + 1e-9)
                temp_txt = f"{cpu_temp:.1f}C" if cpu_temp is not None else "N/A"
                print(f"[STAT] loop_fps_avg={fps_avg:.2f} | loop_fps_win={fps_win:.2f} | cpu_temp={temp_txt} | buzzer={'ON' if buzzer_active else 'OFF'}")
                last_print_t = t_now
                last_print_loops = loops_total

    finally:
        g0.stop(); g1.stop()
        if ENABLE_DISPLAY:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

        buzzer_off()
        GPIO.cleanup()

        # ===== FINAL SUMMARY =====
        t_end = time.time()
        total_s = max(1e-9, (t_end - t_start))
        loop_fps = loops_total / total_s

        def summary(st):
            infer_ms = (st["infer_sum_s"] / st["infer_calls"] * 1000.0) if st["infer_calls"] else 0.0
            post_ms = (st["post_sum_s"] / st["post_calls"] * 1000.0) if st["post_calls"] else 0.0
            lat_avg = (st["lat_sum_ms"] / st["lat_calls"]) if st["lat_calls"] else 0.0
            lat_min = st["lat_min_ms"] if st["lat_min_ms"] != float("inf") else 0.0
            lat_max = st["lat_max_ms"]
            return infer_ms, post_ms, lat_avg, lat_min, lat_max, st["infer_calls"]

        i0, p0, l0, l0min, l0max, n0 = summary(st0)
        i1, p1, l1, l1min, l1max, n1 = summary(st1)

        print("\n========== RUN SUMMARY (MINIMAL OVERLAY) ==========")
        print(f"Total time       : {total_s:.2f} s")
        print(f"Total loops      : {loops_total}")
        print(f"Avg loop FPS     : {loop_fps:.2f}")

        print("\n-- CAM0 (/dev/video0) --")
        print(f"Infer calls      : {n0}")
        print(f"Infer avg time   : {i0:.1f} ms")
        print(f"Postproc avg time: {p0:.1f} ms")
        print(f"Latency avg      : {l0:.1f} ms (infer+post)")
        print(f"Latency min/max  : {l0min:.1f} / {l0max:.1f} ms")

        print("\n-- CAM1 (/dev/video2) --")
        print(f"Infer calls      : {n1}")
        print(f"Infer avg time   : {i1:.1f} ms")
        print(f"Postproc avg time: {p1:.1f} ms")
        print(f"Latency avg      : {l1:.1f} ms (infer+post)")
        print(f"Latency min/max  : {l1min:.1f} / {l1max:.1f} ms")

        if cpu_temp_max is not None:
            print(f"\nCPU Temp max     : {cpu_temp_max:.1f} °C")
        else:
            print("\nCPU Temp max     : N/A")
        print("===============================================\n")
        print("[INFO] Done.")


if __name__ == "__main__":
    run()
