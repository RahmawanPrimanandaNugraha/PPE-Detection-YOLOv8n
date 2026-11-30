import cv2
import numpy as np
import time
from collections import deque
import RPi.GPIO as GPIO
import tflite_runtime.interpreter as tflite
import subprocess
import re
from pathlib import Path

# ================== KONFIGURASI ==================
MODEL_PATH = str(Path(__file__).resolve().parents[1] / "models" / "best_int8.tflite")
CAM_INDEX = 0

# Detection parameters
IOU_THRES = 0.45
SKIP_FRAMES = 1

# Display settings
ENABLE_DISPLAY = True
DISPLAY_EVERY_N_FRAMES = 1
PRINT_FPS_EVERY_SEC = 1.0

# Buzzer
BUZZER_PIN = 16
BUZZER_ACTIVE_HIGH = True

# Temporal smoothing untuk stabilitas
WINDOW_SEC = 0.8
MIN_HITS_IN_WINDOW = 1

VIOLATION_HOLD_SEC = 1.00
BUZZER_MIN_ON_SEC = 0.30
BUZZER_CLEAR_SEC = 0.50

# Class definitions
CLASS_NAMES = [
    'Fall-Detected', 'Gloves', 'Goggles', 'Hardhat', 'Ladder', 'Mask',
    'NO-Gloves', 'NO-Goggles', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest',
    'Person', 'Safety Cone', 'Safety Vest'
]

NO_CLASSES = {'NO-Hardhat', 'NO-Safety Vest', 'NO-Mask', 'NO-Gloves', 'NO-Goggles'}
POSITIVE_CLASSES = {'Hardhat', 'Safety Vest', 'Mask', 'Gloves', 'Goggles'}
IGNORE_CLASSES = {'Fall-Detected', 'Ladder', 'Safety Cone'}

# CRITICAL: Objek kecil butuh threshold SANGAT RENDAH
SMALL_OBJECTS = {'Mask', 'Goggles', 'Gloves', 'NO-Mask', 'NO-Goggles', 'NO-Gloves'}


def class_threshold(name: str) -> float:
    """
    Threshold confidence per kelas.
    PENTING: Objek kecil pakai threshold SANGAT RENDAH karena model struggle detect mereka.
    """
    # Objek kecil: threshold SANGAT rendah (model sering miss)
    if name in {'Mask', 'Goggles', 'Gloves'}:
        return 0.08  # Naik dari 0.01 (tapi masih rendah)

    # NO-Objects kecil: agak lebih tinggi (false positive bahaya)
    if name in {'NO-Mask', 'NO-Goggles', 'NO-Gloves'}:
        return 0.12  # Naik dari 0.01

    # NO-Objects besar
    if name in {'NO-Hardhat', 'NO-Safety Vest'}:
        return 0.25  # Naik dari 0.18

    # Positive objects besar
    if name in {'Hardhat', 'Safety Vest'}:
        return 0.30  # Naik dari 0.22

    if name == 'Person':
        return 0.15  # Naik dari 0.10

    return 0.20


def compute_iou(box1, box2):
    """Compute IoU between two boxes (x1,y1,x2,y2)"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)

    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)

    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area > 0 else 0


def infer_missing_ppe(detections):
    """
    Logic-based inference: jika ada Person tapi tidak ada PPE positif,
    maka inject NO-PPE detection.

    Args:
        detections: list of (box, conf, cls_id, cls_name)

    Returns:
        detections dengan tambahan synthetic NO-* objects
    """
    detected_classes = {d[3] for d in detections}

    # Cek apakah ada Person
    has_person = 'Person' in detected_classes

    if not has_person:
        return detections  # Tidak ada orang, skip logic

    # Ambil person box terbesar (asumsi: orang paling dekat)
    person_boxes = [d[0] for d in detections if d[3] == 'Person']
    if not person_boxes:
        return detections

    # Pilih person box dengan area terbesar
    person_box = max(person_boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
    x1_p, y1_p, x2_p, y2_p = person_box

    # Estimasi region kepala (upper 25% dari person box)
    head_height = int((y2_p - y1_p) * 0.25)
    head_box = (x1_p, y1_p, x2_p, y1_p + head_height)

    # Estimasi region tangan (middle 40-60% dari person box, sisi kiri/kanan)
    hand_y_start = int(y1_p + (y2_p - y1_p) * 0.4)
    hand_y_end = int(y1_p + (y2_p - y1_p) * 0.6)
    hand_width = int((x2_p - x1_p) * 0.15)
    left_hand_box = (x1_p - hand_width, hand_y_start, x1_p + hand_width, hand_y_end)
    right_hand_box = (x2_p - hand_width, hand_y_start, x2_p + hand_width, hand_y_end)

    synthetic_detections = []

    # === CHECK HARDHAT ===
    has_hardhat = 'Hardhat' in detected_classes
    has_no_hardhat = 'NO-Hardhat' in detected_classes

    if not has_hardhat and not has_no_hardhat:
        # Inject NO-Hardhat di area kepala
        synthetic_detections.append((
            head_box,
            0.50,  # Synthetic confidence
            CLASS_NAMES.index('NO-Hardhat'),
            'NO-Hardhat'
        ))

    # === CHECK MASK ===
    has_mask = 'Mask' in detected_classes
    has_no_mask = 'NO-Mask' in detected_classes

    # Cek apakah ada mask/no-mask detection di area kepala
    mask_in_head = any(
        compute_iou(d[0], head_box) > 0.1
        for d in detections
        if d[3] in {'Mask', 'NO-Mask'}
    )

    if not has_mask and not has_no_mask and not mask_in_head:
        # Inject NO-Mask di area wajah (bawah kepala)
        face_box = (x1_p, y1_p + head_height//2, x2_p, y1_p + head_height)
        synthetic_detections.append((
            face_box,
            0.50,
            CLASS_NAMES.index('NO-Mask'),
            'NO-Mask'
        ))

    # === CHECK GOGGLES ===
    has_goggles = 'Goggles' in detected_classes
    has_no_goggles = 'NO-Goggles' in detected_classes

    goggles_in_head = any(
        compute_iou(d[0], head_box) > 0.1
        for d in detections
        if d[3] in {'Goggles', 'NO-Goggles'}
    )

    if not has_goggles and not has_no_goggles and not goggles_in_head:
        # Inject NO-Goggles di area mata (upper face)
        eye_box = (x1_p, y1_p + head_height//3, x2_p, y1_p + int(head_height*0.7))
        synthetic_detections.append((
            eye_box,
            0.50,
            CLASS_NAMES.index('NO-Goggles'),
            'NO-Goggles'
        ))

    # === CHECK GLOVES ===
    has_gloves = 'Gloves' in detected_classes
    has_no_gloves = 'NO-Gloves' in detected_classes

    gloves_detected = any(
        compute_iou(d[0], left_hand_box) > 0.05 or
        compute_iou(d[0], right_hand_box) > 0.05
        for d in detections
        if d[3] in {'Gloves', 'NO-Gloves'}
    )

    if not has_gloves and not has_no_gloves and not gloves_detected:
        # Inject NO-Gloves di kedua tangan
        synthetic_detections.append((
            left_hand_box,
            0.50,
            CLASS_NAMES.index('NO-Gloves'),
            'NO-Gloves'
        ))
        synthetic_detections.append((
            right_hand_box,
            0.50,
            CLASS_NAMES.index('NO-Gloves'),
            'NO-Gloves'
        ))

    # === CHECK SAFETY VEST ===
    has_vest = 'Safety Vest' in detected_classes
    has_no_vest = 'NO-Safety Vest' in detected_classes

    if not has_vest and not has_no_vest:
        # Inject NO-Safety Vest di torso (middle person box)
        torso_y_start = y1_p + head_heigh
        torso_y_end = int(y1_p + (y2_p - y1_p) * 0.7)
        torso_box = (x1_p, torso_y_start, x2_p, torso_y_end)

        synthetic_detections.append((
            torso_box,
            0.50,
            CLASS_NAMES.index('NO-Safety Vest'),
            'NO-Safety Vest'
        ))

    return detections + synthetic_detections


# ================== BUZZER ==================
def init_buzzer():
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)
    level = GPIO.LOW if BUZZER_ACTIVE_HIGH else GPIO.HIGH
    GPIO.setup(BUZZER_PIN, GPIO.OUT, initial=level)

def buzzer_on():
    GPIO.output(BUZZER_PIN, GPIO.HIGH if BUZZER_ACTIVE_HIGH else GPIO.LOW)

def buzzer_off():
    GPIO.output(BUZZER_PIN, GPIO.LOW if BUZZER_ACTIVE_HIGH else GPIO.HIGH)


# ================== CPU TEMPERATURE ==================
def get_cpu_temp():
    """Return CPU temp dalam Celsius, atau None jika gagal"""
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"],
                                     stderr=subprocess.DEVNULL).decode()
        match = re.search(r"temp=([0-9.]+)", out)
        if match:
            return float(match.group(1))
    except:
        pass

    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return float(f.read().strip()) / 1000.0
    except:
        return None


# ================== MODEL INFERENCE ==================
def init_interpreter():
    """Initialize TFLite interpreter"""
    interpreter = tflite.Interpreter(model_path=MODEL_PATH, num_threads=4)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_shape = input_details['shape']
    return (interpreter, input_details, output_details,
            int(input_shape[2]), int(input_shape[1]))


def letterbox_image(img_rgb, target_w, target_h):
    """Resize dengan aspect ratio preserved (letterbox)"""
    h, w = img_rgb.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)

    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    return canvas, scale, pad_x, pad_y


def normalize_output_shape(preds):
    """Normalisasi output shape menjadi (num_detections, num_features)"""
    if preds.ndim == 3:
        preds = preds[0]

    # Jika transpose diperlukan
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T

    return preds


def decode_predictions(preds, input_w, input_h, scale, pad_x, pad_y, orig_w, orig_h):
    """Decode YOLO predictions dengan per-class threshold"""
    if preds.size == 0:
        return []

    # Extract class predictions
    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confidences = cls_scores[np.arange(len(cls_ids)), cls_ids]

    # Filter by per-class threshold
    keep = np.array([confidences[i] >= class_threshold(CLASS_NAMES[cls_ids[i]])
                     for i in range(len(cls_ids))])

    if not keep.any():
        return []

    preds = preds[keep]
    cls_ids = cls_ids[keep]
    confidences = confidences[keep]

    # Decode bounding boxes (cx, cy, w, h) → (x1, y1, x2, y2)
    boxes = preds[:, :4]
    cx = boxes[:, 0] * input_w
    cy = boxes[:, 1] * input_h
    w = boxes[:, 2] * input_w
    h = boxes[:, 3] * input_h

    x1 = (cx - w/2 - pad_x) / scale
    y1 = (cy - h/2 - pad_y) / scale
    x2 = (cx + w/2 - pad_x) / scale
    y2 = (cy + h/2 - pad_y) / scale

    # Clip to image boundaries
    x1 = np.clip(x1, 0, orig_w).astype(int)
    y1 = np.clip(y1, 0, orig_h).astype(int)
    x2 = np.clip(x2, 0, orig_w).astype(int)
    y2 = np.clip(y2, 0, orig_h).astype(int)

    # NMS
    boxes_xywh = np.column_stack([x1, y1, x2-x1, y2-y1])
    indices = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), confidences.tolist(),
                               0.0, IOU_THRES)

    if len(indices) == 0:
        return []

    indices = indices.flatten()

    # Return as list of (box, conf, cls_id, cls_name)
    detections = []
    for i in indices:
        box = (int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]))
        conf = float(confidences[i])
        cls_id = int(cls_ids[i])
        cls_name = CLASS_NAMES[cls_id]

        # Filter ignored classes
        if cls_name not in IGNORE_CLASSES:
            detections.append((box, conf, cls_id, cls_name))

    return detections


# ================== MAIN LOOP ==================
def run():
    print("[INFO] Initializing...")
    init_buzzer()

    # Startup beep
    for _ in range(2):
        buzzer_on()
        time.sleep(0.15)
        buzzer_off()
        time.sleep(0.15)

    # Load model
    interpreter, input_det, output_det, input_w, input_h = init_interpreter()
    out_scale, out_zero = output_det.get("quantization", (1.0, 0))

    print(f"[INFO] Model: {MODEL_PATH}")
    print(f"[INFO] Input: {input_w}x{input_h}, Output quant: scale={out_scale}, zero={out_zero}")
    print(f"[INFO] Using LOGIC-BASED inference (no tracker)")
    print(f"[INFO] Threshold boost for small objects: Mask/Goggles/Gloves")

    # Initialize camera
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        cap.release()
        buzzer_off()
        GPIO.cleanup()
        raise RuntimeError(f"[FATAL] Tidak dapat membuka kamera dengan index {CAM_INDEX}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except:
        pass

    # State variables
    last_detections = []
    violation_timestamps = []
    violation_latch_until = 0.0
    buzzer_active = False
    buzzer_on_since = 0.0
    last_safe_time = time.time()

    # Statistics
    stats = {
        'start_time': time.time(),
        'frames_total': 0,
        'infer_count': 0,
        'infer_time': 0.0,
        'post_time': 0.0,
        'display_time': 0.0,
        'latencies': [],
        'cpu_temps': [],
        'last_print_time': time.time(),
        'last_print_frames': 0,
        'last_temp_read': 0.0
    }

    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            now = time.time()
            stats['frames_total'] += 1
            orig_h, orig_w = frame.shape[:2]

            # Determine if we should run inference
            do_infer = (frame_count % (SKIP_FRAMES + 1) == 0)
            frame_count += 1

            # ===== INFERENCE =====
            if do_infer:
                t_infer_start = time.time()

                # Preprocess
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_input, scale, pad_x, pad_y = letterbox_image(
                    img_rgb, input_w, input_h
                )
                img_input = np.expand_dims(img_input, axis=0)

                # Model ini dikonfigurasi dengan input UINT8.
                # Input tidak dinormalisasi ke rentang 0-1 pada tahap inferensi.
                interpreter.set_tensor(input_det['index'], img_input)
                interpreter.invoke()

                # Dequantize output TFLite
                output_quant = interpreter.get_tensor(output_det['index'])
                output_float = (
                    output_quant.astype(np.float32) - out_zero
                ) * out_scale

                infer_time = time.time() - t_infer_star

                # Postprocess
                t_post_start = time.time()
                preds = normalize_output_shape(output_float)
                detections = decode_predictions(
                    preds, input_w, input_h, scale, pad_x, pad_y, orig_w, orig_h
                )

                # LOGIC-BASED INFERENCE: inject missing NO-* objects
                detections = infer_missing_ppe(detections)

                # Record violations hanya pada frame yang menjalankan inferensi
                for _, _, _, cls_name in detections:
                    if cls_name in NO_CLASSES:
                        violation_timestamps.append(now)

                last_detections = detections
                post_time = time.time() - t_post_star

                # Update statistics hanya ketika inferensi dijalankan
                stats['infer_count'] += 1
                stats['infer_time'] += infer_time
                stats['post_time'] += post_time
                stats['latencies'].append((infer_time + post_time) * 1000)

            # ===== TEMPORAL SMOOTHING =====
            violation_timestamps = [t for t in violation_timestamps if (now - t) <= WINDOW_SEC]
            violation_detected = len(violation_timestamps) >= MIN_HITS_IN_WINDOW

            if violation_detected:
                violation_latch_until = max(violation_latch_until, now + VIOLATION_HOLD_SEC)

            violation_active = (now <= violation_latch_until)

            # ===== BUZZER CONTROL =====
            if violation_active:
                last_safe_time = now
                if not buzzer_active:
                    buzzer_on()
                    buzzer_active = True
                    buzzer_on_since = now
            else:
                if buzzer_active:
                    safe_duration = now - last_safe_time
                    on_duration = now - buzzer_on_since
                    if safe_duration >= BUZZER_CLEAR_SEC and on_duration >= BUZZER_MIN_ON_SEC:
                        buzzer_off()
                        buzzer_active = False

            # ===== DISPLAY =====
            if ENABLE_DISPLAY and (stats['frames_total'] % DISPLAY_EVERY_N_FRAMES == 0):
                t_disp_start = time.time()

                active_violations = set()

                # Draw detections
                for (x1, y1, x2, y2), conf, cls_id, cls_name in last_detections:
                    # Color coding
                    if cls_name in NO_CLASSES:
                        color = (0, 0, 255)  # Red for violations
                        active_violations.add(cls_name)
                    elif cls_name in POSITIVE_CLASSES:
                        color = (0, 255, 0)  # Green for PPE
                    else:
                        color = (255, 255, 0)  # Yellow for Person/others

                    # Label dengan marker untuk synthetic detections
                    label = f"{cls_name} {conf:.2f}"
                    if conf == 0.50:  # Synthetic detection
                        label += " [INFERRED]"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, max(15, y1-5)),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

                # Draw info overlay
                elapsed = now - stats['start_time']
                fps = stats['frames_total'] / elapsed if elapsed > 0 else 0

                status = "VIOLATION" if violation_active else "SAFE"
                violations_str = " | ".join(sorted(active_violations)) if active_violations else "-"

                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 22),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(frame, f"Status: {status}", (10, 48),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Violations: {violations_str}", (10, 74),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cv2.imshow("PPE Detection", frame)

                stats['display_time'] += time.time() - t_disp_star

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # ===== PERIODIC STATS PRINT =====
            if now - stats['last_print_time'] >= PRINT_FPS_EVERY_SEC:
                # Read CPU temp
                if now - stats['last_temp_read'] >= 1.0:
                    temp = get_cpu_temp()
                    if temp:
                        stats['cpu_temps'].append(temp)
                    stats['last_temp_read'] = now

                # Calculate stats
                elapsed = now - stats['start_time']
                fps_avg = stats['frames_total'] / elapsed
                window_frames = stats['frames_total'] - stats['last_print_frames']
                window_time = now - stats['last_print_time']
                fps_window = window_frames / window_time

                infer_ms = (stats['infer_time'] / stats['infer_count'] * 1000) if stats['infer_count'] > 0 else 0
                post_ms = (stats['post_time'] / stats['infer_count'] * 1000) if stats['infer_count'] > 0 else 0

                if stats['latencies']:
                    lat_avg = np.mean(stats['latencies'])
                    lat_min = np.min(stats['latencies'])
                    lat_max = np.max(stats['latencies'])
                else:
                    lat_avg = lat_min = lat_max = 0

                temp_str = f"{stats['cpu_temps'][-1]:.1f}C" if stats['cpu_temps'] else "N/A"

                print(f"[STAT] fps_avg={fps_avg:.2f} | fps_window={fps_window:.2f} | "
                      f"infer={infer_ms:.1f}ms | post={post_ms:.1f}ms | "
                      f"latency(avg/min/max)={lat_avg:.1f}/{lat_min:.1f}/{lat_max:.1f}ms | "
                      f"temp={temp_str} | violations={len(violation_timestamps)} | "
                      f"buzzer={'ON' if buzzer_active else 'OFF'}")

                stats['last_print_time'] = now
                stats['last_print_frames'] = stats['frames_total']

    finally:
        cap.release()
        if ENABLE_DISPLAY:
            cv2.destroyAllWindows()
        buzzer_off()
        GPIO.cleanup()

        # ===== FINAL SUMMARY =====
        elapsed = time.time() - stats['start_time']
        fps_avg = stats['frames_total'] / elapsed

        infer_ms = (stats['infer_time'] / stats['infer_count'] * 1000) if stats['infer_count'] > 0 else 0
        post_ms = (stats['post_time'] / stats['infer_count'] * 1000) if stats['infer_count'] > 0 else 0
        display_ms = (stats['display_time'] / stats['frames_total'] * 1000) if stats['frames_total'] > 0 else 0

        if stats['latencies']:
            lat_avg = np.mean(stats['latencies'])
            lat_min = np.min(stats['latencies'])
            lat_max = np.max(stats['latencies'])
        else:
            lat_avg = lat_min = lat_max = 0

        temp_max = max(stats['cpu_temps']) if stats['cpu_temps'] else None

        print("\n" + "="*50)
        print("FINAL SUMMARY")
        print("="*50)
        print(f"Total runtime    : {elapsed:.2f} s")
        print(f"Total frames     : {stats['frames_total']}")
        print(f"Average FPS      : {fps_avg:.2f}")
        print(f"Inference calls  : {stats['infer_count']} (skip={SKIP_FRAMES})")
        print(f"Inference time   : {infer_ms:.1f} ms/call")
        print(f"Postprocess time : {post_ms:.1f} ms/call")
        if ENABLE_DISPLAY:
            print(f"Display time     : {display_ms:.1f} ms/frame")
            print(f"Latency (avg)    : {lat_avg:.1f} ms")
            print(f"Latency (min/max): {lat_min:.1f} / {lat_max:.1f} ms")

        if temp_max is not None:
            print(f"CPU temp (max)   : {temp_max:.1f} °C")

        print("=" * 50)

    print("[INFO] Program terminated.\n")


if __name__ == "__main__":
    run()
