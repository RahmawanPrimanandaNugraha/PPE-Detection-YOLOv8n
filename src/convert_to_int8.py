import os
import glob
import cv2
import numpy as np
import tensorflow as tf

# ====== PATH ======
SAVED_MODEL_DIR = "exported_sm"  # folder yang berisi saved_model.pb + variables/
TRAIN_IMAGES_DIR = "datasets/ppe-dataset-yolov8/train/images"  # sesuaikan!
OUT_TFLITE_PATH = "best_int8.tflite"

# ====== MODEL INPUT SIZE ======
# Sesuaikan dengan input model kamu (di log kamu 640x640)
IMG_SIZE = 640

# Ambil sebagian gambar untuk representative dataset
# Umumnya 100-300 cukup untuk kalibrasi (lebih banyak lebih stabil)
MAX_CALIB_IMAGES = 200

def representative_dataset_gen():
    img_paths = glob.glob(os.path.join(TRAIN_IMAGES_DIR, "*.*"))
    img_paths = [p for p in img_paths if p.lower().endswith((".jpg", ".jpeg", ".png"))]
    img_paths = img_paths[:MAX_CALIB_IMAGES]

    if len(img_paths) == 0:
        raise RuntimeError(f"Tidak ada gambar ditemukan di: {TRAIN_IMAGES_DIR}")

    for p in img_paths:
        img = cv2.imread(p)
        if img is None:
            continue

        # BGR -> RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize sederhana ke 640x640 (untuk kalibrasi ini biasanya cukup)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        # Converter butuh input float32 untuk kalibrasi skala
        img = img.astype(np.float32) / 255.0

        # Bentuk: [1, H, W, 3]
        img = np.expand_dims(img, axis=0)

        yield [img]

def main():
    print("[INFO] Loading SavedModel:", SAVED_MODEL_DIR)
    converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)

    # Optimisasi + INT8 quantization
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen

    # Paksa full INT8 ops (paling kencang kalau berhasil)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

    # Umumnya paling praktis pakai uint8 untuk input/output di edge
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    print("[INFO] Converting to INT8 TFLite...")
    tflite_model = converter.convert()

    with open(OUT_TFLITE_PATH, "wb") as f:
        f.write(tflite_model)

    print("[INFO] Saved:", OUT_TFLITE_PATH)

    # Verifikasi dtype input/output hasil convert
    interpreter = tf.lite.Interpreter(model_path=OUT_TFLITE_PATH)
    interpreter.allocate_tensors()
    in_d = interpreter.get_input_details()[0]
    out_d = interpreter.get_output_details()[0]
    print("[CHECK] Input dtype :", in_d["dtype"], "quant:", in_d.get("quantization"))
    print("[CHECK] Output dtype:", out_d["dtype"], "quant:", out_d.get("quantization"))

if __name__ == "__main__":
    main()
