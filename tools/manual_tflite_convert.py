import tensorflow as tf

# Lokasi hasil SavedModel
saved_model_dir = r"exported_sm"
# Lokasi output TFLite
tflite_out = r"runs\train\ppe-yolov8n-exp13\weights\best_float16.tflite"

# Konfigurasi converter
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
# (Opsional) Optimasi tambahan jika diperlukan
# converter._experimental_disable_batchmatmul_unfold = True

# Proses konversi
tflite_model = converter.convert()
with open(tflite_out, "wb") as f:
    f.write(tflite_model)

print(f"TFLite model saved to: {tflite_out}")
