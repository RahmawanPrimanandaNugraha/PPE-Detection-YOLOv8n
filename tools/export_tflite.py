# export_tflite.py
import os
os.environ["ULTRALYTICS_AUTOINSTALL"] = "0"  # pastikan auto-install mati di proses Python

from ultralytics import YOLO
from pathlib import Path

best = Path(r"runs\train\ppe-yolov8n-exp13\weights\best.pt")
model = YOLO(str(best))
model.export(format="tflite", half=True)  # hasil: best_float16.tflite di folder yang sama
print("DONE ✅")
