# eval_ppe.py
from ultralytics import YOLO
import torch
import os

def main():
    # ganti ke exp terakhir kamu
    best = r"runs\train\ppe-yolov8n-exp13\weights\best.pt"
    model = YOLO(best)

    # Nonaktifkan multiprocessing worker agar aman di Windows
    metrics = model.val(split="val", imgsz=640, plots=True, workers=0, device=0)
    print(metrics)

if __name__ == "__main__":
    # Aman untuk Windows
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    torch.set_num_threads(1)
    main()
