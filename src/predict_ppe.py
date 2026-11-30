# predict_ppe.py
from ultralytics import YOLO
import os

def main():
    best = r"runs\train\ppe-yolov8n-exp13\weights\best.pt"
    model = YOLO(best)

    out = model.predict(
        source=r"datasets\ppe-dataset-yolov8\test\images",
        imgsz=640,
        conf=0.25,
        save=True,
        project="runs",
        name="pred_test",
        device=0,
        workers=0
    )
    print("Saved to:", out[0].save_dir if out else "n/a")

if __name__ == "__main__":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    main()
