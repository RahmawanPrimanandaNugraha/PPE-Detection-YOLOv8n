from ultralytics import YOLO

def main():
    # --- PARAMETER LATIHAN ---
    DATA_YAML = "datasets/ppe-dataset-yolov8/data.yaml"
    MODEL     = "yolov8n.pt"     # pre-trained COCO
    EPOCHS    = 100
    IMGSZ     = 640
    BATCH     = 16
    DEVICE    = 0                # pakai GPU index 0; ubah "cpu" jika tanpa GPU
    WORKERS   = 2                # kalau masih error, set 0

    model = YOLO(MODEL)
    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        project="runs/train",
        name="ppe-yolov8n-exp1",
    )

if __name__ == "__main__":
    # Opsi tambahan yang aman di Windows:
    # - freeze_support() mencegah error saat proses baru di-spawn
    # - set_start_method('spawn') (default Windows), dipaksa agar konsisten
    import multiprocessing as mp
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    main()
