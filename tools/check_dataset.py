import yaml, pprint

with open("datasets/ppe-dataset-yolov8/data.yaml", "r") as f:
    d = yaml.safe_load(f)

print("=== Isi data.yaml ===")
pprint.pprint(d)
print("\nCek jumlah kelas:", d["nc"])
print("Nama kelas:", d["names"])
