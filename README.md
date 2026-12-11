# PPE Detection — YOLOv8n + TensorFlow Lite INT8

Repository portofolio sistem deteksi PPE/APD pada Raspberry Pi dengan dua mode: single-camera dan dual-camera.

## Struktur
- `src/single_camera.py`: implementasi satu kamera.
- `src/dual_camera.py`: implementasi dua kamera.
- `src/train.py`: skrip pelatihan (path dataset perlu disesuaikan).
- `src/convert_to_int8.py`: skrip konversi INT8 (preprocessing kalibrasi perlu diverifikasi).
- `models/best_int8.tflite`: model final yang disediakan.
- `configs/data.yaml.example`: konfigurasi contoh; dataset tidak disertakan.
- `docs/AUDIT_REPORT.md`: hasil pemeriksaan awal dan batasan verifikasi.

## Aturan tambahan pada deteksi `NO-*` (single camera)

Tidak semua deteksi `NO-*` berasal langsung dari model. Pada `src/single_camera.py`, fungsi
`infer_missing_ppe()` menambahkan deteksi `NO-*` secara heuristik jika ada `Person` tetapi APD
yang sesuai tidak terdeteksi. Keterbatasannya:

- Hanya orang dengan kotak deteksi terbesar yang diperiksa.
- Keberadaan APD dicek di seluruh frame, sehingga APD milik orang lain dapat memengaruhi hasil.
- Aturan ini belum dievaluasi terhadap false positive.

## Persyaratan runtime
Target lingkungan pengguna: Raspberry Pi dengan Python 3.11. Paket yang diperlukan dari source runtime mencakup OpenCV, NumPy, `tflite-runtime`, dan `RPi.GPIO`. Versi paket belum dipatok karena perlu diambil dari lingkungan Raspberry Pi yang berhasil menjalankan model.

## Menjalankan
Jalankan dari direktori root repository:

```bash
python3 src/single_camera.py
python3 src/dual_camera.py
```

Program dual-camera mengharapkan perangkat kamera `/dev/video0` dan `/dev/video2`. Sesuaikan konstanta perangkat jika enumerasi kamera pada Raspberry Pi berbeda.

## Dataset dan pelatihan
Dataset tidak disertakan karena bersifat privat. Salin `configs/data.yaml.example` menjadi konfigurasi lokal dan sesuaikan lokasi dataset. Jangan commit file konfigurasi lokal berisi path privat atau dataset.

## Atribusi dataset
Metadata pada `configs/data.yaml.example` mencantumkan dataset Roboflow Universe [Personal Protective Equipment Combined Model, versi 4](https://universe.roboflow.com/roboflow-universe-projects/personal-protective-equipment-combined-model/dataset/4), berlisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). File dataset tidak disertakan dalam repository.

## Catatan model
File model disediakan sebagai `models/best_int8.tflite`. Program saat ini menggunakan preprocessing letterbox dan input UINT8 sesuai asumsi kode runtime. Verifikasi tensor input/output dan parameter quantization pada perangkat sebelum perubahan model atau konversi ulang.

## Peringatan reproduksibilitas
Dataset, bobot pelatihan `.pt`, dan seluruh eksperimen tidak disertakan. Repository ini ditujukan sebagai portofolio implementasi inferensi, bukan paket lengkap untuk mereproduksi pelatihan dari nol.
