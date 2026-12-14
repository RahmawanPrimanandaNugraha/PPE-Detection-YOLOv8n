# PPE Detection — YOLOv8n + TensorFlow Lite INT8

Repository portofolio sistem deteksi PPE/APD pada Raspberry Pi dengan dua mode: single-camera dan dual-camera.

## Publikasi

Proyek ini adalah implementasi dari artikel jurnal:

> Nugraha, R. P., & Putri, R. R. M. (2026). *Sistem Deteksi Pelanggaran Penggunaan Alat Pelindung Diri Berbasis Raspberry Pi 4 Dengan Multi-Kamera Dan Notifikasi Real-Time Menggunakan Algoritma YOLOv8n*. Jurnal Pengembangan Teknologi Informasi dan Ilmu Komputer (J-PTIIK), 10(2), Universitas Brawijaya. [Tautan artikel](https://j-ptiik.ub.ac.id/index.php/j-ptiik/article/view/16015)

## Hasil

Metrik deteksi di bawah berasal dari validasi model hasil pelatihan (bobot `.pt`, tidak disertakan), bukan dari file `best_int8.tflite` di repository ini. Dataset: 14 kelas dari Roboflow Universe (lihat bagian atribusi).

**Akurasi deteksi:** mAP@0.5 seluruh kelas **0,767**. F1 tertinggi seluruh kelas 0,75 pada confidence 0,262.

| Kelas | Precision | Recall | F1 | mAP@0.5 |
| --- | --- | --- | --- | --- |
| Person | 0,874 | 0,903 | 0,888 | 0,925 |
| Hardhat | 0,999 | 0,912 | 0,953 | 0,898 |
| Safety Vest | 0,733 | 0,607 | 0,665 | 0,687 |
| Goggles | 0,803 | 0,977 | 0,883 | 0,964 |
| Gloves | 0,823 | 0,946 | 0,880 | 0,940 |
| Mask | 0,182 | 0,336 | 0,236 | 0,515 |
| NO-Hardhat | 0,495 | 0,730 | 0,589 | 0,737 |
| NO-Safety Vest | 0,135 | 0,264 | 0,179 | 0,214 |
| NO-Mask | 0,278 | 0,398 | 0,327 | 0,587 |

Kelas `NO-Safety Vest`, `NO-Mask`, dan `Mask` paling lemah. Sumber: Tabel 1 artikel dan kurva precision-recall. Hasil seluruh 14 kelas ada di artikel.

![Kurva precision-recall](docs/images/pr_curve.png)

![Confusion matrix ternormalisasi](docs/images/confusion_matrix_normalized.png)

![Contoh prediksi pada data validasi](docs/images/contoh_validasi.jpg)

**Performa real-time di Raspberry Pi 4B** (resolusi 640×480, threshold default):

| Mode | FPS rata-rata | Latensi rata-rata |
| --- | --- | --- |
| Satu kamera | 2,19 | 438,51 ms/frame |
| Dua kamera (split-screen) | 1,83 | 546,20 ms/frame |

Pada mode satu kamera, suhu CPU rata-rata sekitar 55 °C dan RAM sekitar 5%. Angka penggunaan CPU pada artikel dicatat per inti, sehingga perlu dibaca dengan konteks tabelnya.

Catatan: pengujian keputusan pelanggaran di artikel memakai skenario terbatas (setiap skenario diuji minimal 10 kali), jadi hasil sempurna pada beberapa kelas di sana tidak menggambarkan akurasi deteksi umum di tabel atas.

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
