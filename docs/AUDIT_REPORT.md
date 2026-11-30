# Hasil audit awal repository PPE Detection

Tanggal audit: 30 November 2026

## Lingkungan yang dikonfirmasi pengguna
- Python: 3.11
- Target utama: Raspberry Pi
- Model INT8: sudah pernah berhasil dijalankan oleh pengguna

## Pemeriksaan file sumber
Seluruh 10 file Python/YAML dan file model yang terdapat di ZIP berhasil diekstrak. Semua file Python lolos parsing sintaks Python pada lingkungan pemeriksaan. Ini bukan pengujian runtime pada Raspberry Pi.

## Perbaikan yang diterapkan pada `src/single_camera.py`
1. Seluruh operasi `set_tensor`, `invoke`, pembacaan output, dequantization, postprocessing, pencatatan pelanggaran, dan statistik dipindahkan ke dalam blok `if do_infer`.
2. Path model diarahkan ke `models/best_int8.tflite` berdasarkan lokasi repository, sehingga tidak bergantung pada working directory saat program dijalankan.
3. Ditambahkan pemeriksaan `cap.isOpened()` agar kegagalan membuka kamera menghasilkan pesan error, bukan loop pembacaan frame tanpa batas.

## Temuan yang belum diubah
1. `dual_camera.py` memakai input TFLite dan dequantization output dengan asumsi yang sama dengan model yang digunakan sekarang. Tipe tensor dan detail quantization model belum dapat diperiksa di lingkungan ini karena TensorFlow Lite Runtime tidak tersedia. Pengguna melaporkan model sudah berhasil dijalankan; lakukan smoke test kembali setelah mengganti file.
2. `convert_to_int8.py` menggunakan resize langsung 640x640 untuk data kalibrasi, sedangkan kedua program runtime menggunakan letterbox. Untuk reproduksi konversi, preprocessing representative dataset sebaiknya disamakan dengan preprocessing saat inferensi. Jangan menjalankan ulang konversi sebelum memvalidasi hal ini.
3. `train.py`, `predict_ppe.py`, `eval_ppe.py`, dan `convert_to_int8.py` masih memakai path lokal yang harus disesuaikan. Beberapa path merujuk ke folder eksperimen/dataset yang tidak disertakan.
4. `export_tflite.py` dan `manual_tflite_convert.py` merupakan alur Float16, bukan alur INT8 final yang dipilih.
5. `check_dataset.py` mengarah ke path dataset lokal dan tidak perlu ada pada repository portofolio kecuali sudah dibuat generik.
6. `data.yaml` mengandung metadata sumber dataset Roboflow dan lisensi CC BY 4.0. Dataset tidak disertakan. Pertahankan atribusi sesuai ketentuan sumber jika data/metadata tersebut digunakan dan dibagikan.

## Catatan logika deteksi yang memerlukan keputusan penelitian
`single_camera.py` memiliki fungsi `infer_missing_ppe()` yang membuat deteksi sintetis `NO-*` ketika objek PPE tidak ditemukan pada area perkiraan tubuh. Ini bukan keluaran langsung model, melainkan aturan heuristik. Perlu dijelaskan di README/metodologi dan dievaluasi terhadap false positive sebelum diposisikan sebagai hasil deteksi model.

Pada fungsi tersebut, sebagian pemeriksaan keberadaan kelas PPE menggunakan keberadaan kelas secara global di seluruh frame. Pada skenario beberapa orang, PPE milik satu orang dapat memengaruhi inferensi pelanggaran orang lain. Tidak diubah otomatis karena perubahan ini mengubah perilaku algoritma.

## Tes yang sudah dilakukan
- Ekstraksi ZIP: berhasil.
- Parsing sintaks semua file Python: berhasil.
- Model TFLite: file tersedia (3,273,880 byte), tetapi belum dapat diinspeksi melalui interpreter pada lingkungan audit ini.
- Uji kamera, GPIO, buzzer, dan inferensi di Raspberry Pi: belum dilakukan.

## Langkah validasi pada Raspberry Pi
Setelah mengganti `single_camera.py`, jalankan program dari root repository:
`python3 src/single_camera.py`

Kemudian uji:
- kamera berhasil terbuka;
- inferensi berlangsung pada frame selang-seling sesuai `SKIP_FRAMES = 1`;
- bounding box dan label tetap tampil;
- buzzer aktif pada kondisi pelanggaran dan mati setelah kondisi aman sesuai parameter;
- program berhenti dengan tombol `q` dan GPIO dibersihkan.

Uji dual-camera secara terpisah setelah single-camera lolos.
