# Laporan Progres Proyek Computer Vision — Minggu 12

**Judul penelitian**  
Pengembangan Aplikasi Deteksi Lubang Jalan pada Citra Menggunakan YOLOv8

**Nama** Willy Suryawan  
**NRP** 160424116

## 1. Tujuan dan ruang lingkup

Proyek ini mengembangkan aplikasi deteksi objek untuk menemukan lubang pada satu foto jalan. Model YOLOv8n mendeteksi satu kelas, yaitu lubang jalan dengan label `0: pothole`. Aplikasi menampilkan letak setiap temuan dengan kotak pembatas, jumlah lubang yang terdeteksi, dan skor keyakinan tiap kotak. Ruang lingkup mencakup inferensi pada foto statis dan pelokalan objek dalam koordinat gambar.

## 2. Dataset yang digunakan

Dataset gabungan berisi **3.114 foto dan 5.531 kotak anotasi lubang** setelah audit. Kedua sumber berikut menyediakan foto jalan dengan anotasi lokasi lubang.

- **Road Damage Dataset: Potholes, Cracks and Manholes.** Rilis asli memuat 2.009 foto dan tiga kelas objek. Dataset gabungan memakai 1.957 foto dari sumber ini. Anotasi lubang dipertahankan, sedangkan anotasi retakan dan penutup saluran dikeluarkan dari label. Foto yang lolos audit tanpa anotasi lubang disertakan dengan label kosong. [Dataset Kaggle](https://www.kaggle.com/datasets/lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes) · [Artikel Giordani dkk. (2026)](https://doi.org/10.1038/s41598-026-46679-4)
- **Potholes-Detection-YOLOv8.** Sumber tambahan ini menyediakan satu kelas `pothole` dalam format YOLO. Sebanyak 1.157 foto dari sumber ini dipakai setelah audit. Semuanya memiliki minimal satu anotasi lubang. [Dataset Kaggle](https://www.kaggle.com/datasets/anggadwisunarto/potholes-detection-yolov8)

| Bagian | Road Damage | Potholes-Detection-YOLOv8 | Total foto | Foto dengan anotasi lubang | Foto tanpa anotasi lubang | Kotak lubang |
|---|---:|---:|---:|---:|---:|---:|
| Latih | 1.369 | 809 | 2.178 | 1.348 | 830 | 3.935 |
| Validasi | 294 | 174 | 468 | 290 | 178 | 781 |
| Uji | 294 | 174 | 468 | 290 | 178 | 815 |
| **Total** | **1.957** | **1.157** | **3.114** | **1.928** | **1.186** | **5.531** |

Satu foto dapat memiliki beberapa kotak lubang. Seluruh 1.186 foto tanpa anotasi lubang berasal dari Road Damage. Komposisi ini menjadi pertimbangan saat membaca hasil deteksi palsu dan skor antar sumber. [Dataset gabungan di Drive](https://drive.google.com/drive/folders/1fckM0jJ0tAAxTbSAO0QaTfwAeHyRgXEg) · [Statistik dataset](https://drive.google.com/file/d/15JsQ3gq0G3edz4DMFnEDsucHTBTQJujM/view)

## 3. Persiapan data dan pelatihan

1. **Standarisasi dan audit.** Foto dan label dipasangkan menurut nama berkas. Setiap anotasi disimpan dalam format YOLO `class_id x_center y_center width height` dengan koordinat ternormalisasi. Pemeriksaan mencakup foto rusak, koordinat kotak, gambar identik dengan SHA-256, serta kemiripan visual dengan dHash dan pHash. `manifest.csv` mencatat asal foto, pembagian akhir, checksum, dan alasan pengeluaran. [Skrip penggabungan](gabung_dataset_yolo.py)
2. **Pembagian data.** Setiap bagian memiliki subfolder `images/` dan `labels/` di bawah `training/`, `validation/`, atau `testing/`. Proporsinya sekitar **70%/15%/15%**. Data latih dipakai untuk memperbarui bobot. Data validasi dipakai untuk memilih bobot dan ambang deteksi. Data uji dipakai setelah pemilihan selesai. Sebanyak 294 foto uji Road Damage dipertahankan dari eksperimen awal agar hasilnya dapat dibandingkan pada kumpulan foto yang sama.
3. **Prapemrosesan dan augmentasi.** Ultralytics menyesuaikan masukan ke ukuran 640 piksel sambil menjaga rasio aspek. Augmentasi pada data latih meliputi perubahan warna dan kecerahan, pergeseran, perubahan skala, pencerminan horizontal, dan Mosaic yang dihentikan pada 10 epoch terakhir.
4. **Pelatihan dan pemilihan bobot.** YOLOv8n dilatih di GPU Google Colab dari bobot pralatih `yolov8n.pt` selama 60 epoch dengan ukuran batch 8, optimizer AdamW, dan laju belajar awal 0,001 dengan jadwal kosinus. Bobot dipilih berdasarkan mAP50 tertinggi selama validasi, dengan nilai 63,82% pada epoch ke-37. Kurva F1 validasi menghasilkan ambang awal aplikasi sebesar **34,4%**. [Notebook Colab](https://colab.research.google.com/drive/1k2kAa_gNa0feWiWiwlZhXdIV_vOo_yz1) · [Riwayat pelatihan](https://drive.google.com/file/d/1vRnxZvd7di4VKbcyduROrmeInmdk7Zus/view)

## 4. Hasil evaluasi

| Data uji | Foto | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| Dataset gabungan | 468 | 62,77% | 59,75% | **62,36%** | 36,65% |
| Road Damage (foto baseline) | 294 | 41,89% | 49,71% | 41,09% | 17,82% |
| Potholes-Detection-YOLOv8 | 174 | 66,99% | 63,61% | 66,69% | 41,20% |

Pada 294 foto Road Damage yang sama, mAP50 naik dari **34,90% menjadi 41,09%**, atau **6,19 poin persentase**. Hasil uji gabungan sebesar 62,36% masih di bawah target proyek 90%. mAP50 mengukur performa deteksi pada IoU 0,50 dengan merangkum kurva precision–recall. Ambang 34,4% dipakai untuk menentukan kotak yang tampil pada aplikasi. [Metrik uji](weights/metrik_gabungan.json) · [Hasil uji model awal](output/eksperimen_yolov8n/uji_baseline.json)

## 5. Implementasi aplikasi Gradio

Aplikasi dibuat dengan **Python, Gradio, Pillow, dan Ultralytics**. Pelatihan dan evaluasi dilakukan di Google Colab. Aplikasi dijalankan secara lokal melalui terminal VS Code dan melakukan inferensi pada CPU.

| Komponen | Peran |
|---|---|
| [app_gradio.py](app_gradio.py) | Membuat antarmuka unggah foto, pengatur ambang skor, tampilan hasil, dan unduhan PNG. |
| [pothole_inference.py](pothole_inference.py) | Memeriksa format dan resolusi foto, menyesuaikan orientasi berdasarkan EXIF, mengonversi foto ke RGB, dan menjalankan YOLOv8n. |
| `weights/best_gabungan.pt` | Bobot YOLOv8n terpilih dari pelatihan dataset gabungan. |
| [metrik_gabungan.json](weights/metrik_gabungan.json) | Menyimpan ukuran input, ambang awal yang dipakai aplikasi, dan metrik pengujian. |

Pengguna mengunggah satu foto JPG atau PNG hingga 10 MB dan 20 megapiksel, lalu menekan **Deteksi lubang**. Foto asli dan hasil ditampilkan berdampingan. Nomor pada setiap kotak sesuai dengan nomor pada tabel skor. Jika tidak ada prediksi di atas ambang, jumlah yang ditampilkan adalah nol. Foto hasil dapat diunduh sebagai PNG. Pada pengujian fungsi dengan foto contoh dari dataset gabungan, aplikasi menemukan satu lubang dengan skor 78,1%. [Panduan menjalankan aplikasi](README.md)

## 6. Status dan tindak lanjut

Penggabungan data, audit label, pelatihan, evaluasi, dan implementasi aplikasi Gradio telah selesai. Eksperimen berikutnya dapat menguji ukuran input 832 piksel pada model YOLOv8n yang sama. Pada input 640, **1.274 dari 3.935 kotak latih (32,4%)** memiliki sisi terpendek di bawah 16 piksel. Gunakan data validasi untuk menilai apakah resolusi yang lebih tinggi membantu mendeteksi lubang kecil. [Statistik ukuran kotak](https://drive.google.com/file/d/15JsQ3gq0G3edz4DMFnEDsucHTBTQJujM/view)

## Referensi teknis

- Ultralytics. [Format anotasi dataset deteksi YOLO](https://docs.ultralytics.com/datasets/detect/) · [Dokumentasi YOLOv8](https://docs.ultralytics.com/models/yolov8/).
- Gradio. [Dokumentasi Gradio](https://www.gradio.app/docs/).
- [Daftar literatur proyek](daftar_literatur_pothole.md).
