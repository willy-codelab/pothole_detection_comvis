# Daftar literatur untuk proyek deteksi lubang jalan pada citra

**Topik:** Pengembangan Aplikasi Deteksi Lubang Jalan pada Citra Menggunakan YOLOv8

## Paper review utama

| Prioritas | Referensi | Kegunaan untuk tinjauan pustaka |
|---|---|---|
| 1 | Safyari, Y., Mahdianpari, M., & Shiri, H. (2024). [A Review of Vision-Based Pothole Detection Methods Using Computer Vision and Machine Learning](https://doi.org/10.3390/s24175652). *Sensors, 24*(17), 5652. | Tinjauan paling langsung tentang metode berbasis citra untuk lubang jalan. Membahas pengambilan data, preprocessing, fitur, klasifikasi, deteksi objek, dan tantangan pencahayaan. |
| 2 | Ma, N., et al. (2022). [Computer vision for road imaging and pothole detection: a state-of-the-art review of systems and algorithms](https://doi.org/10.1093/tse/tdac026). *Transportation Safety and Environment, 4*(4), tdac026. | Menjelaskan perbedaan klasifikasi gambar, deteksi objek, dan segmentasi, sehingga mendukung pilihan keluaran berupa kotak lokasi lubang. |
| 3 | Kothai, R., et al. (2024). [Pavement Distress Detection, Classification, and Analysis Using Machine Learning Algorithms: A Survey](https://doi.org/10.1109/ACCESS.2024.3455093). *IEEE Access, 12*, 126943–126960. | Memberi konteks lebih luas tentang kerusakan perkerasan jalan, metode machine learning, dataset, dan kendala pada citra jalan. |
| 4 | Kim, Y.-M., et al. (2022). [Review of Recent Automated Pothole-Detection Methods](https://doi.org/10.3390/app12115320). *Applied Sciences, 12*(11), 5320. | Membandingkan metode berbasis visi, getaran, dan rekonstruksi 3D; berguna untuk menjelaskan pemilihan foto jalan sebagai input aplikasi. |

## Paper eksperimen dan dasar model

| Prioritas | Referensi | Kegunaan untuk metode |
|---|---|---|
| 5 | Tamagusko, T., & Ferreira, A. (2023). [Optimizing Pothole Detection in Pavements: A Comparative Analysis of Deep Learning Models](https://doi.org/10.3390/engproc2023036011). *Engineering Proceedings, 36*(1), 11. | Menguji beberapa detektor YOLO pada dataset lubang jalan beranotasi yang menjadi kandidat utama proyek. Berguna untuk memahami format data, transfer learning, dan metrik deteksi. |
| 6 | Gorro, K., Ranolo, E., Roble, L., & Santillan, R. N. (2024). [Road Pothole Detection Using YOLOv8 with Image Augmentation](https://doi.org/10.18178/joig.12.4.417-426). *Journal of Image and Graphics, 12*(4), 417–426. | Contoh studi deteksi lubang dengan YOLOv8, anotasi kotak, dan augmentasi gambar. |
| 7 | Kaisar, R., Rahman, K. N., & Kabir, H. (2026). [A lightweight deep learning framework for image-based pothole classification and real-time video-based pothole detection](https://doi.org/10.1038/s41598-026-64199-z). *Scientific Reports, 16*, 34977. | Memisahkan klasifikasi per gambar dari deteksi lokasi dengan YOLO dan membahas pertukaran antara performa dan ukuran model. |
| 8 | Giordani, E., Arcioni, L., Gil-Martín, M., Foresti, G. L., & Marini, M. R. (2026). [Real-world road damage dataset with potholes, cracks, and maintenance holes](https://doi.org/10.1038/s41598-026-46679-4). *Scientific Reports*. | Paper sumber untuk dataset tambahan Kaggle: 2.009 gambar dan 1.261 objek lubang beranotasi, bersama kelas retakan dan penutup saluran. |

## Arah penulisan tinjauan pustaka

1. **Masalah dan data:** Jelaskan kerusakan jalan serta alasan pengamatan berbasis citra, dengan Safyari et al. (2024), Kim et al. (2022), dan Kothai et al. (2024).
2. **Batasan tugas:** Bedakan klasifikasi gambar dari deteksi lokasi dan segmentasi, dengan Ma et al. (2022) dan Kaisar et al. (2026). Proyek ini menghasilkan kotak pembatas pada foto jalan.
3. **Metode:** Jelaskan anotasi kotak, transfer learning pada detektor YOLO, dan augmentasi, dengan Tamagusko & Ferreira (2023) serta Gorro et al. (2024).
4. **Evaluasi:** Rencanakan precision, recall, mAP@0.5, dan mAP@0.5:0.95 pada data uji proyek sendiri. Nilai performa antarpaper tidak dibandingkan secara langsung karena dataset dan prosedur ujinya berbeda.

**Catatan:** Literatur ini memberi dasar untuk rencana penelitian. Belum ada hasil pengujian YOLOv8 pada dataset proyek sendiri.
