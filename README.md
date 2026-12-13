# Deteksi Lubang Jalan

Aplikasi Gradio untuk mendeteksi lubang dari satu foto jalan menggunakan YOLOv8n yang dilatih di Colab pada dataset gabungan. Aplikasi berjalan lokal di CPU dengan input model 640 piksel.

## Jalankan dari VS Code

Buka terminal PowerShell di folder COMVIS. Jika lingkungan `.venv` sudah tersedia, jalankan perintah ini.

```powershell
.\.venv\Scripts\python.exe app_gradio.py
```

Untuk instalasi baru, siapkan Python 3.12 lalu jalankan perintah berikut dari folder proyek.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app_gradio.py
```

Buka alamat yang tampil di terminal, biasanya [http://127.0.0.1:7860](http://127.0.0.1:7860). Unggah foto JPG atau PNG atau klik **Pakai foto contoh**, lalu klik **Deteksi lubang**. Hasil menampilkan lokasi, jumlah, dan skor tiap deteksi serta dapat diunduh sebagai PNG. Ambang awal 34,4% berasal dari validasi Colab.

Aplikasi membaca bobot dari `weights/best_gabungan.pt` dan konfigurasi dari `weights/metrik_gabungan.json`. [Bobot dan metrik dataset gabungan](https://drive.google.com/drive/folders/1ECExol-gHcfP8WTNedfXp2CRcprhsek3)

## Hasil eksperimen Colab

Model untuk Gradio mencapai mAP50 62,36% pada 468 foto uji dataset gabungan. [Metrik dataset gabungan](weights/metrik_gabungan.json) · [Laporan eksperimen awal](output/eksperimen_yolov8n/README.md)

## Overview Project

Baca [ringkasan project](project_overview.md) di sini.
