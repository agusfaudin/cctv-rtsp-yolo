# CCTV RTSP YOLO Counter

Sistem monitoring kamera CCTV **RTSP / ONVIF** ringan dengan **AI Counter 2 arah** (orang, mobil, motor) menggunakan **Node.js**, **FFmpeg**, dan **YOLOv8n (ONNX Runtime)**. Dirancang agar hemat resource di **Orange Pi Zero 3** maupun server Linux biasa (*zero storage mode*).

## Fitur Utama
- **Live Monitoring RTSP** via MJPEG stream latensi rendah (tanpa menyimpan rekaman video).
- **Auto-Discovery & Probe ONVIF** untuk menemukan IP kamera dan mengambil URL RTSP secara otomatis.
- **AI Object Counting 2 Arah** (`orang`, `mobil`, `motor`) dengan garis hitung horizontal/vertikal yang bisa diatur dari dashboard.
- **SmartTracker**:
  - Koordinat ternormalisasi (`0..1`) dan pelacakan berbasis waktu.
  - Prediksi posisi kecepatan konstan (EMA velocity) + pencocokan **IoU & jarak** agar motor/kendaraan cepat tetap satu ID saat melintasi garis.
  - Stabilisasi kelas **`orang` ↔ `motor`** agar pengendara motor tidak memutus ID atau salah hitung.
  - Threshold deteksi lebih sensitif untuk kelas `motor` (membantu saat *motion blur* / malam hari).
- **Telemetri Real-Time** di dashboard: FPS deteksi AI aktual, latensi inferensi (`ms`), ukuran input model, penggunaan CPU, dan RAM.
- **Auto-Reset Harian** counter pada pukul `00:00 WIB` (in-memory, tanpa database).

## Struktur Proyek
```text
.
├── server.js             # HTTP server, FFmpeg MJPEG pipe, SSE, API ONVIF & config
├── onvif.js              # Utility discovery & probe ONVIF
├── detector.py           # Inferensi YOLOv8 ONNX + SmartTracker + line crossing
├── public/index.html     # Dashboard web (Live Monitoring & Pengaturan)
├── models/yolov8n.onnx   # Model YOLOv8n ONNX (640x640)
├── data/config.json      # Konfigurasi lokal (diabaikan git / .gitignore)
└── ecosystem.config.cjs  # Konfigurasi PM2
```

## Prasyarat
- **Node.js** >= 18
- **FFmpeg** & **FFprobe**
- **Python 3** (di dalam virtual environment `.venv`) dengan paket:
  - `onnxruntime`
  - `opencv-python-headless` (atau `opencv-python`)
  - `numpy`

## Instalasi

```bash
git clone https://github.com/agusfaudin/cctv-rtsp-yolo.git
cd cctv-rtsp-yolo

# Buat Python virtual environment dan install dependensi detector
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install onnxruntime opencv-python-headless numpy
deactivate
```

Pastikan `ffmpeg` dan `ffprobe` terpasang:
```bash
sudo apt update && sudo apt install -y ffmpeg
```

## Menjalankan Aplikasi

### Langsung dengan Node.js
```bash
npm start
```

### Dengan PM2 (disarankan untuk produksi / Orange Pi Zero 3)
Sesuaikan `cwd` di `ecosystem.config.cjs` dengan lokasi folder proyek Anda, lalu jalankan:
```bash
pm2 start ecosystem.config.cjs
pm2 save
```

Akses dashboard melalui browser:
```text
http://<IP-PERANGKAT>:3456
```

## Pengaturan yang Disarankan (Khusus Motor Cepat / Malam Hari)
Buka tab **Pengaturan** di dashboard:
- **FPS Live Stream (`streamFps`)**: samakan dengan FPS asli kamera (mis. `20`). Server tidak akan melakukan *upscale* resolusi di atas lebar `640px` agar hemat CPU.
- **Target FPS Deteksi AI (`detectFps`)**: `8`–`15` (kecepatan aktual akan otomatis menyesuaikan kemampuan CPU, dan tampil di indikator header).
- **Sensitivitas AI (`confThreshold`)**: `0.30` – `0.45` (hindari `0.70+` agar motor yang bergerak cepat / malam hari tidak terlewat).
- **Orientasi & Posisi Garis**: sesuaikan dengan arah jalan (`horizontal` atau `vertical`, posisi `0.1`–`0.9`).

## Tips Performa ~4× Lebih Cepat (Orange Pi Zero 3)
Model bawaan `models/yolov8n.onnx` berukuran input `640×640`. Untuk meningkatkan FPS deteksi secara signifikan pada CPU ARM kecil, Anda bisa mengekspor versi `320×320`:

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx imgsz=320 simplify=True
mv yolov8n.onnx models/yolov8n_320.onnx
pm2 restart cctv-monitor
```

`server.js` akan **otomatis memprioritaskan `models/yolov8n_320.onnx`** jika file tersebut tersedia.

## Update dari GitHub
```bash
git pull origin main
pm2 restart cctv-monitor
```

## Keamanan
File `data/config.json` (yang menyimpan URL RTSP dan kredensial kamera) sudah dimasukkan ke `.gitignore` agar tidak ikut ter-upload ke repository.
