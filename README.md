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

## Optimasi Orange Pi Zero 3 (`go2rtc` H.264 Passthrough + Model `320×320`)

Agar **live streaming mulus ~20 FPS** (CPU ~3–5%) sekaligus **deteksi AI ~4× lebih cepat**, aktifkan keduanya:

### 1. Pasang `go2rtc` (1 perintah)
```bash
chmod +x scripts/install_go2rtc.sh scripts/export_yolov8n_320.sh
./scripts/install_go2rtc.sh
```
`server.js` akan **otomatis** menjalankan `go2rtc` di `127.0.0.1` (terproteksi login lewat proxy WebSocket port `3456`) dan memutar video **H.264 passthrough (MSE)** tanpa re-encode MJPEG. Jika `go2rtc` belum terpasang, aplikasi otomatis fallback ke mode MJPEG.

### 2. Gunakan Model `models/yolov8n_320.onnx` (~4× lebih ringan)
Jalankan di **PC/laptop** (lebih cepat daripada di Orange Pi):
```bash
pip install ultralytics onnx onnxslim
yolo export model=yolov8n.pt format=onnx imgsz=320 simplify=True
scp yolov8n.onnx user@<IP-ORANGE-PI>:"/home/agusfaudin/cctv-monitor/models/yolov8n_320.onnx"
```
(Atau jalankan `./scripts/export_yolov8n_320.sh` di mesin yang sudah terpasang `ultralytics`.)

### 3. Restart di Orange Pi Zero 3
```bash
git pull origin main
pm2 restart cctv-monitor
```
`server.js` akan otomatis memprioritaskan `models/yolov8n_320.onnx` dan menampilkan badge **`LIVE • H264`** di dashboard.

## Keamanan
File `data/config.json`, `data/go2rtc.yaml` (yang menyimpan URL RTSP dan kredensial kamera), serta folder `bin/` sudah dimasukkan ke `.gitignore` agar tidak ikut ter-upload ke repository.
- Login dashboard default: `admin` / `admin123` (ubah di menu **Pengaturan → Akun Login Dashboard** atau env `AUTH_USER` / `AUTH_PASS`).
- Auto-logout aktif setelah **6 jam** tanpa aktivitas pengguna.

## Pembaruan Terbaru (`main` — ARM / x86)
- **Capture wajah lebih tajam:** mode `go2rtc` memakai `maxScaleW=1280` dan `q=3` dengan `fps=3` agar foto crop kepala/wajah lebih jelas namun tetap sinkron.
- **Auto-scaled `ffmpeg -threads`:** otomatis menggunakan `2` thread untuk perangkat ≤4 core (mis. Orange Pi Zero 3) dan `4` thread untuk perangkat >4 core.
- **Anti-buffering Reverse Proxy / Cloudflare Tunnel:** menambahkan header `X-Accel-Buffering: no` pada endpoint MJPEG dan SSE (`/api/events`).

## Branch Khusus `riscv64` (Orange Pi RV2)
Untuk perangkat **RISC-V 64-bit / Orange Pi RV2 (SpacemiT Ky X1)** dengan akselerasi `SpaceMITExecutionProvider`, gunakan branch **`riscv64`**:
```bash
git clone -b riscv64 https://github.com/agusfaudin/cctv-rtsp-yolo.git
```
