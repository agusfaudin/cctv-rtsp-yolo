# CCTV RTSP YOLO Counter (Branch: `riscv64`)

Sistem monitoring kamera CCTV **RTSP / ONVIF** ringan dengan **AI Counter 2 arah** (orang, mobil, motor) menggunakan **Node.js**, **FFmpeg**, **`go2rtc` (H.264 passthrough)**, dan **YOLOv8n (ONNX Runtime)**.

> **Branch ini khusus arsitektur `riscv64` (Orange Pi RV2 / SoC SpacemiT Ky X1).**
> Untuk **ARM (Orange Pi Zero 3) / x86_64**, gunakan branch **`main`**.

## Fitur Utama
- **Live Monitoring `LIVE • H264`** via `go2rtc` pass-through (latensi rendah, CPU ~1–3%).
- **Auto-Discovery & Probe ONVIF** untuk menemukan IP kamera dan mengambil URL RTSP secara otomatis.
- **AI Object Counting 2 Arah** (`orang`, `mobil`, `motor`) dengan garis hitung horizontal/vertikal.
- **Akselerasi `SpaceMITExecutionProvider` (Ky X1)** melalui `spacemit_ort` (1,7× lebih cepat dari CPU standar) + fallback `OpenCVDNNWrapper`.
- **Capture Wajah / Area Kepala Tajam (`1280×720`, `q=3`)** yang sinkron realtime dengan deteksi.
- **Proxy / Cloudflare Tunnel Friendly** dengan header `X-Accel-Buffering: no` pada MJPEG dan SSE `/api/events`.
- **SmartTracker**, telemetri FPS/latensi/CPU/RAM realtime, dan auto-reset harian `00:00 WIB`.

## Benchmark Orange Pi RV2 (Ky X1, 8-Core)
- `yolov8n_320.onnx` (`320×320`, `SpaceMITExecutionProvider`, `ORT_THREADS=4`): **`~268 ms` (`3.72 FPS`)**
- `yolov8n.onnx` (`640×640`, `SpaceMITExecutionProvider`): `~1171 ms` (`0.85 FPS`)
- `ffmpeg` (`channel0` lokal `go2rtc`, `scale=1280`, `q=3`, `fps=3`, `-threads 4`): **`1.48×` realtime**

## Prasyarat (Ubuntu 24.04 `riscv64`)
```bash
sudo apt update
sudo apt install -y --no-install-recommends nodejs npm ffmpeg python3-venv python3-opencv python3-numpy
```

## Instalasi (`riscv64` / Orange Pi RV2)

```bash
git clone -b riscv64 https://github.com/agusfaudin/cctv-rtsp-yolo.git "/DATA/AppData/CCTV yolo"
cd "/DATA/AppData/CCTV yolo"

# 1. Buat venv dengan system-site-packages (pakai OpenCV & NumPy riscv64 dari apt)
python3 -m venv --system-site-packages .venv

# 2. Pasang ONNX Runtime + SpaceMITExecutionProvider resmi dari SpacemiT PyPI (Python 3.12 riscv64)
.venv/bin/pip install --no-deps "https://git.spacemit.com/api/v4/projects/33/packages/pypi/files/7d4441d720dec125636889c6b281f14e37b78a89c8e9913a3bb6f9b07301412c/onnxruntime-1.20.2+spacemit-cp312-cp312-linux_riscv64.whl"
.venv/bin/pip install --no-deps "https://git.spacemit.com/api/v4/projects/33/packages/pypi/files/7d53b358eff06605459fb22043951eb8fb7de36c8d52a8d2811228f678cea152/spacemit_ort-1.2.4-cp312-cp312-linux_riscv64.whl"
.venv/bin/pip install packaging flatbuffers protobuf

# 3. Pasang go2rtc binary resmi linux_riscv64 untuk LIVE H.264
mkdir -p bin
curl -fL "https://github.com/AlexxIT/go2rtc/releases/download/v1.11.0/go2rtc_linux_riscv64.tar.gz" -o /tmp/go2rtc.tar.gz
tar -xzf /tmp/go2rtc.tar.gz -C bin
mv bin/go2rtc_linux_riscv64 bin/go2rtc
chmod +x bin/go2rtc
rm -f /tmp/go2rtc.tar.gz
```

## Menjalankan dengan `systemd`
Buat `/etc/systemd/system/cctv-yolo.service`:
```ini
[Unit]
Description=CCTV RTSP YOLO Counter
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/DATA/AppData/CCTV yolo
Environment=NODE_ENV=production
Environment=PORT=3456
Environment=ORT_THREADS=4
Environment=MOTION_GATE=0
ExecStart=/usr/bin/node server.js
Restart=always
RestartSec=5
MemoryMax=450M

[Install]
WantedBy=multi-user.target
```
Aktifkan service:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now cctv-yolo.service
```

- `ORT_THREADS=4`: titik paling optimal pada chip 8-core Ky X1 (menyisakan 4 core untuk `ffmpeg` & `node`).
- `MOTION_GATE=0`: deteksi kontinu tanpa menghapus bounding box saat objek berhenti bergerak sebentar.

Akses dashboard melalui browser:
```text
http://<IP-PERANGKAT>:3456
```

## Keamanan
File `data/config.json`, `data/go2rtc.yaml`, serta folder `bin/` sudah dimasukkan ke `.gitignore` agar tidak ikut ter-upload ke repository.
- Login dashboard default: `admin` / `admin123` (ubah di menu **Pengaturan → Akun Login Dashboard** atau env `AUTH_USER` / `AUTH_PASS`).
- Auto-logout aktif setelah **6 jam** tanpa aktivitas pengguna.
