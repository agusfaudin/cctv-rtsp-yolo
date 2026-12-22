#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODELS_DIR="${ROOT_DIR}/models"
mkdir -p "${MODELS_DIR}"

echo "Mengekspor YOLOv8n ONNX ukuran 320x320 (4x lebih ringan untuk Orange Pi Zero 3)..."
if ! command -v yolo >/dev/null 2>&1; then
  echo "Command 'yolo' belum ditemukan."
  echo "Jalankan di PC/laptop (lebih cepat):"
  echo "  pip install ultralytics onnx onnxslim"
  echo "  yolo export model=yolov8n.pt format=onnx imgsz=320 simplify=True"
  echo "Lalu salin hasilnya ke: ${MODELS_DIR}/yolov8n_320.onnx"
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT
cd "${TMP_DIR}"

yolo export model=yolov8n.pt format=onnx imgsz=320 simplify=True
mv -f "${TMP_DIR}/yolov8n.onnx" "${MODELS_DIR}/yolov8n_320.onnx"

echo "Selesai! Model tersimpan di: ${MODELS_DIR}/yolov8n_320.onnx"
echo "Jalankan 'pm2 restart cctv-monitor' untuk mengaktifkannya otomatis."
