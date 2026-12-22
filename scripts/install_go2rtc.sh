#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="${ROOT_DIR}/bin"
mkdir -p "${BIN_DIR}"

ARCH="$(uname -m)"
case "${ARCH}" in
  aarch64|arm64)
    ASSET="go2rtc_linux_arm64"
    ;;
  x86_64|amd64)
    ASSET="go2rtc_linux_amd64"
    ;;
  armv7l|armhf)
    ASSET="go2rtc_linux_arm"
    ;;
  *)
    echo "Arsitektur belum didukung otomatis: ${ARCH}"
    exit 1
    ;;
esac

URL="https://github.com/AlexxIT/go2rtc/releases/latest/download/${ASSET}"
DEST="${BIN_DIR}/go2rtc"

echo "Mengunduh ${ASSET} untuk ${ARCH}..."
if command -v curl >/dev/null 2>&1; then
  curl -fL --progress-bar "${URL}" -o "${DEST}"
elif command -v wget >/dev/null 2>&1; then
  wget -O "${DEST}" "${URL}"
else
  echo "curl atau wget tidak ditemukan. Pasang salah satu terlebih dahulu."
  exit 1
fi

chmod +x "${DEST}"
echo "Selesai! go2rtc terpasang di: ${DEST}"
"${DEST}" -version || true
echo "Jalankan 'pm2 restart cctv-monitor' untuk mengaktifkan mode H.264 passthrough."
