const http = require("http");
const net = require("net");
const fs = require("fs");
const path = require("path");
const os = require("os");
const crypto = require("crypto");
const { spawn, execFile, execFileSync } = require("child_process");
const { probeOnvif, discoverOnvif } = require("./onvif");
const { createHistoryStore } = require("./db");

const PORT = Number(process.env.PORT) || 3456;
const BASE_DIR = __dirname;
const DATA_DIR = path.join(BASE_DIR, "data");
const CONFIG_PATH = path.join(DATA_DIR, "config.json");
const PUBLIC_DIR = path.join(BASE_DIR, "public");
const VENV_PYTHON = path.join(BASE_DIR, ".venv", "bin", "python");
const DETECTOR_SCRIPT = path.join(BASE_DIR, "detector.py");
const MODEL_320_PATH = path.join(BASE_DIR, "models", "yolov8n_320.onnx");
const MODEL_640_PATH = path.join(BASE_DIR, "models", "yolov8n.onnx");
const GO2RTC_LOCAL_BIN = path.join(BASE_DIR, "bin", "go2rtc");
const GO2RTC_CONFIG_PATH = path.join(DATA_DIR, "go2rtc.yaml");
const GO2RTC_API_HOST = "127.0.0.1";
const GO2RTC_API_PORT = 1984;
const GO2RTC_RTSP_PORT = Number(process.env.GO2RTC_RTSP_PORT) || 8555;
const GO2RTC_STREAM_NAME = "cctv";

function resolveModelPath(preferred = "auto") {
  const has320 = fs.existsSync(MODEL_320_PATH);
  const has640 = fs.existsSync(MODEL_640_PATH);
  if (preferred === "640" && has640) return MODEL_640_PATH;
  if (preferred === "320" && has320) return MODEL_320_PATH;
  if (has320) return MODEL_320_PATH;
  return MODEL_640_PATH;
}

function getAvailableModels() {
  return {
    has320: fs.existsSync(MODEL_320_PATH),
    has640: fs.existsSync(MODEL_640_PATH)
  };
}

function resolveGo2rtcBin() {
  if (fs.existsSync(GO2RTC_LOCAL_BIN)) return GO2RTC_LOCAL_BIN;
  try {
    const out = execFileSync("which", ["go2rtc"], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
    if (out) return out;
  } catch (_) {}
  return null;
}

const DEFAULT_CONFIG = {
  cameraName: "Kamera Utama",
  rtspUrl: "",
  onvifHost: "192.168.1.15",
  onvifPort: "",
  onvifUser: "",
  onvifPass: "",
  authUser: "admin",
  authPass: "admin123",
  streamEnabled: true,
  detectorEnabled: true,
  faceCaptureEnabled: true,
  showAiPerf: false,
  modelSize: "auto", // auto | 320 | 640
  streamFps: 12,
  detectFps: 4,
  lineOrientation: "horizontal", // horizontal | vertical
  linePosition: 0.5,             // 0.1 .. 0.9
  arah1Label: "Masuk",
  arah2Label: "Keluar",
  confThreshold: 0.35,
  ignoreBottomRatio: 0.18
};

// Session auth (in-memory, auto-logout after 6 hours of inactivity)
const SESSION_COOKIE = "cctv_session";
const SESSION_IDLE_TIMEOUT_MS = 6 * 60 * 60 * 1000;
const sessions = new Map(); // token -> { user, createdAt, lastActivity }

function sha256(str) {
  return crypto.createHash("sha256").update(String(str)).digest();
}

function safeEqual(a, b) {
  return crypto.timingSafeEqual(sha256(a), sha256(b));
}

function getAuthCredentials() {
  return {
    user: process.env.AUTH_USER || config.authUser || "admin",
    pass: process.env.AUTH_PASS || config.authPass || "admin123"
  };
}

function parseCookies(req) {
  const out = {};
  const header = req.headers.cookie || "";
  for (const part of header.split(";")) {
    const idx = part.indexOf("=");
    if (idx === -1) continue;
    const key = part.slice(0, idx).trim();
    const val = part.slice(idx + 1).trim();
    out[key] = decodeURIComponent(val);
  }
  return out;
}

function getValidSession(req, touchActivity = false) {
  const cookies = parseCookies(req);
  const token = cookies[SESSION_COOKIE];
  if (!token) return null;
  const sess = sessions.get(token);
  if (!sess) return null;
  const now = Date.now();
  if (now - sess.lastActivity > SESSION_IDLE_TIMEOUT_MS) {
    sessions.delete(token);
    return null;
  }
  if (touchActivity) {
    sess.lastActivity = now;
  }
  return { token, ...sess };
}

function setSessionCookie(res, token) {
  res.setHeader(
    "Set-Cookie",
    `${SESSION_COOKIE}=${encodeURIComponent(token)}; HttpOnly; Path=/; SameSite=Lax; Max-Age=${Math.floor(SESSION_IDLE_TIMEOUT_MS / 1000)}`
  );
}

function clearSessionCookie(res) {
  res.setHeader(
    "Set-Cookie",
    `${SESSION_COOKIE}=; HttpOnly; Path=/; SameSite=Lax; Max-Age=0`
  );
}

setInterval(() => {
  const now = Date.now();
  for (const [token, sess] of sessions.entries()) {
    if (now - sess.lastActivity > SESSION_IDLE_TIMEOUT_MS) {
      sessions.delete(token);
    }
  }
}, 5 * 60 * 1000);

fs.mkdirSync(DATA_DIR, { recursive: true });
fs.mkdirSync(PUBLIC_DIR, { recursive: true });

function loadConfig() {
  try {
    if (fs.existsSync(CONFIG_PATH)) {
      const raw = JSON.parse(fs.readFileSync(CONFIG_PATH, "utf8"));
      return { ...DEFAULT_CONFIG, ...raw };
    }
  } catch (err) {
    console.error("Failed to read config.json:", err.message);
  }
  saveConfig(DEFAULT_CONFIG);
  return { ...DEFAULT_CONFIG };
}

function saveConfig(cfg) {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  fs.writeFileSync(CONFIG_PATH, JSON.stringify(cfg, null, 2), "utf8");
}

let config = loadConfig();

// WIB (Asia/Jakarta, UTC+7) date helper
function getWibDateString(date = new Date()) {
  return new Intl.DateTimeFormat("en-CA", {
    timeZone: "Asia/Jakarta",
    year: "numeric",
    month: "2-digit",
    day: "2-digit"
  }).format(date);
}

function getWibTimeString(date = new Date()) {
  return new Intl.DateTimeFormat("id-ID", {
    timeZone: "Asia/Jakarta",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false
  }).format(date);
}

// Lightweight daily history DB (SQLite on Node 22+ or JSON fallback on Node 18/20)
const historyStore = createHistoryStore(DATA_DIR);
console.log(`History store initialized (${historyStore.backend}: ${historyStore.filePath})`);

const MAX_RECENT_PEOPLE = 18;
const todayInit = getWibDateString();
const savedToday = historyStore.getDay(todayInit);
const counts = {
  dateWib: todayInit,
  lastResetAt: new Date().toISOString(),
  arah1: {
    orang: Number(savedToday?.orang_arah1) || 0,
    mobil: Number(savedToday?.mobil_arah1) || 0,
    motor: Number(savedToday?.motor_arah1) || 0,
    hewan: Number(savedToday?.hewan_arah1) || 0
  },
  arah2: {
    orang: Number(savedToday?.orang_arah2) || 0,
    mobil: Number(savedToday?.mobil_arah2) || 0,
    motor: Number(savedToday?.motor_arah2) || 0,
    hewan: Number(savedToday?.hewan_arah2) || 0
  }
};
let recentPeople = [];
let nextPersonCaptureId = 1;

// Ensure today's row exists in DB
historyStore.upsertDay(counts.dateWib, counts);

function resetCounts(reason = "auto_00_wib") {
  // Persist final snapshot before rollover reset
  if (reason === "auto_00_wib") {
    try { historyStore.upsertDay(counts.dateWib, counts); } catch (_) {}
  }
  counts.dateWib = getWibDateString();
  counts.lastResetAt = new Date().toISOString();
  counts.arah1 = { orang: 0, mobil: 0, motor: 0, hewan: 0 };
  counts.arah2 = { orang: 0, mobil: 0, motor: 0, hewan: 0 };
  recentPeople = [];
  try { historyStore.upsertDay(counts.dateWib, counts); } catch (_) {}
  console.log(`Counter reset (${reason}) at WIB date ${counts.dateWib} ${getWibTimeString()}`);
  broadcastSse({ type: "counts", counts, recentPeople });
}

// Check every 5 seconds for 00:00 WIB rollover
setInterval(() => {
  const todayWib = getWibDateString();
  if (todayWib !== counts.dateWib) {
    resetCounts("auto_00_wib");
  }
}, 5000);

const streamState = {
  status: "stopped", // stopped | connecting | running | error
  detectorStatus: "stopped", // stopped | loading | running | error
  mode: resolveGo2rtcBin() ? "go2rtc" : "mjpeg", // go2rtc | mjpeg
  go2rtcAvailable: Boolean(resolveGo2rtcBin()),
  go2rtcStatus: "stopped", // stopped | connecting | running | error
  go2rtcError: "",
  lastError: "",
  detectorError: "",
  startedAt: null,
  lastFrameAt: null,
  detectorModel: "",
  detectorInputSize: "",
  detectFpsActual: 0,
  inferMs: 0
};

let go2rtcProc = null;
let go2rtcFfmpegFailures = 0;
let ffmpegProc = null;
let detectorProc = null;
let detectorReady = false;
let detectorBusy = false;
let lastDetectSentAt = 0;
let restartGo2rtcTimer = null;
let restartFfmpegTimer = null;
let restartDetectorTimer = null;
let intentionalStop = false;

const mjpegClients = new Set();
const sseClients = new Set();
let latestBoxes = [];

function broadcastSse(payload) {
  const data = `data: ${JSON.stringify(payload)}\n\n`;
  for (const res of sseClients) {
    try {
      res.write(data);
    } catch (_) {
      sseClients.delete(res);
    }
  }
}

function maybeSendFrameToDetector(jpegBuf) {
  if (!detectorProc || !detectorReady || detectorBusy) return;
  const stdin = detectorProc.stdin;
  if (!stdin || stdin.destroyed || !stdin.writable || stdin.writableNeedDrain) return;

  const detectFps = Math.min(20, Math.max(1, Number(config.detectFps) || 8));
  const minInterval = 1000 / detectFps;
  const now = Date.now();
  if (now - lastDetectSentAt < minInterval) return;

  lastDetectSentAt = now;
  detectorBusy = true;
  const header = Buffer.allocUnsafe(4);
  header.writeUInt32BE(jpegBuf.length, 0);
  try {
    stdin.write(header);
    stdin.write(jpegBuf);
  } catch (_) {
    detectorBusy = false;
  }
}

const CRLF = Buffer.from("\r\n");

function broadcastJpegFrame(jpegBuf) {
  streamState.lastFrameAt = Date.now();
  if (streamState.status !== "running") {
    streamState.status = "running";
  }
  if (mjpegClients.size > 0) {
    const header = Buffer.from(
      `--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${jpegBuf.length}\r\n\r\n`
    );
    const packet = Buffer.concat([header, jpegBuf, CRLF]);
    for (const res of mjpegClients) {
      if (res.writableNeedDrain || (res.socket && res.socket.writableLength > 64 * 1024)) continue;
      try {
        res.write(packet);
      } catch (_) {
        mjpegClients.delete(res);
      }
    }
  }
  maybeSendFrameToDetector(jpegBuf);
}

function stopChild(proc) {
  return new Promise((resolve) => {
    if (!proc) return resolve();
    const timer = setTimeout(() => {
      try { proc.kill("SIGKILL"); } catch (_) {}
    }, 3000);
    proc.once("exit", () => {
      clearTimeout(timer);
      resolve();
    });
    try {
      proc.kill("SIGTERM");
    } catch (_) {
      clearTimeout(timer);
      resolve();
    }
  });
}

async function stopAll() {
  intentionalStop = true;
  if (restartGo2rtcTimer) { clearTimeout(restartGo2rtcTimer); restartGo2rtcTimer = null; }
  if (restartFfmpegTimer) { clearTimeout(restartFfmpegTimer); restartFfmpegTimer = null; }
  if (restartDetectorTimer) { clearTimeout(restartDetectorTimer); restartDetectorTimer = null; }

  const g = go2rtcProc;
  const f = ffmpegProc;
  const d = detectorProc;
  go2rtcProc = null;
  ffmpegProc = null;
  detectorProc = null;

  await Promise.all([stopChild(f), stopChild(d), stopChild(g)]);
  detectorReady = false;
  detectorBusy = false;
  streamState.status = "stopped";
  streamState.go2rtcStatus = "stopped";
  streamState.detectorStatus = "stopped";
  latestBoxes = [];
}

function writeGo2rtcConfig() {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  const rawRtsp = config.rtspUrl.trim();
  // Disable backchannel & prefer TCP for broad IP camera compatibility
  const rtspWithOpts = rawRtsp.includes("#") ? rawRtsp : `${rawRtsp}#backchannel=0`;
  const yaml = [
    "api:",
    `  listen: "${GO2RTC_API_HOST}:${GO2RTC_API_PORT}"`,
    "rtsp:",
    `  listen: "${GO2RTC_API_HOST}:${GO2RTC_RTSP_PORT}"`,
    "webrtc:",
    '  listen: ""',
    "log:",
    "  level: warn",
    "streams:",
    `  ${GO2RTC_STREAM_NAME}:`,
    `    - ${JSON.stringify(rtspWithOpts)}`,
    ""
  ].join("\n");
  fs.writeFileSync(GO2RTC_CONFIG_PATH, yaml, "utf8");
}

function waitForGo2rtcApi(timeoutMs = 3500) {
  const started = Date.now();
  return new Promise((resolve) => {
    function attempt() {
      const req = http.get(
        { host: GO2RTC_API_HOST, port: GO2RTC_API_PORT, path: "/api", timeout: 400 },
        (res) => {
          res.resume();
          resolve(res.statusCode >= 200 && res.statusCode < 500);
        }
      );
      req.on("error", () => {
        if (Date.now() - started >= timeoutMs) return resolve(false);
        setTimeout(attempt, 200);
      });
      req.on("timeout", () => {
        req.destroy();
      });
    }
    attempt();
  });
}

async function startGo2rtc() {
  if (restartGo2rtcTimer) { clearTimeout(restartGo2rtcTimer); restartGo2rtcTimer = null; }
  const bin = resolveGo2rtcBin();
  streamState.go2rtcAvailable = Boolean(bin);
  if (!bin || !config.streamEnabled || !config.rtspUrl.trim()) {
    streamState.mode = "mjpeg";
    streamState.go2rtcStatus = "stopped";
    return false;
  }
  if (go2rtcProc) {
    streamState.mode = "go2rtc";
    return true;
  }

  writeGo2rtcConfig();
  streamState.mode = "go2rtc";
  streamState.go2rtcStatus = "connecting";
  streamState.go2rtcError = "";

  const proc = spawn(bin, ["-config", GO2RTC_CONFIG_PATH], { stdio: ["ignore", "ignore", "pipe"] });
  go2rtcProc = proc;

  let stderrBuf = "";
  proc.stderr.on("data", (chunk) => {
    stderrBuf = (stderrBuf + chunk.toString()).slice(-1000);
  });

  proc.on("exit", (code, signal) => {
    if (go2rtcProc === proc) go2rtcProc = null;
    if (intentionalStop) {
      streamState.go2rtcStatus = "stopped";
      return;
    }
    streamState.go2rtcStatus = "error";
    streamState.go2rtcError = stderrBuf.trim().split("\n").slice(-2).join(" | ") || `go2rtc exit (${code || signal})`;
    streamState.mode = "mjpeg";
    if (config.streamEnabled && config.rtspUrl.trim()) {
      restartGo2rtcTimer = setTimeout(async () => {
        const ok = await startGo2rtc();
        if (ok && ffmpegProc) {
          const old = ffmpegProc;
          ffmpegProc = null;
          await stopChild(old);
          startFfmpeg();
        }
      }, 5000);
    }
  });

  const ready = await waitForGo2rtcApi(3500);
  if (ready && go2rtcProc === proc) {
    streamState.go2rtcStatus = "running";
    streamState.status = "running";
    return true;
  }
  streamState.mode = "mjpeg";
  return false;
}

function startFfmpeg() {
  if (restartFfmpegTimer) { clearTimeout(restartFfmpegTimer); restartFfmpegTimer = null; }
  if (!config.streamEnabled || !config.rtspUrl.trim() || ffmpegProc) return;

  intentionalStop = false;
  if (streamState.mode !== "go2rtc") {
    streamState.status = "connecting";
  }
  streamState.lastError = "";
  streamState.startedAt = new Date().toISOString();

  // When go2rtc handles live H.264 passthrough, pull video-only from local restream at low FPS strictly for AI.
  // If local restream fails (e.g. 400 Bad Request), automatically fall back to direct camera RTSP.
  const usingGo2rtc = Boolean(
    go2rtcProc &&
    streamState.mode === "go2rtc" &&
    streamState.go2rtcStatus === "running" &&
    go2rtcFfmpegFailures < 5
  );
  const inputUrl = usingGo2rtc
    ? `rtsp://${GO2RTC_API_HOST}:${GO2RTC_RTSP_PORT}/${GO2RTC_STREAM_NAME}?video`
    : config.rtspUrl.trim();
  const targetDetectFps = Math.min(10, Math.max(1, Number(config.detectFps) || 4));
  const fps = usingGo2rtc
    ? Math.max(2, Math.min(3, targetDetectFps))
    : Math.min(25, Math.max(5, Number(config.streamFps) || 12));
  const jpegQ = usingGo2rtc ? "3" : "4";
  const maxScaleW = 1280;
  const scaleFlags = "bilinear";

  const args = [
    "-hide_banner",
    "-loglevel", "warning",
    "-rtsp_transport", "tcp",
    "-timeout", "10000000",
    "-analyzeduration", "200000",
    "-probesize", "131072",
    "-fflags", "+nobuffer+discardcorrupt+flush_packets",
    "-avioflags", "direct",
    "-flags", "low_delay",
    "-max_delay", "0",
    "-reorder_queue_size", "0",
    "-threads", String(os.cpus().length <= 4 ? 2 : 4),
    "-i", inputUrl,
    "-an",
    "-vf", `fps=${fps},scale='min(${maxScaleW},iw)':-2:flags=${scaleFlags}`,
    "-f", "image2pipe",
    "-vcodec", "mjpeg",
    "-q:v", jpegQ,
    "-flush_packets", "1",
    "pipe:1"
  ];

  const proc = spawn("ffmpeg", args, { stdio: ["ignore", "pipe", "pipe"] });
  ffmpegProc = proc;

  let buf = Buffer.alloc(0);
  const SOI = Buffer.from([0xff, 0xd8]);
  const EOI = Buffer.from([0xff, 0xd9]);

  proc.stdout.on("data", (chunk) => {
    buf = buf.length > 0 ? Buffer.concat([buf, chunk]) : chunk;
    if (buf.length > 2 * 1024 * 1024) {
      buf = Buffer.alloc(0);
      return;
    }
    let latestFrame = null;
    while (true) {
      const start = buf.indexOf(SOI);
      if (start === -1) {
        buf = Buffer.alloc(0);
        break;
      }
      const end = buf.indexOf(EOI, start + 2);
      if (end === -1) {
        if (start > 0) buf = buf.subarray(start);
        break;
      }
      latestFrame = buf.subarray(start, end + 2);
      buf = buf.subarray(end + 2);
    }
    if (latestFrame) {
      broadcastJpegFrame(latestFrame);
    }
  });

  let stderrBuf = "";
  proc.stderr.on("data", (chunk) => {
    stderrBuf = (stderrBuf + chunk.toString()).slice(-1500);
  });

  proc.on("exit", (code, signal) => {
    if (ffmpegProc === proc) ffmpegProc = null;
    latestBoxes = [];
    broadcastSse({ type: "frame", boxes: [] });
    if (intentionalStop) {
      streamState.status = "stopped";
      return;
    }
    const errText = stderrBuf.trim().split("\n").slice(-2).join(" | ") || `FFmpeg exit (${code || signal})`;
    if (usingGo2rtc && /(400 Bad Request|404 Not Found|Connection refused|Server returned [45]\d\d)/i.test(errText)) {
      go2rtcFfmpegFailures += 1;
      console.warn("go2rtc restream rejected FFmpeg, falling back to direct RTSP:", errText);
      if (config.streamEnabled && config.rtspUrl.trim()) {
        restartFfmpegTimer = setTimeout(startFfmpeg, 1000);
        return;
      }
    }
    streamState.status = "error";
    streamState.lastError = errText;
    if (config.streamEnabled && config.rtspUrl.trim()) {
      restartFfmpegTimer = setTimeout(startFfmpeg, 4000);
    }
  });
}

function startDetector() {
  if (restartDetectorTimer) { clearTimeout(restartDetectorTimer); restartDetectorTimer = null; }
  if (!config.streamEnabled || !config.detectorEnabled || !config.rtspUrl.trim() || detectorProc) return;

  const modelPath = resolveModelPath(config.modelSize || "auto");
  if (!fs.existsSync(VENV_PYTHON) || !fs.existsSync(modelPath)) {
    streamState.detectorStatus = "error";
    streamState.detectorError = !fs.existsSync(modelPath)
      ? "Model AI (yolov8n.onnx) belum tersedia"
      : "Python venv belum siap";
    return;
  }

  streamState.detectorStatus = "loading";
  streamState.detectorError = "";
  streamState.detectorModel = path.basename(modelPath);
  streamState.detectorInputSize = "";
  streamState.detectFpsActual = 0;
  streamState.inferMs = 0;
  detectorReady = false;
  detectorBusy = false;
  lastDetectSentAt = 0;

  const detectFps = Math.min(20, Math.max(1, Number(config.detectFps) || 4));
  // Reserve cores for FFmpeg/Node on 4-core SBCs (e.g. Orange Pi Zero 3) so live stream stays smooth
  const ortThreads = os.cpus().length <= 4 ? 2 : Math.min(4, os.cpus().length - 1);
  const proc = spawn(VENV_PYTHON, [DETECTOR_SCRIPT], {
    env: {
      ...process.env,
      INPUT_MODE: "stdin",
      RTSP_URL: config.rtspUrl.trim(),
      MODEL_PATH: modelPath,
      DETECT_FPS: String(detectFps),
      ORT_THREADS: String(ortThreads),
      MOTION_GATE: "1",
      FACE_CAPTURE_ENABLED: config.faceCaptureEnabled ? "1" : "0",
      LINE_ORIENTATION: config.lineOrientation || "horizontal",
      LINE_POSITION: String(config.linePosition ?? 0.5),
      CONF_THRESHOLD: String(config.confThreshold ?? 0.35),
      IGNORE_BOTTOM_RATIO: String(config.ignoreBottomRatio ?? 0.18)
    },
    stdio: ["pipe", "pipe", "pipe"]
  });
  detectorProc = proc;
  proc.stdin.on("error", () => {});

  let lineBuf = "";
  proc.stdout.on("data", (chunk) => {
    lineBuf += chunk.toString();
    const lines = lineBuf.split("\n");
    lineBuf = lines.pop() || "";

    for (const line of lines) {
      if (!line.trim()) continue;
      try {
        const msg = JSON.parse(line);
        if (msg.type === "ready") {
          detectorReady = true;
          detectorBusy = false;
          streamState.detectorStatus = "running";
          if (Array.isArray(msg.inputSize) && msg.inputSize.length === 2) {
            streamState.detectorInputSize = `${msg.inputSize[0]}x${msg.inputSize[1]}`;
          }
          if (msg.model) {
            streamState.detectorModel = msg.model;
          }
        } else if (msg.type === "error") {
          detectorBusy = false;
          streamState.detectorStatus = "error";
          streamState.detectorError = msg.message || "Detector error";
        } else if (msg.type === "detections") {
          detectorBusy = false;
          streamState.detectorStatus = "running";
          if (!msg.skipped) {
            if (typeof msg.detectFps === "number") streamState.detectFpsActual = msg.detectFps;
            if (typeof msg.inferMs === "number") streamState.inferMs = msg.inferMs;
          }
          latestBoxes = msg.boxes || [];
          let changed = false;
          let peopleChanged = false;
          for (const ev of msg.events || []) {
            if (counts[ev.direction] && counts[ev.direction][ev.label] !== undefined) {
              counts[ev.direction][ev.label] += 1;
              changed = true;
            }
            if (config.faceCaptureEnabled && ev.label === "orang" && ev.snapshot) {
              recentPeople.unshift({
                id: nextPersonCaptureId++,
                direction: ev.direction,
                directionLabel: ev.direction === "arah1" ? (config.arah1Label || "Masuk") : (config.arah2Label || "Keluar"),
                timeWib: getWibTimeString(),
                cropType: ev.cropType || "head",
                snapshot: ev.snapshot
              });
              if (recentPeople.length > MAX_RECENT_PEOPLE) {
                recentPeople.length = MAX_RECENT_PEOPLE;
              }
              peopleChanged = true;
            }
          }
          if (changed) {
            try { historyStore.upsertDay(counts.dateWib, counts); } catch (_) {}
          }
          broadcastSse({
            type: "frame",
            boxes: latestBoxes,
            detectFpsActual: streamState.detectFpsActual,
            inferMs: streamState.inferMs,
            counts: changed ? counts : undefined,
            recentPeople: peopleChanged ? recentPeople : undefined
          });
        }
      } catch (_) {}
    }
  });

  let stderrBuf = "";
  proc.stderr.on("data", (chunk) => {
    stderrBuf = (stderrBuf + chunk.toString()).slice(-1500);
  });

  proc.on("exit", (code, signal) => {
    if (detectorProc === proc) {
      detectorProc = null;
      detectorReady = false;
      detectorBusy = false;
    }
    latestBoxes = [];
    if (intentionalStop) {
      streamState.detectorStatus = "stopped";
      return;
    }
    streamState.detectorStatus = "error";
    if (!streamState.detectorError) {
      streamState.detectorError = stderrBuf.trim().split("\n").slice(-2).join(" | ") || `Detector exit (${code || signal})`;
    }
    if (config.streamEnabled && config.detectorEnabled && config.rtspUrl.trim()) {
      restartDetectorTimer = setTimeout(startDetector, 5000);
    }
  });
}

async function restartAll() {
  await stopAll();
  intentionalStop = false;
  go2rtcFfmpegFailures = 0;
  await startGo2rtc();
  startFfmpeg();
  startDetector();
}

function maskRtspUrl(rawUrl) {
  if (!rawUrl) return "";
  return rawUrl.replace(/(\/\/[^:]+:)([^@]+)(@)/, "$1******$3");
}

// Accurate CPU usage % from /proc/stat (matching CasaOS / top)
let prevCpuSnap = null;
let currentCpuPercent = 0;

function readProcStatCpu() {
  try {
    const line = fs.readFileSync("/proc/stat", "utf8").split("\n")[0];
    const parts = line.trim().split(/\s+/).slice(1).map(Number);
    const idle = (parts[3] || 0) + (parts[4] || 0); // idle + iowait
    const total = parts.reduce((acc, n) => acc + (n || 0), 0);
    return { idle, total };
  } catch (_) {
    return null;
  }
}

prevCpuSnap = readProcStatCpu();
setInterval(() => {
  const cur = readProcStatCpu();
  if (cur && prevCpuSnap) {
    const totalDiff = cur.total - prevCpuSnap.total;
    const idleDiff = cur.idle - prevCpuSnap.idle;
    if (totalDiff > 0) {
      currentCpuPercent = Math.max(0, Math.min(100, Math.round(((totalDiff - idleDiff) / totalDiff) * 100)));
    }
  }
  if (cur) prevCpuSnap = cur;
}, 2000);

function sendJson(res, status, data) {
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store"
  });
  res.end(JSON.stringify(data));
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    let data = "";
    req.on("data", (chunk) => {
      data += chunk;
      if (data.length > 512 * 1024) reject(new Error("Payload too large"));
    });
    req.on("end", () => {
      try {
        resolve(data ? JSON.parse(data) : {});
      } catch (_) {
        reject(new Error("Invalid JSON"));
      }
    });
    req.on("error", reject);
  });
}

const server = http.createServer(async (req, res) => {
  const reqUrl = new URL(req.url, `http://${req.headers.host || "localhost"}`);
  const pathname = reqUrl.pathname;

  try {
    // Public assets (favicon)
    if (req.method === "GET" && (pathname === "/favicon.png" || pathname === "/favicon.ico")) {
      const iconPath = path.join(PUBLIC_DIR, "favicon.png");
      if (fs.existsSync(iconPath)) {
        res.writeHead(200, {
          "Content-Type": "image/png",
          "Cache-Control": "public, max-age=86400"
        });
        return res.end(fs.readFileSync(iconPath));
      }
      res.writeHead(204);
      return res.end();
    }

    // Login page (public)
    if (req.method === "GET" && pathname === "/login") {
      if (getValidSession(req, false)) {
        res.writeHead(302, { Location: "/" });
        return res.end();
      }
      const loginPath = path.join(PUBLIC_DIR, "login.html");
      const content = fs.readFileSync(loginPath);
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" });
      return res.end(content);
    }

    // Auth endpoints (public)
    if (req.method === "POST" && pathname === "/api/auth/login") {
      const body = await readJsonBody(req);
      const creds = getAuthCredentials();
      const userOk = safeEqual(body.username || "", creds.user);
      const passOk = safeEqual(body.password || "", creds.pass);
      if (!userOk || !passOk) {
        return sendJson(res, 401, { ok: false, error: "Username atau password salah." });
      }
      const token = crypto.randomBytes(32).toString("hex");
      const now = Date.now();
      sessions.set(token, { user: creds.user, createdAt: now, lastActivity: now });
      setSessionCookie(res, token);
      return sendJson(res, 200, { ok: true, user: creds.user, expiresAt: now + SESSION_IDLE_TIMEOUT_MS });
    }

    if (req.method === "POST" && pathname === "/api/auth/logout") {
      const cookies = parseCookies(req);
      const token = cookies[SESSION_COOKIE];
      if (token) sessions.delete(token);
      clearSessionCookie(res);
      return sendJson(res, 200, { ok: true });
    }

    // Protected dashboard page
    if (req.method === "GET" && (pathname === "/" || pathname === "/index.html")) {
      if (!getValidSession(req, false)) {
        const hadCookie = Boolean(parseCookies(req)[SESSION_COOKIE]);
        res.writeHead(302, { Location: hadCookie ? "/login?reason=expired" : "/login" });
        return res.end();
      }
      const htmlPath = path.join(PUBLIC_DIR, "index.html");
      const content = fs.readFileSync(htmlPath);
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" });
      return res.end(content);
    }

    // All remaining API/stream endpoints require a valid session.
    // Background reads/streams do NOT extend lastActivity so true 6h idle auto-logout works.
    const isPassiveRoute =
      pathname === "/stream/mjpeg" ||
      pathname === "/api/events" ||
      pathname === "/api/status" ||
      pathname === "/api/history" ||
      pathname === "/api/auth/me";
    const session = getValidSession(req, !isPassiveRoute);
    if (!session) {
      return sendJson(res, 401, { ok: false, error: "Unauthorized" });
    }

    if (req.method === "GET" && pathname === "/api/auth/me") {
      return sendJson(res, 200, {
        ok: true,
        user: session.user,
        lastActivity: session.lastActivity,
        expiresAt: session.lastActivity + SESSION_IDLE_TIMEOUT_MS
      });
    }

    if (req.method === "POST" && pathname === "/api/auth/ping") {
      return sendJson(res, 200, {
        ok: true,
        expiresAt: session.lastActivity + SESSION_IDLE_TIMEOUT_MS
      });
    }

    // Realtime MJPEG stream (fallback / zero storage)
    if (req.method === "GET" && pathname === "/stream/mjpeg") {
      if (req.socket) req.socket.setNoDelay(true);
      res.writeHead(200, {
        "Content-Type": "multipart/x-mixed-replace; boundary=frame",
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no"
      });
      mjpegClients.add(res);
      req.on("close", () => mjpegClients.delete(res));
      return;
    }

    // Realtime SSE for bounding boxes + 2-way counts
    if (req.method === "GET" && pathname === "/api/events") {
      if (req.socket) req.socket.setNoDelay(true);
      res.writeHead(200, {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no"
      });
      res.write(`data: ${JSON.stringify({ type: "init", counts, boxes: latestBoxes, recentPeople })}\n\n`);
      sseClients.add(res);
      req.on("close", () => sseClients.delete(res));
      return;
    }

    if (req.method === "GET" && pathname === "/api/history") {
      const days = Math.min(365, Math.max(1, Number(reqUrl.searchParams.get("days")) || 30));
      return sendJson(res, 200, {
        ok: true,
        backend: historyStore.backend,
        file: path.basename(historyStore.filePath),
        arah1Label: config.arah1Label || "Masuk",
        arah2Label: config.arah2Label || "Keluar",
        rows: historyStore.getHistory(days)
      });
    }

    if (req.method === "DELETE" && pathname === "/api/history") {
      historyStore.clearHistory();
      historyStore.upsertDay(counts.dateWib, counts);
      return sendJson(res, 200, { ok: true });
    }

    if (req.method === "GET" && pathname === "/api/status") {
      const totalMem = os.totalmem();
      const freeMem = os.freemem();
      return sendJson(res, 200, {
        cameraName: config.cameraName,
        rtspConfigured: Boolean(config.rtspUrl && config.rtspUrl.trim()),
        rtspMasked: maskRtspUrl(config.rtspUrl),
        faceCaptureEnabled: Boolean(config.faceCaptureEnabled),
        showAiPerf: Boolean(config.showAiPerf),
        modelSize: config.modelSize || "auto",
        availableModels: getAvailableModels(),
        historyBackend: historyStore.backend,
        wibTime: `${getWibDateString()} ${getWibTimeString()} WIB`,
        stream: { ...streamState },
        counts,
        line: {
          orientation: config.lineOrientation,
          position: config.linePosition,
          arah1Label: config.arah1Label,
          arah2Label: config.arah2Label,
          ignoreBottomRatio: config.ignoreBottomRatio ?? 0.18
        },
        system: {
          cpuPercent: currentCpuPercent,
          loadAvg: os.loadavg().map((n) => Number(n.toFixed(2))),
          memory: { total: totalMem, used: totalMem - freeMem }
        }
      });
    }

    if (req.method === "GET" && pathname === "/api/config") {
      const safeCfg = { ...config };
      delete safeCfg.authPass;
      safeCfg.authUser = config.authUser || "admin";
      safeCfg.authPassConfigured = true;
      safeCfg.availableModels = getAvailableModels();
      return sendJson(res, 200, safeCfg);
    }

    if (req.method === "POST" && pathname === "/api/config") {
      const body = await readJsonBody(req);
      const nextAuthUser = String(body.authUser ?? config.authUser ?? "admin").trim().slice(0, 60) || "admin";
      const nextAuthPass = (typeof body.authPass === "string" && body.authPass.length > 0)
        ? body.authPass.slice(0, 128)
        : (config.authPass || "admin123");
      config = {
        cameraName: String(body.cameraName || "Kamera Utama").trim().slice(0, 60),
        rtspUrl: String(body.rtspUrl || "").trim(),
        onvifHost: String(body.onvifHost ?? config.onvifHost ?? "192.168.1.15").trim().slice(0, 100),
        onvifPort: String(body.onvifPort ?? config.onvifPort ?? "").trim().slice(0, 10),
        onvifUser: String(body.onvifUser ?? config.onvifUser ?? "").trim().slice(0, 60),
        onvifPass: String(body.onvifPass ?? config.onvifPass ?? "").slice(0, 100),
        authUser: nextAuthUser,
        authPass: nextAuthPass,
        streamEnabled: Boolean(body.streamEnabled),
        detectorEnabled: body.detectorEnabled !== false,
        faceCaptureEnabled: body.faceCaptureEnabled !== false,
        showAiPerf: Boolean(body.showAiPerf),
        modelSize: ["auto", "320", "640"].includes(body.modelSize) ? body.modelSize : "auto",
        streamFps: Math.min(25, Math.max(5, Number(body.streamFps) || 20)),
        detectFps: Math.min(20, Math.max(1, Number(body.detectFps) || 8)),
        lineOrientation: body.lineOrientation === "vertical" ? "vertical" : "horizontal",
        linePosition: Math.min(0.9, Math.max(0.1, Number(body.linePosition) || 0.5)),
        arah1Label: String(body.arah1Label || "Masuk").trim().slice(0, 24),
        arah2Label: String(body.arah2Label || "Keluar").trim().slice(0, 24),
        confThreshold: Math.min(0.9, Math.max(0.15, Number(body.confThreshold) || 0.35)),
        ignoreBottomRatio: Math.min(0.5, Math.max(0.0, Number(body.ignoreBottomRatio ?? config.ignoreBottomRatio ?? 0.18) || 0))
      };
      saveConfig(config);
      await restartAll();
      const safeCfg = { ...config };
      delete safeCfg.authPass;
      safeCfg.authPassConfigured = true;
      return sendJson(res, 200, { ok: true, config: safeCfg });
    }

    if (req.method === "POST" && pathname === "/api/counter/reset") {
      resetCounts("manual");
      return sendJson(res, 200, { ok: true, counts });
    }

    if (req.method === "GET" && pathname === "/api/onvif/discover") {
      const devices = await discoverOnvif(2500);
      return sendJson(res, 200, { ok: true, devices });
    }

    if (req.method === "POST" && pathname === "/api/onvif/probe") {
      const body = await readJsonBody(req);
      try {
        const result = await probeOnvif({
          host: body.host ?? config.onvifHost,
          port: body.port ?? config.onvifPort,
          username: body.username ?? config.onvifUser,
          password: body.password ?? config.onvifPass
        });
        return sendJson(res, 200, { ok: true, ...result });
      } catch (err) {
        return sendJson(res, 200, { ok: false, error: err.message });
      }
    }

    if (req.method === "POST" && pathname === "/api/test-rtsp") {
      const body = await readJsonBody(req);
      const rtspUrl = String(body.rtspUrl || config.rtspUrl || "").trim();
      if (!rtspUrl || (!rtspUrl.startsWith("rtsp://") && !rtspUrl.startsWith("rtsps://"))) {
        return sendJson(res, 400, { ok: false, error: "URL harus diawali rtsp:// atau rtsps://" });
      }
      execFile(
        "ffprobe",
        [
          "-v", "error",
          "-rtsp_transport", "tcp",
          "-timeout", "5000000",
          "-show_entries", "stream=codec_type,codec_name,width,height",
          "-of", "json",
          rtspUrl
        ],
        { timeout: 10000 },
        (err, stdout, stderr) => {
          if (err) {
            return sendJson(res, 200, { ok: false, error: (stderr || err.message).trim() });
          }
          try {
            const parsed = JSON.parse(stdout || "{}");
            return sendJson(res, 200, { ok: true, streams: parsed.streams || [] });
          } catch (_) {
            return sendJson(res, 200, { ok: true, streams: [] });
          }
        }
      );
      return;
    }

    if (req.method === "POST" && pathname === "/api/stream/restart") {
      await restartAll();
      return sendJson(res, 200, { ok: true });
    }
    if (req.method === "POST" && pathname === "/api/stream/stop") {
      config.streamEnabled = false;
      saveConfig(config);
      await stopAll();
      return sendJson(res, 200, { ok: true });
    }
    if (req.method === "POST" && pathname === "/api/stream/start") {
      config.streamEnabled = true;
      saveConfig(config);
      intentionalStop = false;
      await startGo2rtc();
      startFfmpeg();
      startDetector();
      return sendJson(res, 200, { ok: true });
    }

    res.writeHead(404);
    res.end("Not Found");
  } catch (err) {
    console.error("Request error:", err);
    sendJson(res, 500, { error: err.message || "Internal server error" });
  }
});

// Authenticated WebSocket proxy for go2rtc MSE/H.264 passthrough (keeps go2rtc on localhost:1984)
server.on("upgrade", (req, clientSocket, head) => {
  try {
    const reqUrl = new URL(req.url, `http://${req.headers.host || "localhost"}`);
    if (!reqUrl.pathname.startsWith("/go2rtc/api/ws")) {
      clientSocket.destroy();
      return;
    }
    if (!getValidSession(req, false) || !go2rtcProc) {
      clientSocket.write("HTTP/1.1 401 Unauthorized\r\n\r\n");
      clientSocket.destroy();
      return;
    }
    const targetPath = reqUrl.pathname.replace(/^\/go2rtc/, "") + reqUrl.search;
    const upstream = net.connect(GO2RTC_API_PORT, GO2RTC_API_HOST, () => {
      const lines = [
        `${req.method} ${targetPath} HTTP/1.1`,
        `Host: ${GO2RTC_API_HOST}:${GO2RTC_API_PORT}`
      ];
      for (const [k, v] of Object.entries(req.headers)) {
        const lower = k.toLowerCase();
        // Strip cookie & mismatched Origin so go2rtc doesn't reject proxied WS with 403
        if (lower === "host" || lower === "cookie" || lower === "origin") continue;
        lines.push(`${k}: ${Array.isArray(v) ? v.join(", ") : v}`);
      }
      lines.push("", "");
      upstream.write(lines.join("\r\n"));
      if (head && head.length) upstream.write(head);
      upstream.pipe(clientSocket);
      clientSocket.pipe(upstream);
    });
    upstream.on("error", () => clientSocket.destroy());
    clientSocket.on("error", () => upstream.destroy());
  } catch (_) {
    clientSocket.destroy();
  }
});

server.listen(PORT, "0.0.0.0", async () => {
  console.log(`CCTV Realtime Counter running at http://0.0.0.0:${PORT}`);
  await startGo2rtc();
  startFfmpeg();
  startDetector();
});

async function shutdown() {
  await stopAll();
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 2000);
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
