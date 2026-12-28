const fs = require("fs");
const path = require("path");

/**
 * Lightweight daily traffic history store for Orange Pi Zero 3.
 * Uses built-in Node.js SQLite (`node:sqlite`, Node 22+) storing to `data/history.db`.
 * Falls back cleanly to atomic JSON (`data/history.json`) on Node 18/20 without native build deps.
 */
function createHistoryStore(dataDir) {
  fs.mkdirSync(dataDir, { recursive: true });
  const dbPath = path.join(dataDir, "history.db");
  const jsonPath = path.join(dataDir, "history.json");

  let sqliteDb = null;
  let backend = "json";

  try {
    const { DatabaseSync } = require("node:sqlite");
    sqliteDb = new DatabaseSync(dbPath);
    sqliteDb.exec(`
      CREATE TABLE IF NOT EXISTS daily_counts (
        date_wib TEXT PRIMARY KEY,
        orang_arah1 INTEGER NOT NULL DEFAULT 0,
        orang_arah2 INTEGER NOT NULL DEFAULT 0,
        mobil_arah1 INTEGER NOT NULL DEFAULT 0,
        mobil_arah2 INTEGER NOT NULL DEFAULT 0,
        motor_arah1 INTEGER NOT NULL DEFAULT 0,
        motor_arah2 INTEGER NOT NULL DEFAULT 0,
        hewan_arah1 INTEGER NOT NULL DEFAULT 0,
        hewan_arah2 INTEGER NOT NULL DEFAULT 0,
        total INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL
      );
    `);
    try { sqliteDb.exec("ALTER TABLE daily_counts ADD COLUMN hewan_arah1 INTEGER NOT NULL DEFAULT 0"); } catch (_) {}
    try { sqliteDb.exec("ALTER TABLE daily_counts ADD COLUMN hewan_arah2 INTEGER NOT NULL DEFAULT 0"); } catch (_) {}
    backend = "sqlite";
  } catch (_) {
    sqliteDb = null;
    backend = "json";
  }

  function normalizeRow(dateWib, counts) {
    const o1 = Number(counts?.arah1?.orang) || 0;
    const o2 = Number(counts?.arah2?.orang) || 0;
    const c1 = Number(counts?.arah1?.mobil) || 0;
    const c2 = Number(counts?.arah2?.mobil) || 0;
    const m1 = Number(counts?.arah1?.motor) || 0;
    const m2 = Number(counts?.arah2?.motor) || 0;
    const h1 = Number(counts?.arah1?.hewan) || 0;
    const h2 = Number(counts?.arah2?.hewan) || 0;
    return {
      date_wib: dateWib,
      orang_arah1: o1,
      orang_arah2: o2,
      mobil_arah1: c1,
      mobil_arah2: c2,
      motor_arah1: m1,
      motor_arah2: m2,
      hewan_arah1: h1,
      hewan_arah2: h2,
      total: o1 + o2 + c1 + c2 + m1 + m2 + h1 + h2,
      updated_at: new Date().toISOString()
    };
  }

  function readJsonAll() {
    try {
      if (!fs.existsSync(jsonPath)) return {};
      const parsed = JSON.parse(fs.readFileSync(jsonPath, "utf8"));
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch (_) {
      return {};
    }
  }

  function writeJsonAll(map) {
    const tmp = `${jsonPath}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(map, null, 2), "utf8");
    fs.renameSync(tmp, jsonPath);
  }

  function upsertDay(dateWib, counts) {
    if (!dateWib) return;
    const row = normalizeRow(dateWib, counts);
    if (sqliteDb) {
      const stmt = sqliteDb.prepare(`
        INSERT INTO daily_counts (
          date_wib, orang_arah1, orang_arah2,
          mobil_arah1, mobil_arah2, motor_arah1, motor_arah2,
          hewan_arah1, hewan_arah2,
          total, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(date_wib) DO UPDATE SET
          orang_arah1 = excluded.orang_arah1,
          orang_arah2 = excluded.orang_arah2,
          mobil_arah1 = excluded.mobil_arah1,
          mobil_arah2 = excluded.mobil_arah2,
          motor_arah1 = excluded.motor_arah1,
          motor_arah2 = excluded.motor_arah2,
          hewan_arah1 = excluded.hewan_arah1,
          hewan_arah2 = excluded.hewan_arah2,
          total = excluded.total,
          updated_at = excluded.updated_at
      `);
      stmt.run(
        row.date_wib,
        row.orang_arah1,
        row.orang_arah2,
        row.mobil_arah1,
        row.mobil_arah2,
        row.motor_arah1,
        row.motor_arah2,
        row.hewan_arah1,
        row.hewan_arah2,
        row.total,
        row.updated_at
      );
      return;
    }
    const map = readJsonAll();
    map[dateWib] = row;
    writeJsonAll(map);
  }

  function getDay(dateWib) {
    if (!dateWib) return null;
    if (sqliteDb) {
      const stmt = sqliteDb.prepare("SELECT * FROM daily_counts WHERE date_wib = ?");
      return stmt.get(dateWib) || null;
    }
    const map = readJsonAll();
    return map[dateWib] || null;
  }

  function getHistory(limit = 30) {
    const safeLimit = Math.max(1, Math.min(365, Number(limit) || 30));
    if (sqliteDb) {
      const stmt = sqliteDb.prepare(
        "SELECT * FROM daily_counts ORDER BY date_wib DESC LIMIT ?"
      );
      return stmt.all(safeLimit);
    }
    const map = readJsonAll();
    return Object.values(map)
      .sort((a, b) => String(b.date_wib).localeCompare(String(a.date_wib)))
      .slice(0, safeLimit);
  }

  function clearHistory() {
    if (sqliteDb) {
      sqliteDb.exec("DELETE FROM daily_counts");
      return;
    }
    writeJsonAll({});
  }

  return {
    backend,
    filePath: backend === "sqlite" ? dbPath : jsonPath,
    upsertDay,
    getDay,
    getHistory,
    clearHistory
  };
}

module.exports = { createHistoryStore };
