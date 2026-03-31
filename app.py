"""
Heart Health Monitor - ESP8266 → Python → Web Dashboard
New in this version:
  • Training progress broadcast (step-by-step phases with %)
  • Countdown to next training trigger
  • /api/reset — saves pre_reset_snapshot.json BEFORE wiping
"""

import os, json, time, shutil, threading
import requests
import numpy as np
import pandas as pd
from datetime import datetime
from collections import deque
from flask import Flask, render_template, jsonify, send_from_directory
from flask_socketio import SocketIO
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
ESP8266_IP     = "192.168.1.17"   # ← real IP or simulator
POLL_INTERVAL  = 3.0
LOG_FILE       = "data/readings.csv"
SNAPSHOT_FILE  = "data/pre_reset_snapshot.json"
MODEL_HLT      = "models/rf_health.pkl"
MODEL_IMP      = "models/rf_improve.pkl"
SCALER_FILE    = "models/scaler.pkl"
MIN_ROWS_TRAIN = 30
RETRAIN_EVERY  = 60

app = Flask(__name__)
app.config["SECRET_KEY"] = "heartmonitor2024"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

live_buffer  = deque(maxlen=120)
all_readings = []
lock         = threading.Lock()

rf_health = rf_improve = scaler = None
model_ready = False

# Training progress dict — always broadcast via socket
train_state = {
    "phase"       : "idle",
    "pct"         : 0,
    "message"     : "Waiting for enough data…",
    "windows"     : 0,
    "rows"        : 0,
    "triggered_at": None,
    "finished_at" : None,
    "train_count" : 0,
}

countdown_state = {
    "total"    : RETRAIN_EVERY,
    "remaining": RETRAIN_EVERY,
    "since_last_train": 0,
}

# ─────────────────────────────────────────────────────────────────────────────
#  Features
# ─────────────────────────────────────────────────────────────────────────────

def compute_activity(ax, ay, az):
    return float(np.sqrt(ax**2 + ay**2 + az**2))

def extract_features(readings):
    window = readings[-60:] if len(readings) >= 60 else readings
    bpms   = [r["bpm"] for r in window if r["bpm"] > 0] or [70]
    acts   = [r["activity"] for r in window] or [0]
    avg_bpm  = float(np.mean(bpms))
    std_bpm  = float(np.std(bpms))
    max_bpm  = float(np.max(bpms))
    min_bpm  = float(np.min(bpms))
    rmssd    = float(np.sqrt(np.mean(np.diff(bpms)**2))) if len(bpms) > 1 else 0.0
    avg_act  = float(np.mean(acts))
    max_act  = float(np.max(acts))
    hr_range = max_bpm - min_bpm
    return dict(avg_bpm=avg_bpm, std_bpm=std_bpm, max_bpm=max_bpm,
                min_bpm=min_bpm, rmssd=rmssd, avg_act=avg_act,
                max_act=max_act, hr_range=hr_range)

def rule_health_label(avg_bpm, rmssd, std_bpm):
    if avg_bpm < 40 or avg_bpm > 120: return 0
    if rmssd < 15 or std_bpm > 20:    return 1 if 50 <= avg_bpm <= 100 else 0
    if 60 <= avg_bpm <= 80 and rmssd >= 40: return 3
    if 55 <= avg_bpm <= 90 and rmssd >= 25: return 2
    return 1

def rule_improve_score(avg_bpm, rmssd, avg_act):
    s = 50.0
    if avg_bpm > 90:   s += 20
    if avg_bpm < 55:   s -= 10
    if rmssd < 20:     s += 15
    if avg_act < 5000: s += 10
    return float(np.clip(s, 0, 100))

# ─────────────────────────────────────────────────────────────────────────────
#  Training — step-by-step progress
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = ["avg_bpm","std_bpm","max_bpm","min_bpm","rmssd","avg_act","max_act","hr_range"]

def _push_train(phase, pct, message, extra=None):
    train_state.update({"phase": phase, "pct": pct, "message": message})
    if extra:
        train_state.update(extra)
    socketio.emit("train_progress", dict(train_state))

def build_training_set(df):
    rows, data = [], df.to_dict("records")
    step = max(1, len(data) // 200)
    for i in range(10, len(data), step):
        w    = data[max(0, i-60): i]
        bpms = [r["bpm"] for r in w if r["bpm"] > 0]
        if not bpms: continue
        feat = extract_features(w)
        feat["health_label"]  = rule_health_label(feat["avg_bpm"], feat["rmssd"], feat["std_bpm"])
        feat["improve_score"] = rule_improve_score(feat["avg_bpm"], feat["rmssd"], feat["avg_act"])
        rows.append(feat)
    return pd.DataFrame(rows)

def train_models():
    global rf_health, rf_improve, scaler, model_ready

    train_state["train_count"] += 1
    train_state["triggered_at"] = datetime.now().isoformat(timespec="seconds")

    _push_train("building", 5, f"📂 Loading CSV log… (run #{train_state['train_count']})")
    time.sleep(0.08)

    if not os.path.exists(LOG_FILE):
        _push_train("idle", 0, "⚠️ No log file yet — keep collecting data")
        return

    df   = pd.read_csv(LOG_FILE)
    rows = len(df)
    train_state["rows"] = rows

    if rows < MIN_ROWS_TRAIN:
        needed = MIN_ROWS_TRAIN - rows
        _push_train("idle", 0,
            f"⏳ Need {needed} more readings ({rows}/{MIN_ROWS_TRAIN} collected)")
        return

    _push_train("building", 15, f"📊 {rows} readings loaded — extracting feature windows…")
    time.sleep(0.08)

    train_df = build_training_set(df)
    windows  = len(train_df)
    train_state["windows"] = windows

    if windows < 10:
        _push_train("idle", 0, "⚠️ Not enough valid windows yet — collecting more data")
        return

    _push_train("building", 30, f"✅ {windows} windows built from {rows} readings")
    time.sleep(0.08)

    X     = train_df[FEATURE_COLS].values
    y_cls = train_df["health_label"].values.astype(int)
    y_reg = train_df["improve_score"].values

    _push_train("scaling", 40, "⚖️ Fitting StandardScaler (zero-mean, unit-variance)…")
    time.sleep(0.06)
    sc       = StandardScaler()
    X_scaled = sc.fit_transform(X)
    _push_train("scaling", 50, "✅ Feature scaling complete")
    time.sleep(0.06)

    _push_train("training_clf", 55,
        "🌲 Training RF Classifier — 150 trees, depth 8 (Poor/Fair/Good/Excellent)…")
    time.sleep(0.06)
    clf = RandomForestClassifier(n_estimators=150, max_depth=8,
                                  random_state=42, class_weight="balanced")
    clf.fit(X_scaled, y_cls)

    # Quick OOB estimate with 50 trees
    oob_str = ""
    try:
        oob_clf = RandomForestClassifier(n_estimators=50, max_depth=8,
                                          random_state=42, oob_score=True,
                                          class_weight="balanced")
        oob_clf.fit(X_scaled, y_cls)
        oob_str = f"  |  OOB accuracy ≈ {oob_clf.oob_score_*100:.1f}%"
    except Exception:
        pass
    _push_train("training_clf", 70, f"✅ RF Classifier trained{oob_str}")
    time.sleep(0.06)

    _push_train("training_reg", 75,
        "📈 Training RF Regressor — 150 trees (improvement score 0-100)…")
    time.sleep(0.06)
    reg = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)
    reg.fit(X_scaled, y_reg)
    _push_train("training_reg", 88, "✅ RF Regressor trained")
    time.sleep(0.06)

    _push_train("saving", 93, "💾 Saving models + scaler to disk…")
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, MODEL_HLT)
    joblib.dump(reg, MODEL_IMP)
    joblib.dump(sc,  SCALER_FILE)

    rf_health = clf; rf_improve = reg; scaler = sc; model_ready = True

    fin = datetime.now().isoformat(timespec="seconds")
    _push_train("done", 100,
        f"🎉 Run #{train_state['train_count']} complete — {windows} windows · {rows} readings",
        {"finished_at": fin})
    print(f"[ML] Training #{train_state['train_count']} done — {windows} windows, {rows} rows.")

def load_models_if_exist():
    global rf_health, rf_improve, scaler, model_ready
    if all(os.path.exists(f) for f in [MODEL_HLT, MODEL_IMP, SCALER_FILE]):
        rf_health  = joblib.load(MODEL_HLT)
        rf_improve = joblib.load(MODEL_IMP)
        scaler     = joblib.load(SCALER_FILE)
        model_ready = True
        print("[ML] Loaded saved models.")

# ─────────────────────────────────────────────────────────────────────────────
#  Prediction
# ─────────────────────────────────────────────────────────────────────────────

HEALTH_LABELS = {0:"Poor", 1:"Fair", 2:"Good", 3:"Excellent"}
HEALTH_COLORS = {0:"#ef4444", 1:"#f59e0b", 2:"#10b981", 3:"#06b6d4"}

def predict(readings):
    feat = extract_features(readings)
    fv   = np.array([[feat[c] for c in FEATURE_COLS]])
    if model_ready and scaler is not None:
        fvs        = scaler.transform(fv)
        health_idx = int(rf_health.predict(fvs)[0])
        improve    = float(rf_improve.predict(fvs)[0])
        proba      = rf_health.predict_proba(fvs)[0].tolist()
    else:
        health_idx = rule_health_label(feat["avg_bpm"], feat["rmssd"], feat["std_bpm"])
        improve    = rule_improve_score(feat["avg_bpm"], feat["rmssd"], feat["avg_act"])
        proba      = [0.0]*4; proba[health_idx] = 1.0
    return {
        "health_label" : HEALTH_LABELS[health_idx],
        "health_color" : HEALTH_COLORS[health_idx],
        "health_idx"   : health_idx,
        "improve_score": round(improve, 1),
        "proba"        : [round(p*100, 1) for p in proba],
        "features"     : {k: round(v, 2) for k, v in feat.items()},
        "model_active" : model_ready,
    }

def generate_suggestions(feat, health_idx, improve_score):
    tips, avg_bpm = [], feat.get("avg_bpm", 70)
    rmssd, avg_act, std_bpm = feat.get("rmssd",0), feat.get("avg_act",0), feat.get("std_bpm",0)
    if avg_bpm > 90:
        tips.append(("🧘","High resting heart rate","Try 5 min of deep belly breathing or a short walk."))
    elif avg_bpm < 50:
        tips.append(("⚠️","Very low heart rate","Consult a cardiologist if you feel dizzy or fatigued."))
    else:
        tips.append(("✅","Heart rate in healthy zone","Keep maintaining your current activity level."))
    if rmssd < 20:
        tips.append(("💤","Low HRV detected","Prioritize 7-9 hours of sleep and cut caffeine after noon."))
    elif rmssd >= 40:
        tips.append(("💚","Excellent HRV","Your autonomic nervous system is well-balanced!"))
    tips.append(("🚶","Low movement detected","Aim for 30 min of brisk walking daily.") if avg_act < 8000
                else ("🏃","Good activity level","Add 2 strength sessions/week for better HRV."))
    if std_bpm > 15:
        tips.append(("📊","High BPM variability","Avoid stimulants and stay hydrated."))
    if improve_score > 60:
        tips.append(("🎯","High improvement potential","Set a 21-day heart health challenge!"))
    return tips[:4]

def daily_summary(readings):
    today  = datetime.now().date()
    td     = [r for r in readings
              if datetime.fromisoformat(str(r["ts"])).date() == today and int(r.get("bpm",0)) > 0]
    if not td: return None
    bpms = [r["bpm"] for r in td]
    return {"count": len(td), "avg_bpm": round(float(np.mean(bpms)),1),
            "max_bpm": int(np.max(bpms)), "min_bpm": int(np.min(bpms)),
            "std_bpm": round(float(np.std(bpms)),1), "duration_min": round(len(td)/60,1)}

# ─────────────────────────────────────────────────────────────────────────────
#  Reset  (snapshot first, then wipe)
# ─────────────────────────────────────────────────────────────────────────────

def save_pre_reset_snapshot():
    with lock:
        snap_buf = list(live_buffer)
    pred    = predict(snap_buf) if snap_buf else {}
    summary = daily_summary(all_readings)
    feat    = pred.get("features", {})
    tips    = generate_suggestions(feat, pred.get("health_idx",1), pred.get("improve_score",50)) if feat else []
    snap = {
        "reset_at"       : datetime.now().isoformat(timespec="seconds"),
        "total_readings" : len(all_readings),
        "prediction"     : pred,
        "daily_summary"  : summary,
        "suggestions"    : [{"icon":t[0],"title":t[1],"body":t[2]} for t in tips],
        "train_state"    : dict(train_state),
        "last_60_bpm"    : [r["bpm"] for r in snap_buf[-60:]],
    }
    os.makedirs("data", exist_ok=True)
    with open(SNAPSHOT_FILE, "w") as f:
        json.dump(snap, f, indent=2)
    print(f"[Reset] Snapshot saved → {SNAPSHOT_FILE}")
    return snap

def do_reset():
    global all_readings, live_buffer, rf_health, rf_improve, scaler, model_ready
    snap = save_pre_reset_snapshot()

    with lock:
        all_readings = []
        live_buffer  = deque(maxlen=120)

    if os.path.exists(LOG_FILE):
        ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.move(LOG_FILE, LOG_FILE.replace(".csv", f"_archive_{ts}.csv"))

    for fp in [MODEL_HLT, MODEL_IMP, SCALER_FILE]:
        if os.path.exists(fp): os.remove(fp)

    rf_health = rf_improve = scaler = None
    model_ready = False
    train_state.update({"phase":"idle","pct":0,"message":"Reset — awaiting data…",
                        "windows":0,"rows":0,"triggered_at":None,"finished_at":None})
    countdown_state.update({"remaining": RETRAIN_EVERY, "since_last_train": 0})

    socketio.emit("reset_done", {"snapshot": snap})
    return snap

# ─────────────────────────────────────────────────────────────────────────────
#  Collector thread
# ─────────────────────────────────────────────────────────────────────────────

_poll_counter = 0

def fetch_esp():
    try:
        return requests.get(f"http://{ESP8266_IP}/data", timeout=2).json()
    except Exception:
        return None

def log_reading(rec):
    os.makedirs("data", exist_ok=True)
    hdr = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a") as f:
        if hdr: f.write("ts,bpm,ax,ay,az,activity\n")
        f.write(f"{rec['ts']},{rec['bpm']},{rec['ax']},{rec['ay']},{rec['az']},{rec['activity']}\n")

def collector_thread():
    global _poll_counter
    print(f"[Collector] Polling http://{ESP8266_IP}/data")
    while True:
        raw = fetch_esp()
        if raw:
            rec = {
                "ts"      : datetime.now().isoformat(timespec="seconds"),
                "bpm"     : int(raw.get("bpm", 0)),
                "ax"      : int(raw.get("ax", 0)),
                "ay"      : int(raw.get("ay", 0)),
                "az"      : int(raw.get("az", 0)),
                "activity": compute_activity(raw.get("ax",0), raw.get("ay",0), raw.get("az",0)),
            }
            with lock:
                live_buffer.append(rec)
                all_readings.append(rec)
            log_reading(rec)

            _poll_counter += 1
            total    = len(all_readings)
            since    = _poll_counter % RETRAIN_EVERY
            remaining = RETRAIN_EVERY - since if since else RETRAIN_EVERY
            countdown_state.update({"remaining": remaining,
                                    "since_last_train": since,
                                    "total": RETRAIN_EVERY})

            if _poll_counter % RETRAIN_EVERY == 0:
                threading.Thread(target=train_models, daemon=True).start()

            with lock:
                snap = list(live_buffer)
            pred    = predict(snap)
            summary = daily_summary(all_readings)
            feat    = pred["features"]
            tips    = generate_suggestions(feat, pred["health_idx"], pred["improve_score"])

            socketio.emit("update", {
                "ts"            : rec["ts"],
                "bpm"           : rec["bpm"],
                "ax"            : rec["ax"],
                "ay"            : rec["ay"],
                "az"            : rec["az"],
                "activity"      : round(rec["activity"], 0),
                "pred"          : pred,
                "summary"       : summary,
                "tips"          : [{"icon":t[0],"title":t[1],"body":t[2]} for t in tips],
                "history"       : [{"ts":r["ts"],"bpm":r["bpm"]} for r in snap[-60:]],
                "countdown"     : dict(countdown_state),
                "total_readings": total,
                "train_state"   : dict(train_state),
            })
        else:
            print("[Collector] ESP unreachable…")
        time.sleep(POLL_INTERVAL)

# ─────────────────────────────────────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", esp_ip=ESP8266_IP)

@app.route("/api/snapshot")
def api_snapshot():
    with lock:
        snap = list(live_buffer)
    pred    = predict(snap) if snap else {}
    summary = daily_summary(all_readings)
    feat    = pred.get("features", {})
    tips    = generate_suggestions(feat, pred.get("health_idx",1), pred.get("improve_score",50)) if feat else []
    return jsonify({
        "pred": pred, "summary": summary,
        "tips": [{"icon":t[0],"title":t[1],"body":t[2]} for t in tips],
        "history": [{"ts":r["ts"],"bpm":r["bpm"]} for r in snap[-60:]],
        "total_readings": len(all_readings),
        "countdown": countdown_state,
        "train_state": train_state,
    })

@app.route("/api/train_status")
def api_train_status():
    return jsonify({"train_state": train_state, "countdown": countdown_state,
                    "model_ready": model_ready})

@app.route("/api/pre_reset_snapshot")
def api_pre_reset():
    if not os.path.exists(SNAPSHOT_FILE):
        return jsonify({"error": "No pre-reset snapshot found"}), 404
    with open(SNAPSHOT_FILE) as f:
        return jsonify(json.load(f))

@app.route("/api/reset", methods=["POST"])
def api_reset():
    snap = do_reset()
    return jsonify({"status": "ok", "snapshot_saved": SNAPSHOT_FILE,
                    "reset_at": snap["reset_at"],
                    "readings_before_reset": snap["total_readings"]})

@app.route("/api/log")
def api_log():
    return send_from_directory("data", "readings.csv", as_attachment=True)

# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    load_models_if_exist()
    if os.path.exists(LOG_FILE):
        df = pd.read_csv(LOG_FILE)
        for _, row in df.iterrows():
            all_readings.append(row.to_dict())
        print(f"[Init] {len(all_readings)} historic readings loaded.")
    threading.Thread(target=collector_thread, daemon=True).start()
    if len(all_readings) >= MIN_ROWS_TRAIN:
        threading.Thread(target=train_models, daemon=True).start()
    print("\n🫀  Heart Monitor → http://0.0.0.0:5000\n")
    socketio.run(app, host="0.0.0.0", port=5000, debug=False)
