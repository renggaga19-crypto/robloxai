# ai_server.py — Hybrid Adaptive Anti-Cheat AI Server (complete)
# Save as ai_server.py
# Requirements:
# pip install flask flask-cors pandas scikit-learn python-dotenv

from flask import Flask, request, jsonify
from flask_cors import CORS
import os, json, time, threading, pickle, statistics, traceback
from collections import Counter
from dotenv import load_dotenv
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

load_dotenv()

# ---------------- CONFIG ----------------
DATA_FILE = os.getenv("DATA_FILE", "cheat_memory.json")
MODEL_FILE = os.getenv("MODEL_FILE", "ai_model.pkl")
RETRAIN_THRESHOLD = int(os.getenv("RETRAIN_THRESHOLD", "30"))
ADMIN_SYNC_TOKEN = os.getenv("ADMIN_SYNC_TOKEN", "changeme123")
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "5000"))

# Thread-safety
_data_lock = threading.Lock()
_model_lock = threading.Lock()

app = Flask(__name__)
CORS(app)

# in-memory latest analysis (live stream)
latest_analysis = []  # list of dicts
# data store: dataframe with columns including label (optional)
# we'll persist to DATA_FILE as list of records with optional 'label'
# file schema: [{"player_name":..., "speed":..., "vertical_speed":..., "delta_y":..., "movement_state":..., "label":..., "timestamp":...}, ...]

# loaded model artifacts (model, le_state)
_model_artifact = None  # dict {"model":..., "state_le":...}
_last_retrain_at = None

# ---------------- Helpers ----------------
def safe_print(*args, **kwargs):
    print("[AI_SERVER]", *args, **kwargs)

def load_memory_df():
    """Load persistent memory file into pandas DataFrame (may be empty)."""
    if not os.path.exists(DATA_FILE):
        return pd.DataFrame(columns=["player_name","speed","vertical_speed","delta_y","movement_state","label","timestamp"])
    try:
        with open(DATA_FILE, "r") as f:
            raw = json.load(f)
        df = pd.DataFrame(raw)
        # normalize columns
        for c in ["player_name","speed","vertical_speed","delta_y","movement_state","label","timestamp"]:
            if c not in df.columns:
                df[c] = pd.NA
        return df
    except Exception as e:
        safe_print("Failed load_memory_df:", e)
        return pd.DataFrame(columns=["player_name","speed","vertical_speed","delta_y","movement_state","label","timestamp"])

def save_memory_df(df):
    """Persist DataFrame to DATA_FILE (atomic-ish)."""
    try:
        tmp = DATA_FILE + ".tmp"
        with open(tmp, "w") as f:
            f.write(df.to_json(orient="records", indent=2))
        os.replace(tmp, DATA_FILE)
        safe_print("Memory saved:", DATA_FILE)
    except Exception as e:
        safe_print("Failed save_memory_df:", e)

def append_memory_record(record):
    """Append a single record to file + return new df length."""
    with _data_lock:
        df = load_memory_df()
        df = pd.concat([df, pd.DataFrame([record])], ignore_index=True, sort=False)
        save_memory_df(df)
        return len(df)

def load_model():
    global _model_artifact
    with _model_lock:
        if os.path.exists(MODEL_FILE):
            try:
                with open(MODEL_FILE, "rb") as f:
                    _model_artifact = pickle.load(f)
                safe_print("Loaded model:", MODEL_FILE)
            except Exception as e:
                safe_print("Failed load model:", e)
                _model_artifact = None
        else:
            _model_artifact = None

def train_model_background(async_id=None):
    """Train model from labeled records in background thread."""
    def _train():
        global _model_artifact, _last_retrain_at
        safe_print("Retrain: starting background retrain...", "id=", async_id)
        with _model_lock:
            try:
                df = load_memory_df()
                labeled = df[df['label'].notna() & (df['label'] != "")]
                if labeled.shape[0] < 2:
                    safe_print("Retrain: not enough labeled samples:", labeled.shape[0])
                    return
                # Prepare features
                df2 = labeled.copy()
                # convert numeric
                for c in ["speed","vertical_speed","delta_y"]:
                    df2[c] = pd.to_numeric(df2[c], errors='coerce').fillna(0)
                df2["movement_state"] = df2["movement_state"].astype(str).fillna("unknown")
                le_state = LabelEncoder()
                df2["state_code"] = le_state.fit_transform(df2["movement_state"])
                X = df2[["speed","vertical_speed","delta_y","state_code"]]
                y = df2["label"]
                clf = RandomForestClassifier(n_estimators=80, random_state=42)
                clf.fit(X, y)
                _model_artifact = {"model": clf, "state_le": le_state}
                with open(MODEL_FILE, "wb") as f:
                    pickle.dump(_model_artifact, f)
                _last_retrain_at = time.time()
                safe_print(f"Retrain: model trained & saved ({labeled.shape[0]} labeled samples).")
            except Exception as e:
                safe_print("Retrain: failed:", e)
                safe_print(traceback.format_exc())
    t = threading.Thread(target=_train, daemon=True)
    t.start()
    return t

def predict_from_model(payload):
    """Use loaded model to predict label for single payload."""
    with _model_lock:
        if not _model_artifact or "model" not in _model_artifact:
            return {"ok": False, "error": "No model loaded"}
        try:
            model = _model_artifact["model"]
            le_state = _model_artifact["state_le"]

            # Build proper feature vector (with DataFrame, feature names)
            speed = float(payload.get("speed", 0) or 0)
            vertical_speed = float(payload.get("vertical_speed", 0) or 0)
            delta_y = float(payload.get("delta_y", 0) or 0)
            movement_state = str(payload.get("movement_state", "unknown"))

            try:
                state_code = le_state.transform([movement_state])[0]
            except Exception:
                state_code = 0  # unseen movement_state

            import pandas as pd
            X = pd.DataFrame([{
                "speed": speed,
                "vertical_speed": vertical_speed,
                "delta_y": delta_y,
                "state_code": state_code
            }])

            pred = model.predict(X)[0]
            proba = None
            if hasattr(model, "predict_proba"):
                try:
                    proba = model.predict_proba(X).max().item()
                except Exception:
                    proba = None
            return {"ok": True, "prediction": str(pred), "confidence": proba}
        except Exception as e:
            return {"ok": False, "error": str(e)}

# try load model on startup
load_model()

# ---------------- Routes ----------------
@app.route("/status", methods=["GET"])
def status():
    df = load_memory_df()
    return jsonify({"message": "AI server connected ✅", "samples": len(df), "model_loaded": bool(_model_artifact)})

@app.route("/analyze", methods=["POST"])
def analyze():
    global latest_analysis, RETRAIN_THRESHOLD
    """
    Endpoint used by Roblox AntiCheatServer to send live telemetry.
    Expected JSON: player_name, user_id, speed, vertical_speed, delta_y, movement_state, reason, timestamp (optional)
    """
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"status":"error","message":"No JSON received"}), 400

        # backwards-compatibility coercions
        name = data.get("player_name") or data.get("name") or "Unknown"
        uid = int(data.get("user_id") or data.get("userId") or 0)
        speed = float(data.get("speed") or 0)
        vertical_speed = float(data.get("vertical_speed") or data.get("verticalSpeed") or 0)
        delta_y = float(data.get("delta_y") or data.get("deltaY") or 0)
        movement_state = data.get("movement_state") or data.get("movementState") or "unknown"
        reason = data.get("reason", "Normal")
        timestamp = float(data.get("timestamp") or time.time())

        # simple heuristic cheat flag for dashboard convenience
        cheat_flag = bool(speed > 60 or ("fly" in str(reason).lower()))

        entry = {
            "name": name,
            "player_name": name,
            "user_id": uid,
            "speed": speed,
            "vertical_speed": vertical_speed,
            "delta_y": delta_y,
            "movement_state": movement_state,
            "reason": reason,
            "cheat": cheat_flag,
            "timestamp": timestamp
        }

        # keep bounded latest_analysis
        with _data_lock:
            latest_analysis.append(entry)
            if len(latest_analysis) > 1000:
                latest_analysis.pop(0)

        # also append to persistent storage without label (label blank)
        persist_rec = {
            "player_name": name,
            "speed": speed,
            "vertical_speed": vertical_speed,
            "delta_y": delta_y,
            "movement_state": movement_state,
            "label": "",  # unlabeled live sample
            "timestamp": timestamp
        }
        newlen = append_memory_record(persist_rec)

        # ✅ Tambahan: Batasi jumlah data + auto evolve AI learning
        MAX_MEMORY = 1000
        TRIM_KEEP = 500

        # Bersihkan data lama agar server tetap ringan
        if len(latest_analysis) > MAX_MEMORY:
            latest_analysis = latest_analysis[-TRIM_KEEP:]
            print(f"[AI_SERVER] 🧹 Trimmed in-memory dataset to last {TRIM_KEEP} entries")

        # Hitung kecepatan rata-rata untuk log info
        try:
            from statistics import mean
            speeds = [float(p.get("speed", 0) or 0) for p in latest_analysis]
            avg_speed = mean(speeds) if speeds else 0
        except Exception:
            avg_speed = 0

        # 🚀 Kalau data sudah melebihi ambang batas, AI naik level otomatis
        if len(latest_analysis) >= RETRAIN_THRESHOLD * 4:
            old_threshold = RETRAIN_THRESHOLD
            RETRAIN_THRESHOLD = int(RETRAIN_THRESHOLD * 1.5)
            print(f"[AI_SERVER] 🚀 Progress 100% tercapai — threshold naik dari {old_threshold} → {RETRAIN_THRESHOLD}")

        # Catatan log tambahan
        print(f"[AI_SERVER] Data stored: {newlen} total samples | avg_speed={avg_speed:.2f}")

        return jsonify({"status":"ok","received": entry, "stored_total": newlen})
    except Exception as e:
        safe_print("analyze error:", e)
        safe_print(traceback.format_exc())
        return jsonify({"status":"error","message": str(e)}), 500

@app.route("/data", methods=["GET"])
def get_data():
    """Return up to last 50 live analysis entries + a summary of model status"""
    with _data_lock:
        players = latest_analysis[-50:]
    return jsonify({"players": players, "model_loaded": bool(_model_artifact)})

@app.route("/stats", methods=["GET"])
def stats():
    with _data_lock:
        if not latest_analysis:
            return jsonify({"status":"empty", "message":"No data yet"})
        speeds = [float(p.get("speed",0) or 0) for p in latest_analysis]
        cheats = [p for p in latest_analysis if p.get("cheat")]
        normals = [p for p in latest_analysis if not p.get("cheat")]
        reason_counter = dict(Counter([p.get("reason","Unknown") for p in latest_analysis]))
        return jsonify({
            "status": "ok",
            "total_players": len(latest_analysis),
            "cheat_detected": len(cheats),
            "normal_detected": len(normals),
            "average_speed": round(statistics.mean(speeds),2) if speeds else 0,
            "max_speed": max(speeds) if speeds else 0,
            "min_speed": min(speeds) if speeds else 0,
            "reasons": reason_counter,
            "players": latest_analysis[-10:]
        })

@app.route("/progress", methods=["GET"])
def progress():
    df = load_memory_df()
    total_data = len(latest_analysis)
    labeled = df[df['label'].notna() & (df['label'] != "")]
    labeled_count = len(labeled)
    unique_reasons = {p.get("reason","Normal") for p in latest_analysis}
    unique_patterns = len(unique_reasons)
    label_progress = min(100, int((labeled_count / max(1, RETRAIN_THRESHOLD)) * 100))
    overall_progress = min(100, int(((labeled_count + total_data) / (RETRAIN_THRESHOLD * 4)) * 100))
    confidence = min(99, 40 + unique_patterns * 5 + int(label_progress / 3))
    return jsonify({
        "status":"ok",
        "learning_progress": overall_progress,
        "confidence": confidence,
        "total_data": total_data,
        "labeled_samples": labeled_count,
        "unique_patterns": unique_patterns,
        "last_retrain_at": _last_retrain_at
    })

@app.route("/predict", methods=["POST"])
def predict():
    """Use trained model to predict label for a provided sample (works only if model loaded)"""
    payload = request.get_json(force=True)
    if not payload:
        return jsonify({"ok": False, "error": "No JSON"}), 400
    res = predict_from_model(payload)
    if res.get("ok"):
        return jsonify({"ok": True, "prediction": res["prediction"], "confidence": res.get("confidence")}), 200
    else:
        return jsonify({"ok": False, "error": res.get("error")}), 400

@app.route("/label", methods=["POST"])
def label_endpoint():
    """
    Admin endpoint to add labeled record into memory.
    Requires X-ADMIN-TOKEN header equals ADMIN_SYNC_TOKEN
    Body JSON: { player_name, speed, vertical_speed, delta_y, movement_state, label }
    """
    token = request.headers.get("X-ADMIN-TOKEN", "")
    if token != ADMIN_SYNC_TOKEN:
        return jsonify({"status":"error","message":"Invalid admin token"}), 403
    try:
        payload = request.get_json(force=True)
        if not payload:
            return jsonify({"status":"error","message":"No JSON"}), 400
        rec = {
            "player_name": payload.get("player_name", payload.get("name", "Unknown")),
            "speed": float(payload.get("speed", 0) or 0),
            "vertical_speed": float(payload.get("vertical_speed", 0) or 0),
            "delta_y": float(payload.get("delta_y", 0) or 0),
            "movement_state": payload.get("movement_state", "unknown"),
            "label": payload.get("label", ""),
            "timestamp": float(payload.get("timestamp", time.time()))
        }
        newlen = append_memory_record(rec)
        safe_print("Label appended by admin:", rec["player_name"], "label=", rec["label"], "total_records=", newlen)

        # If labeled samples reach threshold, trigger background retrain
        df = load_memory_df()
        labeled_count = len(df[df['label'].notna() & (df['label'] != "")])
        safe_print("Labeled sample count:", labeled_count)
        if labeled_count >= RETRAIN_THRESHOLD:
            safe_print("Triggering background retrain (threshold reached).")
            train_model_background(async_id=f"label-{int(time.time())}")

        return jsonify({"status":"ok","stored_total": newlen})
    except Exception as e:
        safe_print("label_endpoint error:", e)
        safe_print(traceback.format_exc())
        return jsonify({"status":"error","message": str(e)}), 500

@app.route("/retrain", methods=["POST"])
def retrain_manual():
    """Manual retrain admin endpoint. Requires admin token."""
    token = request.headers.get("X-ADMIN-TOKEN", "")
    if token != ADMIN_SYNC_TOKEN:
        return jsonify({"status":"error","message":"Invalid admin token"}), 403
    try:
        # start background retrain
        train_model_background(async_id=f"manual-{int(time.time())}")
        return jsonify({"status":"ok","message":"Retrain started in background"})
    except Exception as e:
        safe_print("retrain_manual error:", e)
        return jsonify({"status":"error","message": str(e)}), 500

# lightweight endpoint to download memory (for admin)
@app.route("/memory", methods=["GET"])
def memory_dump():
    token = request.headers.get("X-ADMIN-TOKEN", "")
    if token != ADMIN_SYNC_TOKEN:
        return jsonify({"status":"error","message":"Invalid admin token"}), 403
    df = load_memory_df()
    return jsonify({"status":"ok","records": df.to_dict(orient="records")})

# ---------------- Startup tasks ----------------
def startup_checks():
    safe_print("Starting up AI Hybrid server...")
    # ensure data file exists
    if not os.path.exists(DATA_FILE):
        save_memory_df(load_memory_df())
    # load model if exists
    load_model()

# run startup
startup_checks()

if __name__ == "__main__":
    safe_print(f"AI Hybrid server running on http://{HOST}:{PORT} (ADMIN_SYNC_TOKEN={'set' if ADMIN_SYNC_TOKEN else 'not-set'})")
    app.run(host=HOST, port=PORT)
