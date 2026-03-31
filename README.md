# CardioSense — ESP32 Health Monitor

Real-time heart rate monitoring with ML analysis and a web dashboard.

## Setup

### 1. Configure your ESP32 IP
Edit `config.py`:
```python
ESP32_IP = "192.168.1.100"   # ← paste the IP shown on your LCD
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run
```bash
python app.py
```

Open → http://localhost:5000

---

## Architecture

```
ESP32 (/data endpoint)
       ↓  HTTP GET every 1s
  collector.py  →  SQLite DB (health_data.db)
       ↓
  ml_engine.py
    ├── RF Regressor   → predicts next BPM
    └── RF Classifier  → classifies health label
       ↓
  app.py (Flask)  →  /api/live, /api/chart, /api/daily
       ↓
  templates/index.html  →  Live dashboard
```

## ML Models

| Model | Type | Purpose |
|-------|------|---------|
| RF Regressor | RandomForestRegressor (100 trees) | Predicts next BPM value |
| RF Classifier | RandomForestClassifier (100 trees) | Heart health category |

**Features used:** mean, std, min, max, last value, delta, 3-point rolling avg, 5-point rolling avg

**Health categories:**
- 🟢 Normal (60–100 BPM)
- 🟡 Elevated (101–120 BPM)
- 🟠 Low / Bradycardia (40–59 BPM)
- 🔴 High / Tachycardia (>120 BPM)
- 🔴 Critical Low (<40 BPM)

Models are pre-trained on 2000 synthetic samples and **auto-retrain** on real data every 60 readings.

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /` | Web dashboard |
| `GET /api/live` | Latest BPM + full ML analysis |
| `GET /api/chart` | Last 120 readings for chart |
| `GET /api/daily` | 7-day daily stats |
| `GET /api/today` | Today's full analysis |
