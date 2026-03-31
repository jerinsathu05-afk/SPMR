# 🫀 Heart Health Monitor

Real-time heart health dashboard that reads data from an **ESP8266**
(BPM via pulse sensor + motion via MPU6050), logs it locally, runs
two **Random Forest** models for health classification and improvement
scoring, and serves a live web UI.

---

## Project Structure

```
heart_monitor/
├── app.py               ← Main Flask + SocketIO server
├── simulate_esp.py      ← Fake ESP8266 for offline testing
├── requirements.txt
├── templates/
│   └── index.html       ← Web dashboard
├── data/
│   └── readings.csv     ← Auto-created log file
└── models/
    ├── rf_health.pkl    ← RF Classifier (auto-trained)
    ├── rf_improve.pkl   ← RF Regressor  (auto-trained)
    └── scaler.pkl
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set your ESP8266 IP
Open `app.py` and change:
```python
ESP8266_IP = "192.168.1.x"   # ← your actual ESP IP shown on LCD
```

### 3a. Run with real ESP8266
```bash
python app.py
```
Open http://localhost:5000 in your browser.

### 3b. Run with simulator (no hardware needed)
Open **two terminals**:

**Terminal 1** – start the fake ESP:
```bash
python simulate_esp.py
```

**Terminal 2** – in `app.py` set `ESP8266_IP = "127.0.0.1:8266"`, then:
```bash
python app.py
```
Open http://localhost:5000

---

## How it Works

### Data Collection
`app.py` polls `http://<ESP_IP>/data` every second.
Each reading: `{ bpm, ax, ay, az }` → logged to `data/readings.csv`.

### Random Forest #1 — Health Classifier
**Input features** (rolling 60-second window):
- `avg_bpm`, `std_bpm`, `max_bpm`, `min_bpm`
- `rmssd` (HRV proxy from beat-to-beat variation)
- `avg_act`, `max_act` (accelerometer magnitude)
- `hr_range`

**Output**: Poor / Fair / Good / Excellent + probability bars

### Random Forest #2 — Improvement Regressor
Same features → outputs an **0–100 improvement potential score**.
Higher score = more actionable room for cardiovascular improvement.

### Training
- Models auto-train in the background after **30+ rows** of data.
- Retrain every 60 seconds with fresh data.
- Labels are bootstrapped using evidence-based cardiology rules
  (resting HR zones, HRV thresholds) until enough data accumulates.

### Web UI
- **Live BPM** ring with zone indicator
- **Health badge** with RF probability bars
- **Improvement arc** gauge
- **60-second BPM chart** (live streaming via Socket.IO)
- **Daily summary** stats
- **4 personalised suggestions** updated every second
- **Feature snapshot** panel showing exactly what the models see

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Web dashboard |
| `GET /api/snapshot` | Latest prediction JSON |
| `GET /api/config` | Config + model status |
| `GET /api/log` | Download readings.csv |

Socket.IO event: `update` — pushed every second with full payload.

---

## ESP8266 Wiring Reminder

| ESP8266 Pin | Component |
|---|---|
| D1 (SCL) | MPU6050 SCL |
| D2 (SDA) | MPU6050 SDA |
| A0 | Pulse sensor signal |
| D5 | Button |
| D6 | Buzzer |
| 3V3 | VCC (MPU6050 + sensor) |
| GND | GND |
