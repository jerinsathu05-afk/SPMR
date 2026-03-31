"""
simulate_esp.py  –  Run this to fake an ESP8266 server locally for testing.
Usage:  python simulate_esp.py
        Then change ESP8266_IP in app.py → "127.0.0.1:8266"
"""

import json, math, random, time
from http.server import BaseHTTPRequestHandler, HTTPServer

HOST, PORT = "0.0.0.0", 8266
t = 0

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass   # silence access log

    def do_GET(self):
        global t
        t += 1

        # Simulate realistic BPM (60-85 resting, occasional spikes)
        base_bpm = 70 + 8 * math.sin(t * 0.05)
        bpm = int(base_bpm + random.gauss(0, 3))
        bpm = max(45, min(140, bpm))

        # Simulate accelerometer (mostly still, occasional movement)
        moving = random.random() < 0.15
        scale  = 8000 if moving else 500
        ax = int(random.gauss(0, scale))
        ay = int(random.gauss(0, scale))
        az = int(random.gauss(16000, 500))   # gravity ~16384 at rest

        payload = json.dumps({"bpm": bpm, "ax": ax, "ay": ay, "az": az})

        if self.path == "/data":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload.encode())
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"ESP8266 Simulator OK")

if __name__ == "__main__":
    print(f"[Simulator] Fake ESP8266 running at http://{HOST}:{PORT}/data")
    print("[Simulator] In app.py set  ESP8266_IP = '127.0.0.1:8266'")
    HTTPServer((HOST, PORT), Handler).serve_forever()
