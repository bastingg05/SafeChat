"""
ocr_service.py
--------------
Surya OCR as a small local HTTP service, so the chat server (transformers 5.x) can use Surya
(which needs transformers 4.x) from its own Python environment.

Start it from the OCR environment, before or after chat_server.py:
  C:\\Users\\basti\\venvs\\ocr\\Scripts\\python.exe ocr_service.py

  GET  /health  -> {"ok": true, "engine": "surya"}
  POST /ocr     body {"images": ["<base64 PNG>", ...]}  -> {"results": [{"text": ..., "conf": 0-100}, ...]}

Only listens on 127.0.0.1. Requests are handled one at a time (one GPU).
If the service is not running, image_moderation.py falls back to Tesseract.
"""
import base64
import io
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ocr_index_surya import clean  # noqa: E402  (same cleaning as the training captions)

HOST, PORT = "127.0.0.1", int(os.environ.get("SURYA_PORT", "5055"))
MAX_BODY = 40 * 2**20      # 40 MB
MAX_IMAGES = 8

_det = _rec = None


def load():
    global _det, _rec
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    _det, _rec = DetectionPredictor(), RecognitionPredictor(FoundationPredictor())


def read(images):
    preds = _rec(images, det_predictor=_det)
    out = []
    for pred in preds:
        lines = [ln for ln in pred.text_lines if ln.text.strip()]
        conf = 100 * sum(ln.confidence for ln in lines) / len(lines) if lines else 0.0
        out.append({"text": clean(" ".join(ln.text for ln in lines)), "conf": round(conf, 1)})
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "engine": "surya"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/ocr":
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_BODY:
            return self._send(413, {"error": "body missing or too large"})
        try:
            data = json.loads(self.rfile.read(n))
            imgs = [Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB") for b in data["images"][:MAX_IMAGES]]
        except Exception as e:
            return self._send(400, {"error": f"bad request: {e}"[:200]})
        t = time.perf_counter()
        try:
            results = read(imgs)
        except Exception as e:
            return self._send(500, {"error": f"ocr failed: {e}"[:200]})
        print(f"OCR {len(imgs)} image(s) in {time.perf_counter() - t:.2f}s", flush=True)
        self._send(200, {"results": results})

    def log_message(self, *args):  # quiet: one line per OCR call is printed above
        pass


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("Loading Surya models...", flush=True)
    load()
    read([Image.new("RGB", (64, 64), "white")])   # warm-up
    print(f"Surya OCR service ready on http://{HOST}:{PORT}", flush=True)
    HTTPServer((HOST, PORT), Handler).serve_forever()
