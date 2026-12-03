"""Measure real inference latency via /inspect endpoint. Run from workspace root."""
import io, json, sys, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import app as backend

CKPT = Path(__file__).parent.parent.parent / "models" / "cable_patchcore_approx.ckpt"
backend._model = None
backend._load_from_checkpoint(CKPT)
client = backend.app.test_client()

def make_png(w, h):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 150, 180)).save(buf, format="PNG")
    return buf.getvalue()

results = []
for size in [(224,224),(512,512),(1024,1024)]:
    times = []
    for _ in range(3):
        raw = make_png(*size)
        t0  = time.perf_counter()
        resp = client.post("/inspect?threshold=p90",
                           data={"image": (io.BytesIO(raw), "img.png")},
                           content_type="multipart/form-data")
        t1  = time.perf_counter()
        body = json.loads(resp.data)
        times.append(body.get("inference_time_ms", (t1-t0)*1000))
    mean_ms = round(sum(times)/len(times), 1)
    results.append((size, mean_ms))
    print(f"  {size[0]}x{size[1]}  mean={mean_ms} ms  "
          f"score={json.loads(resp.data).get('anomaly_score','?')}")

# Real cable image
cal = Path(__file__).parent.parent.parent / "cable/train/good/003.png"
if cal.exists():
    times = []
    for _ in range(3):
        with open(cal,"rb") as f: raw=f.read()
        resp = client.post("/inspect?threshold=p90",
                           data={"image":(io.BytesIO(raw),"003.png")},
                           content_type="multipart/form-data")
        body = json.loads(resp.data)
        times.append(body.get("inference_time_ms",0))
    mean_ms = round(sum(times)/len(times),1)
    print(f"  Real cable 1024x1024  mean={mean_ms} ms  score={body['anomaly_score']}")
    results.append(((1024,1024,"real"), mean_ms))
