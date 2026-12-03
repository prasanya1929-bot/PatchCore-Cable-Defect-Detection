"""Measure border pixel fraction for all approved training conditions."""
import numpy as np, cv2
from pathlib import Path
from PIL import Image as PILImage

ROOT     = Path(__file__).resolve().parents[2]
img_path = ROOT / "cable" / "train" / "good" / "003.png"
arr      = np.array(PILImage.open(img_path).convert("RGB"))
h, w     = arr.shape[:2]
FILL     = (128, 128, 128)

def border_fraction(out_arr, fill=(128,128,128), tol=5):
    diff = np.abs(out_arr.astype(int) - np.array(fill)[None,None,:])
    mask = (diff.max(axis=2) <= tol)
    return float(mask.sum() / (h * w))

results = []

for strength in [0.03, 0.05, 0.07, 0.10]:
    d = int(strength * min(h, w))
    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst = np.float32([[d,d],[w-d,d],[w,h],[0,h]])
    M   = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(arr, M, (w,h), borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)
    results.append(("perspective", f"s={strength}", border_fraction(out)))

for alpha in [0.03, 0.05, 0.08, 0.12]:
    M   = np.float32([[1, alpha, 0],[0, 1, 0]])
    out = cv2.warpAffine(arr, M, (w,h), borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)
    results.append(("hskew", f"a={alpha}", border_fraction(out)))

for alpha in [0.03, 0.05, 0.08]:
    M   = np.float32([[1, 0, 0],[alpha, 1, 0]])
    out = cv2.warpAffine(arr, M, (w,h), borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)
    results.append(("vskew", f"a={alpha}", border_fraction(out)))

for tx_f,ty_f,sc,ang in [(0.02,0.01,1.0,1),(0.04,0.02,1.02,3),(0.06,0.03,1.05,5)]:
    M = cv2.getRotationMatrix2D((w/2, h/2), ang, sc)
    M[0,2] += tx_f*w;  M[1,2] += ty_f*h
    out = cv2.warpAffine(arr, M, (w,h), borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)
    results.append(("affine", f"tx{int(tx_f*100)}%,{ang}d,s={sc}", border_fraction(out)))

for sc,tx_f,ty_f in [(1.05,0.02,0.01),(1.10,0.03,0.02),(0.95,0.03,0.02)]:
    M = cv2.getRotationMatrix2D((w/2, h/2), 0, sc)
    M[0,2] += tx_f*w;  M[1,2] += ty_f*h
    out = cv2.warpAffine(arr, M, (w,h), borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)
    results.append(("scale_translate", f"s={sc},tx{int(tx_f*100)}%", border_fraction(out)))

for ang in [5, 10, 15]:
    pil = PILImage.open(img_path).convert("RGB")
    rot = pil.rotate(ang, resample=PILImage.BILINEAR, expand=False, fillcolor=FILL)
    results.append(("rotation", f"{ang}deg", border_fraction(np.array(rot))))

print(f"{'Transform':<20} {'Param':<22} {'Border%':>8}  {'Flag'}")
print("-" * 60)
for t, p, bf in results:
    flag = "*** >10% HIGH" if bf > 0.10 else ("* >5% mod" if bf > 0.05 else "ok")
    print(f"{t:<20} {p:<22} {bf*100:>7.2f}%  {flag}")

total = sum(1 for *_,bf in results)
high  = sum(1 for *_,bf in results if bf > 0.10)
print(f"\n{total} conditions total  |  {high} exceed 10% border")
