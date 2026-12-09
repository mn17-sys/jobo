"""Find the streamer's facecam box in the stream layout.

Looks for a face that stays in the same place across several frames (a webcam, not a game
character), picks the largest (or the one on the requested side), then snaps to the webcam overlay's border
using edges that persist across frames (game pixels change, the overlay border doesn't).
Returns the box as fractions of the frame: (x, y, w, h)."""
import json
from pathlib import Path

import numpy as np

PRESETS = Path.home() / ".autoclipper" / "cams.json"


def _cascade():
    import cv2
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def _faces(frames):
    import cv2
    casc = _cascade()
    found = []  # (frame_idx, x, y, w, h)
    for i, f in enumerate(frames):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        g = cv2.equalizeHist(g)
        for x, y, w, h in casc.detectMultiScale(g, 1.1, 6, minSize=(48, 48)):
            found.append((i, x, y, w, h))
    return found


def _cluster(found, n_frames):
    """Group detections at the same spot; keep ones seen in enough frames."""
    clusters = []
    for d in found:
        cx, cy = d[1] + d[3] / 2, d[2] + d[4] / 2
        for c in clusters:
            if abs(c["cx"] - cx) < max(60, d[3]) and abs(c["cy"] - cy) < max(60, d[4]):
                c["items"].append(d)
                c["cx"] = np.mean([e[1] + e[3] / 2 for e in c["items"]])
                c["cy"] = np.mean([e[2] + e[4] / 2 for e in c["items"]])
                break
        else:
            clusters.append({"cx": cx, "cy": cy, "items": [d]})
    need = max(2, int(np.ceil(n_frames * 0.4)))
    out = []
    for c in clusters:
        frames_seen = len({e[0] for e in c["items"]})
        if frames_seen >= need:
            box = np.median(np.array([e[1:] for e in c["items"]]), axis=0)
            out.append((frames_seen, tuple(int(v) for v in box)))
    return out


def _edge(profile, lo, hi, border_ok, edge_val, ref):
    """Strongest persistent edge position in [lo, hi); the frame border counts as an edge.
    `ref` is the strongest border line near the cam: a real border is comparable to it."""
    lo, hi = max(0, int(lo)), min(len(profile), int(hi))
    if hi - lo < 3:
        return edge_val if border_ok else None
    seg = profile[lo:hi]
    i = int(np.argmax(seg))
    if seg[i] >= max(2.5 * np.median(profile), 0.3 * ref):
        return lo + i
    return edge_val if border_ok else None


def detect(frames, side="largest"):
    import cv2
    if not frames:
        return None
    H, W = frames[0].shape[:2]
    cands = _cluster(_faces(frames), len(frames))
    if not cands:
        return None

    gx = np.zeros((H, W), np.float32)
    gy = np.zeros((H, W), np.float32)
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx += np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
        gy += np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    gx /= len(frames)
    gy /= len(frames)

    if side == "largest":
        # the streamer's own cam is the biggest overlay. Compare whole cam boxes, not faces:
        # a teammate sitting close to their camera has a big face in a small corner cam.
        boxes = [_snap(*b, gx, gy, W, H) for _, b in cands]
        return max(boxes, key=lambda b: b[2] * b[3])
    key = (lambda c: c[1][0]) if side == "right" else (lambda c: -c[1][0])
    _, (fx, fy, fw, fh) = max(cands, key=key)
    return _snap(fx, fy, fw, fh, gx, gy, W, H)


def _snap(fx, fy, fw, fh, gx, gy, W, H):
    """Grow a face box out to the webcam overlay's border."""
    # An overlay border is a long straight line: use the MEDIAN over the band, so a column
    # only scores if the edge runs through most of it (room objects / game details don't).
    r0, r1 = max(0, int(fy - 0.5 * fh)), min(H, int(fy + 1.5 * fh))
    col = np.median(gx[r0:r1], axis=0)
    lo_c, hi_c = max(0, int(fx - 4 * fw)), min(W, int(fx + 5 * fw))
    ref = float(col[lo_c:hi_c].max())
    left = _edge(col, fx - 4 * fw, fx - 0.15 * fw, fx - 4 * fw <= 0, 0, ref)
    right = _edge(col, fx + 1.15 * fw, fx + 5 * fw, fx + 5 * fw >= W, W, ref)
    if left is None or right is None:
        return _fallback(fx, fy, fw, fh, W, H)
    c0 = left + (right - left) // 6
    c1 = right - (right - left) // 6
    row = np.median(gy[:, c0:c1], axis=1)
    lo_r, hi_r = max(0, int(fy - 3.5 * fh)), min(H, int(fy + 4 * fh))
    ref = float(row[lo_r:hi_r].max())
    top = _edge(row, fy - 3.5 * fh, fy - 0.15 * fh, fy - 3.5 * fh <= 0, 0, ref)
    bot = _edge(row, fy + 1.15 * fh, fy + 4 * fh, fy + 4 * fh >= H, H, ref)
    if top is None or bot is None:
        return _fallback(fx, fy, fw, fh, W, H)
    w, h = right - left, bot - top
    if not (0.7 <= w / max(h, 1) <= 2.6) or w < 1.4 * fw or h < 1.3 * fh:
        return _fallback(fx, fy, fw, fh, W, H)
    pad = 2  # trim the overlay's border line itself
    return _frac(left + pad, top + pad, w - 2 * pad, h - 2 * pad, W, H)


def same_cam(a, b):
    """True if box a's centre lies inside box b (same webcam, maybe measured differently)."""
    cx, cy = a[0] + a[2] / 2, a[1] + a[3] / 2
    return b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3]


def _fallback(fx, fy, fw, fh, W, H):
    """No clear overlay border: frame the face with some room, 16:9."""
    w = min(W, 3.2 * fw)
    h = min(H, w * 9 / 16)
    x = min(max(0, fx + fw / 2 - w / 2), W - w)
    y = min(max(0, fy + fh * 0.55 - h / 2), H - h)
    return _frac(x, y, w, h, W, H)


def _frac(x, y, w, h, W, H):
    return (round(x / W, 4), round(y / H, 4), round(w / W, 4), round(h / H, 4))


def load_preset(streamer):
    try:
        return tuple(json.loads(PRESETS.read_text()).get(streamer.lower()) or ()) or None
    except (OSError, ValueError):
        return None


def save_preset(streamer, box):
    try:
        data = json.loads(PRESETS.read_text()) if PRESETS.exists() else {}
    except ValueError:
        data = {}
    data[streamer.lower()] = list(box)
    PRESETS.parent.mkdir(parents=True, exist_ok=True)
    PRESETS.write_text(json.dumps(data, indent=2))


def parse_box(s):
    """'0.75,0.43,0.25,0.26' (fractions) -> tuple."""
    vals = tuple(float(v) for v in s.split(","))
    if len(vals) != 4:
        raise ValueError("--cam needs x,y,w,h")
    return vals
