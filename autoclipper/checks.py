"""After rendering: quick automatic checks on every clip, and review.html, one page with
thumbnails, scores, why each clip was picked, and a player for each clip.

Checks (each is a warning to look at, not a verdict):
- facecam: is there a face in the facecam panel (top third) in most frames?
- frozen opening: does the clip start on a still frame?
- silent opening: is the first second silent?"""
import base64
import html
import subprocess
from pathlib import Path

import numpy as np

from .render import CAM_H


def _frames(clip, times, w=360):
    """Grab BGR frames at `times` (seconds into the clip)."""
    import cv2
    out = []
    for t in times:
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{max(0, t):.2f}", "-i", str(clip),
                              "-frames:v", "1", "-vf", f"scale={w}:-2", "-f", "image2pipe",
                              "-vcodec", "png", "-"], capture_output=True).stdout
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
        if img is not None:
            out.append(img)
    return out


def _duration(clip):
    try:
        return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                     "-of", "csv=p=0", str(clip)], capture_output=True,
                                    text=True).stdout.strip())
    except ValueError:
        return 0.0


def facecam_check(clip, dur):
    """Share of sampled frames with a face in the facecam panel (vertical facecam layout)."""
    import cv2
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    frames = _frames(clip, [dur * (k + 0.5) / 8 for k in range(8)], w=1080)
    if not frames:
        return None
    hits = 0
    for f in frames:
        top = f[: int(f.shape[0] * CAM_H / 1920)]
        g = cv2.equalizeHist(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY))
        hits += len(casc.detectMultiScale(g, 1.08, 3, minSize=(40, 40))) > 0
    return hits / len(frames)


def opening_check(clip):
    """(frozen seconds at the start, loudness of the first second in dB)."""
    w, h = 108, 192
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-t", "2", "-i", str(clip),
                          "-vf", f"fps=10,scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    n = len(raw) // (w * h)
    frozen = 0.0
    if n >= 2:
        fr = np.frombuffer(raw[: n * w * h], np.uint8).reshape(n, h, w).astype(np.float32)
        d = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))
        k = 0
        while k < len(d) and d[k] < 0.3:
            k += 1
        frozen = k / 10
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-t", "1", "-i", str(clip), "-ac", "1",
                          "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
    a = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    db = 20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-9) if len(a) else -120.0
    return frozen, float(db)


def check_clip(clip, facecam=True):
    dur = _duration(clip)
    warn = []
    face = facecam_check(clip, dur) if facecam else None
    if face is not None and face < 0.6:
        warn.append(f"no face found in the facecam panel in {1 - face:.0%} of frames: "
                    "check it's the right person/box (fix with --cam x,y,w,h)")
    frozen, db = opening_check(clip)
    if frozen >= 0.4:
        warn.append(f"opens on a frozen frame for {frozen:.1f} s")
    if db < -50:
        warn.append("first second is silent")
    return {"duration": round(dur, 1), "face": face, "frozen_open": frozen,
            "open_db": round(db, 1), "warnings": warn}


def _thumbs(clip, dur):
    import cv2
    out = []
    for f in _frames(clip, [0.5, dur / 2, max(0.5, dur - 1)], w=200):
        ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            out.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())
    return out


def write_html(out_dir, title, moments, results, vod_link=None):
    """review.html: one self-contained page (thumbnails embedded) for the whole batch."""
    e = html.escape
    cards = []
    for i, (m, r) in enumerate(zip(moments, results), 1):
        f = m.file
        thumbs = "".join(f'<img src="{t}">' for t in _thumbs(Path(out_dir) / f, r["duration"]))
        warn = "".join(f'<li class="bad">⚠ {e(w)}</li>' for w in r["warnings"]) or \
            '<li class="ok">✓ checks passed</li>'
        notes = "".join(f"<li>{e(n)}</li>" for n in m.notes)
        link = vod_link(m.start) if vod_link else ""
        face = "" if r["face"] is None else f" · face in cam {r['face']:.0%}"
        cards.append(f"""<section class="{'flag' if r['warnings'] else ''}">
<h2>{i}. {e(f)}</h2>
<p class="meta">{_ts(m.start)}–{_ts(m.end)} · {r['duration']:.0f} s · {e(m.kind)}
 · score {m.score:.1f}{' · chat spike' if m.source == 'chat spike' else ''}{face}
 {f'· <a href="{e(link)}">watch on Twitch</a>' if link else ''}</p>
<div class="row"><div class="thumbs">{thumbs}</div>
<video src="{e(f)}" controls preload="none" width="216"></video></div>
<ul>{warn}{notes}</ul></section>""")
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Review: {e(title)}</title>
<style>body{{font:15px system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 12px;color:#222}}
section{{border:1px solid #ddd;border-radius:10px;padding:12px 16px;margin:14px 0}}
section.flag{{border-color:#d33;background:#fff6f6}} h2{{font-size:17px;margin:4px 0}}
.meta{{color:#555;margin:4px 0 10px}} .row{{display:flex;gap:12px;flex-wrap:wrap}}
.thumbs img{{height:200px;margin-right:6px;border-radius:6px}} .bad{{color:#c00;font-weight:600}}
.ok{{color:#080}} ul{{margin:8px 0 0;padding-left:18px}}</style></head><body>
<h1>{e(title)}</h1><p>{len(moments)} clips · {sum(bool(r['warnings']) for r in results)} flagged</p>
{''.join(cards)}</body></html>"""
    path = Path(out_dir) / "review.html"
    path.write_text(page, encoding="utf-8")
    return path


def _ts(sec):
    sec = int(max(0, sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"
