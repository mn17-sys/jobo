"""Speaker-coloured captions for a finished clip, with the doubtful lines marked.

  python -m autoclipper.subs draft CLIP.mp4          # -> CLIP.subs.txt (edit this) + mouth/voice check
  python -m autoclipper.subs burn  CLIP.mp4 --hook "Line one\\Nline two..."   # -> CLIP_captions.mp4

Who is talking is decided from two independent signals:
  voice  the clip's speech is grouped by voice (speaker embeddings);
  mouth  the streamer is the voice whose lines move the mouth on camera. Real faces are read
         with MediaPipe, cartoon avatars (VTubers) by following their coloured lips.
The words come from three speech models that fail differently, by vote. A line starts with "?" where
no two agree or voice and mouth disagree (check it), and with "~" where one of the three dissents.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

from . import stt
from .render import _ass_time, _style_color, censor, write_captions

SR = 16000
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
            "float16/1/face_landmarker.task")
UVR_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/"
           "UVR_MDXNET_9482.onnx")
W, B, Y = "W", "B", "Y"  # streamer (white), second voice (light blue), third voice (yellow)
SOLO, SOLO3 = 0.7, 0.95  # a word only one of two / three models heard is kept above this probability
EDGE = 60         # px kept clear at each side


def _download(url, log=print):
    p = Path.home() / ".autoclipper" / "models" / url.rsplit("/", 1)[1]
    if not p.exists():
        log(f"downloading {p.name}...")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        req = urllib.request.Request(url, headers={"User-Agent": "autoclipper"})
        tmp.write_bytes(urllib.request.urlopen(req, timeout=300).read())
        tmp.rename(p)
    return p


# ---------- words ----------

def _norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def _align(a, b):
    """Align two word lists [(start, end, text, prob)] by spelling and time -> [(i|None, j|None)]."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1))
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)

    def cost(x, y):
        d = abs((x[0] + x[1]) / 2 - (y[0] + y[1]) / 2)
        return 3 if d > 1.5 else (0 if _norm(x[2]) == _norm(y[2]) else 1.2) + 0.3 * d
    C = np.array([[cost(x, y) for y in b] for x in a]).reshape(n, m)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i-1, j] + 1, D[i, j-1] + 1, D[i-1, j-1] + C[i-1, j-1])
    out, i, j = [], n, m
    while i or j:
        if i and j and D[i, j] == D[i-1, j-1] + C[i-1, j-1]:
            i, j = i - 1, j - 1
            out.append((i, j))
        elif i and D[i, j] == D[i-1, j] + 1:
            i -= 1
            out.append((i, None))
        else:
            j -= 1
            out.append((None, j))
    return out[::-1]


def vote(*heard):
    """Merge transcripts -> [{s, e, t, ok, sure, alt}]. The spelling most models heard wins.
    sure: all agree; ok: at least two do; alt: what the others heard ("" = nothing).
    Words only one model heard, and doubted itself, are returned separately.
    Times come from the first and last (their average was closest to hand-timed captions)."""
    slots = [[w] for w in heard[0]]
    for n, h in enumerate(heard[1:], 1):
        rep = [max((w for w in s if w), key=lambda w: w[3]) for s in slots]
        slots = [(slots[i] if i is not None else [None] * n) + [h[j] if j is not None else None]
                 for i, j in _align(rep, h)]
    out, dropped = [], []
    for s in slots:
        got, forms = [w for w in s if w], {}
        for w in got:
            forms.setdefault(_norm(w[2]), []).append(w)
        best = max(forms.values(), key=lambda v: (len(v), max(w[3] for w in v)))
        word = max(best, key=lambda w: w[3])
        if len(got) == 1 and word[3] < (SOLO if len(heard) < 3 else SOLO3):
            dropped.append(word)
            continue
        clock = [w for w in (s[0], s[-1]) if w] or got
        others = [w[2] for v in forms.values() if v is not best for w in v]
        out.append(dict(s=sum(w[0] for w in clock) / len(clock), e=sum(w[1] for w in clock) / len(clock), t=word[2],
                        ok=len(best) >= 2, sure=len(best) == len(heard), alt="/".join(dict.fromkeys(others)),
                        late=max(w[0] for w in clock) - min(w[0] for w in clock)))
    out.sort(key=lambda w: w["s"])
    return out, dropped


def isolate(clip, log=print):
    """The voices without game sound and music (UVR-MDX-Net), 16 kHz mono."""
    import sherpa_onnx as so
    p = _download(UVR_URL, log)
    cfg = so.OfflineSourceSeparationConfig(model=so.OfflineSourceSeparationModelConfig(
        uvr=so.OfflineSourceSeparationUvrModelConfig(model=str(p)), num_threads=os.cpu_count() or 2))
    x = audio(clip, 44100, 2).reshape(-1, 2).T
    v = np.asarray(so.OfflineSourceSeparation(cfg).process(sample_rate=44100, samples=np.ascontiguousarray(x))
                   .stems[0].data, np.float32)
    return subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ac", "2", "-ar", "44100", "-i", "-", "-ac", "1",
                           "-ar", str(SR), "-f", "f32le", "-"], input=v.T.tobytes(), capture_output=True,
                          check=True).stdout


def hear(x, voices, log=print):
    """Three models that fail differently: Whisper large-v3-turbo and Parakeet on the full sound, Whisper
    medium.en on the isolated voices. Best mix on ten captioned clips: 17% of words wrong, against
    18-24% for any one model."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from faster_whisper import WhisperModel
    H = []
    for size, z in (("large-v3-turbo", x), ("medium.en", voices)):
        log(f"listening with {size}...")
        m = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 2)
        segs, _ = m.transcribe(z, word_timestamps=True, vad_filter=False, temperature=0.0, beam_size=5,
                               condition_on_previous_text=False, language="en")
        heard = []
        for w in (w for g in segs for w in g.words or []):
            if len(w.word) >= 25:  # a stuck decoder
                continue
            if heard and not w.word.startswith(" "):  # "152" + "%", "47" + "-year"
                s, _, t, p = heard[-1]
                heard[-1] = (s, w.end, t + w.word.strip(), min(p, w.probability))
            else:
                heard.append((w.start, max(w.end, w.start + 0.05), w.word.strip(), w.probability))
        H.append(heard)
        del m
    try:
        log("listening with parakeet...")
        rec = stt.recognizer(os.cpu_count() or 2)
        H.insert(1, [(*w, 0.8) for w in stt.words(x, rec, stream=False)])  # it gives no probabilities
    except Exception as e:  # noqa: BLE001 - two models still make a usable draft
        log(f"parakeet skipped ({e}); two models only")
    return vote(*H)


# ---------- mouth ----------

def _lips(frame):
    """Pink/red-lipped blobs of a cartoon mouth: [(x, y, w, h, area, *colour around it)], half size."""
    import cv2
    small = frame[::2, ::2]
    h = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m = ((h[..., 0] >= 140) & (h[..., 0] <= 168) & (h[..., 1] > 70) & (h[..., 2] > 110)).astype(np.uint8)
    n, _, s, c = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    top = sorted(range(1, n), key=lambda k: -s[k, 4])[:6]
    out = []
    for k in top:
        x, y, w, hh, area = s[k]
        if area > 80 and w < 200 and hh < 150:
            box = small[max(0, y - 8):y + hh + 8, max(0, x - 8):x + w + 8]
            ring = np.concatenate([box[:6].reshape(-1, 3), box[-6:].reshape(-1, 3),
                                   box[:, :6].reshape(-1, 3), box[:, -6:].reshape(-1, 3)])
            out.append((c[k][0], c[k][1], w, hh, area, *np.median(ring, 0)))
    return out


def _track(frames, skin=None):
    """Follow the avatar's mouth: first the smoothest path, then again staying on blobs with the
    same surroundings (the avatar's skin), so game art in the same pink is not mistaken for it."""
    if skin is not None:
        return _path(frames, np.array(skin, float))
    tr = _path(frames)
    return _path(frames, np.nanmedian(tr[:, 5:], 0)) if np.isfinite(tr[:, 0]).any() else tr


def _path(frames, skin=None, lag=7):
    """Shortest path through the blobs. One that sits perfectly still is a UI element."""
    def still(k, q):
        hit = 0
        for d in (-lag, lag):
            if 0 <= k + d < len(frames):
                hit += any(abs(q[0] - p[0]) < 2 and abs(q[1] - p[1]) < 0.8 and abs(q[3] - p[3]) < 1
                           for p in frames[k + d])
        return hit == 2
    cost, prev, back = [0.0], [None], []
    for k, cs in enumerate(frames):
        pts = cs + [None]
        nc, nb = [], []
        off = [3.0 * still(k, q) + (0 if skin is None else min(1.8, float(np.linalg.norm(np.array(q[5:]) - skin)) / 25))
               for q in cs]
        for i, q in enumerate(pts):
            steps = []
            for c0, p in zip(cost, prev):
                if q is None:
                    step = 2.0
                else:
                    step = off[i] - min(q[4], 2000) / 2000
                    step += 1.0 if p is None else (np.hypot(q[0] - p[0], q[1] - p[1]) / 25
                                                   + 0.5 * abs(np.log(q[4] / p[4])))
                steps.append(c0 + step)
            b = int(np.argmin(steps))
            nc.append(steps[b])
            nb.append(b)
        prev = [q if q is not None else prev[nb[i]] for i, q in enumerate(pts)]
        cost = nc
        back.append((pts, nb))
    m, out = int(np.argmin(cost)), []
    for pts, nb in back[::-1]:
        out.append(pts[m] or (np.nan,) * 8)
        m = nb[m]
    return np.array(out[::-1], float).reshape(-1, 8)


def mouth(clip: Path, cam=(0, 0, 1080, 800), kind="auto", skin=None, log=print):
    """-> (times, movement per frame step, 'face'|'avatar'), or None when no mouth is found.
    cam: x, y, w, h of the part of the clip that holds the streamer. skin: B,G,R around an avatar's
    mouth, which keeps the tracker off other pink things on screen."""
    import cv2
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        p = _download(FACE_URL, log)
        lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(p)), running_mode=vision.RunningMode.VIDEO,
            min_face_detection_confidence=0.3, min_tracking_confidence=0.3))
    except Exception as e:  # not installed, or no libEGL (apt install libegl1 libgles2)
        log(f"no face tracking ({e}); only avatars can be followed")
        lm = None
    x, y, w, h = cam
    c = cv2.VideoCapture(str(clip))
    fps = c.get(cv2.CAP_PROP_FPS) or 30
    every = max(1, round(fps / 15))
    t, lip, blobs, i = [], [], [], 0
    while c.grab():
        if i % every == 0:
            f = c.retrieve()[1][y:y + h, x:x + w]
            v = np.nan
            if lm:
                r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                 data=np.ascontiguousarray(f[..., ::-1])), int(i / fps * 1000))
                if r.face_landmarks:
                    L = r.face_landmarks[0]
                    P = [np.array([L[k].x * f.shape[1], L[k].y * f.shape[0]]) for k in (13, 14, 10, 152)]
                    v = np.linalg.norm(P[0] - P[1]) / (np.linalg.norm(P[2] - P[3]) + 1e-6)
            t.append(i / fps)
            lip.append(v)
            blobs.append(_lips(f))
        i += 1
    if len(t) < 10:
        return None
    lip = np.array(lip)
    found = np.isfinite(lip).mean()
    if kind == "auto":
        big = np.median([max((b[4] for b in bs), default=0) for bs in blobs])
        kind = "avatar" if found < 0.65 and big > 400 else "face"
    if kind == "avatar":
        tr = _track(blobs, skin)
        sig = tr[:, 3] / (np.nanmedian(tr[:, 2]) + 1e-6)
    elif found > 0.3:
        sig = lip
    else:
        return None
    # capped, so one jump (a laugh opening, a tracking slip) can't pass for a sentence
    return np.array(t), np.minimum(np.abs(np.diff(sig, prepend=sig[:1])), CAP * MOVING[kind]), kind


# ---------- who ----------

def phrases(words, gap=0.25, longest=3.0):
    """Runs of words nobody else can have interrupted: split at pauses and sentence ends."""
    out = []
    for w in words:
        if out and w["s"] - out[-1][-1]["e"] < gap and w["e"] - out[-1][0]["s"] < longest \
                and not re.search(r"[.?!]$", out[-1][-1]["t"]):
            out[-1].append(w)
        else:
            out.append([w])
    return out


def _clusters(E, join):
    """Average-link clustering of unit vectors."""
    groups, S = [[i] for i in range(len(E))], E @ E.T
    while len(groups) > 1:
        best = max(((S[np.ix_(a, b)].mean(), i, j) for i, a in enumerate(groups)
                    for j, b in enumerate(groups) if i < j))
        if best[0] < join:
            break
        groups[best[1]] += groups.pop(best[2])
    return groups


def who(x, units, m, embed, join=0.35, rounds=6):
    """units: [(start, end)] -> [(W|B|Y, confidence 0.5..1)]."""
    n = len(units)
    if not n:
        return []

    def cut(s, e):
        pad = max(0.0, (1.0 - (e - s)) / 2)
        z = x[int(max(0, s - pad) * SR):int((e + pad) * SR)]
        return z if len(z) >= SR // 2 else np.pad(z, (0, SR // 2 - len(z)))
    E = np.stack([embed(cut(s, e)) for s, e in units])
    dur = np.array([min(3.0, e - s) for s, e in units])
    # mouth evidence per phrase: log movement against the middle of this clip's own range
    M, still = np.zeros(n), False
    if m is not None:
        t, d, kind = m
        g = np.array([np.nanmean(d[(t >= s - 0.05) & (t <= e + 0.05)]) if
                      np.isfinite(d[(t >= s - 0.05) & (t <= e + 0.05)]).sum() >= 3 else np.nan for s, e in units])
        lg = np.log(g + 1e-3)
        if np.isfinite(lg).sum() >= 2:
            lo, hi = np.nanpercentile(lg, [10, 90])
            floor = np.log(MOVING[kind] + 1e-3)
            if hi - lo < 0.7:  # everything moves alike: one side only, judge by the usual level
                mid = floor
            else:
                mid = np.clip((lo + hi) / 2, floor - 0.7, floor + 0.7)
            still = np.nanmax(lg) < floor  # wrong thing tracked, or the streamer never speaks
            M = np.nan_to_num(np.clip((lg - mid) * 2.0, -2.5, 2.5))
            M *= 0 if still else np.clip(dur / 0.8, 0.4, 1)
    if n == 1:
        L, V = M, np.zeros(1)
    else:
        # start from voice groups, each group voted streamer/other by its mouths
        lab = np.zeros(n)
        for g in _clusters(E, join):
            lab[g] = np.sign(M[g].sum()) or 1.0
        if not M.any():  # no mouth to go by: whoever talks most is taken for the streamer
            lab[:] = -1
            lab[max(_clusters(E, join), key=lambda g: dur[g].sum())] = 1
        if M.sum() > 0 and len(_clusters(E, join)) == 1:
            return [(W, 0.95)] * n  # one voice in the whole clip and the mouth moves with it
        L, V = lab, np.zeros(n)
        for _ in range(rounds):
            V = np.zeros(n)
            for i in range(n):
                o = np.arange(n) != i
                a, b = o & (lab > 0), o & (lab < 0)
                if a.any() and b.any():
                    ca = (E[a] * dur[a, None]).sum(0)
                    # nearest other voice, not the average of all other voices
                    others = [E[np.array(q)].mean(0) for q in _clusters(E[b], join) for q in [np.flatnonzero(b)[q]]]
                    sim = float(E[i] @ ca / np.linalg.norm(ca))
                    V[i] = 9 * (sim - max(float(E[i] @ c / np.linalg.norm(c)) for c in others))
            L = np.clip(V, -3, 3) + M
            new = np.where(L == 0, lab, np.sign(L))
            if (new == lab).all():
                break
            lab = new
    out = [None] * n
    rest = [i for i in range(n) if L[i] < 0]
    groups = sorted(_clusters(E[rest], join), key=lambda g: units[rest[g[0]]][0]) if rest else []
    groups = sorted(groups, key=lambda g: -dur[[rest[k] for k in g]].sum())[:2] if len(groups) > 2 else groups
    name = {rest[k]: (B, Y)[min(c, 1)] for c, g in enumerate(groups) for k in g}
    for i in range(n):
        conf = 1 / (1 + float(np.exp(-abs(L[i]))))
        if M[i] * V[i] < 0 and min(abs(M[i]), abs(V[i])) > 0.4:  # mouth and voice say different things
            conf = min(conf, 0.6)
        if m is None or still or M[i] == 0:  # mouth hidden, turned away or not found
            conf = min(conf, 0.7)
        out[i] = (W if L[i] >= 0 else name.get(i, B), conf)
    return out


MOVING = {"face": 0.007, "avatar": 0.045}  # mean mouth movement per step that means "talking"
CAP = 2.5
SURE = 0.9     # speakers below this confidence are marked for checking


# ---------- captions ----------

def chunk(ph, most=3):
    """A phrase -> captions of 1-4 words: broken at punctuation, then into even pieces."""
    parts, out = [[]], []
    for w in ph:
        parts[-1].append(w)
        if re.search(r"[,.?!]$", w["t"]):
            parts.append([])
    for p in filter(None, parts):
        if out and len(p) == 1 and len(out[-1]) < most and p[0]["s"] - out[-1][-1]["e"] < 0.15 \
                and p[0]["e"] - p[0]["s"] < 0.35:
            out[-1] = out[-1] + p  # "..., bro."
            continue
        n = 1 if len(p) == most + 1 else -(-len(p) // most)
        cuts = [round(k * len(p) / n) for k in range(n + 1)]
        out += [p[i:j] for i, j in zip(cuts, cuts[1:])]
    return out


def respell(words, names):
    """names: "Dantes" fixes near misses ("Dante's"); "Closey=Cloakzy" fixes one known mishearing."""
    from .transcribe import _dist
    known = dict((_norm(a), b) for a, b in (n.split("=", 1) for n in names if "=" in n))
    plain = [n for n in names if "=" not in n]
    for w in words:
        k = _norm(w["t"])
        new = known.get(k) or next((n for n in plain if len(n) >= 5 and k[:1] == _norm(n)[:1]
                                    and _dist(k, _norm(n)) <= (1 if len(n) < 8 else 2)), None)
        if new:
            w["t"] = new + re.search(r"[,.?!]*$", w["t"]).group()
    return words


# ---------- draft / burn ----------

def audio(clip, rate=SR, channels=1):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), "-ac", str(channels), "-ar", str(rate),
                          "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def draft(clip: Path, cam=(0, 0, 1080, 800), kind="auto", names=(), skin=None, log=print):
    from .speakers import Embedder
    x = audio(clip)
    voices = np.frombuffer(isolate(clip, log), np.float32)
    words, dropped = hear(x, voices, log)
    words = respell(words, names)
    m = mouth(clip, cam, kind, skin, log)
    log(f"mouth: {m[2] if m else 'not found, speakers come from the voice only'}")
    ph = phrases(words)
    lab = who(x, [(p[0]["s"], p[-1]["e"]) for p in ph], m, Embedder(log))
    rows = []
    for p, (sp, conf) in zip(ph, lab):
        for c in chunk(p):
            note, mark = [], "?"
            if not all(w["sure"] for w in c):
                note.append("words? " + " ".join(w["t"] if w["sure"] else f"[{w['t']}|{w['alt'] or '-'}]" for w in c))
                if all(w["ok"] for w in c):
                    mark = "~"
            if conf < SURE:
                note.append(f"speaker? {conf:.0%}")
                mark = "?"
            if c[0].get("late", 0) > 0.3:
                note.append("start time? the models differ")
                mark = "?"
            s = c[0]["s"]
            rows.append([s, max(c[-1]["e"], s + 0.25), sp, " ".join(w["t"] for w in c),
                         ("~" if note and mark == "~" else "") + "; ".join(note)])
    for z in _group(dropped):
        rows.append([z[0][0], z[-1][1], "-", " ".join(w[2] for w in z), "maybe a line here: only one model heard it"])
    # loud speech-like stretches nobody transcribed
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    for r in get_speech_timestamps(voices, VadOptions(min_silence_duration_ms=250, min_speech_duration_ms=250)):
        a, b = r["start"] / SR, r["end"] / SR
        if not any(q[0] < b and q[1] > a for q in rows):
            rows.append([a, b, "-", "", "voice here but no words found"])
    rows.sort(key=lambda r: r[0])
    for a, b in zip(rows, rows[1:]):
        if b[2] != "-" and a[2] != "-" and a[1] > b[0] > a[0]:
            a[1] = b[0]
    return rows


def _group(ws, gap=0.6):
    out = []
    for w in sorted(ws):
        if out and w[0] - out[-1][-1][1] < gap:
            out[-1].append(w)
        else:
            out.append([w])
    return out


HEAD = """# W = streamer (white), B = second voice (light blue), Y = third voice (yellow), - = left out
# "?" = check this line, "~" = probably right (one of three models heard something else). Fix words, times or the letter, then: python -m autoclipper.subs burn CLIP
"""


LOOK = "# look "  # clips from --captions: the caption style, and the copy without captions to burn on


def free(path: Path):
    """`path`, or path_2, path_3... : an existing file may be one you approved or edited."""
    n, p = 2, path
    while p.exists():
        n, p = n + 1, path.with_stem(f"{path.stem}_{n}")
    return p


def look_of(path: Path):
    line = next((x for x in path.read_text(encoding="utf-8").splitlines() if x.startswith(LOOK)), None)
    return line and json.loads(line[len(LOOK):])


def keep(clip: Path, lines, ass_path: Path, **look):
    """--captions: save the caption text as CLIP.subs.txt, and make the captions from that file, so a
    later `burn` gives the same picture except for what was edited. -> (ass file, copy without captions)"""
    txt = clip.with_suffix(".subs.txt")
    if txt.exists():
        txt.rename(free(txt))
    clean = clip.parent / "no_captions" / clip.name
    clean.parent.mkdir(exist_ok=True)
    # a line under 0.01 s was never visible, and the file can't hold it
    write([[*ln, ""] for ln in lines if round(ln[1], 2) > round(ln[0], 2)], txt,
          dict(look, clip=f"no_captions/{clip.name}"))
    return write_captions(parse(txt), ass_path, **look), clean


def write(rows, path: Path, look=None):
    path.write_text(HEAD + (f"{LOOK}{json.dumps(look)}\n" if look else "") + "".join(
        f"{'~' if n[:1] == '~' else '?' if n else ' '} {s:6.2f} {e:6.2f} | {sp} | {t}{'   # ' + n.lstrip('~') if n else ''}\n"
        for s, e, sp, t, n in rows), encoding="utf-8")


def parse(path: Path):
    rows = []
    for k, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("   # ")[0].rstrip()
        if not line.strip() or line.startswith("#"):
            continue
        m = re.match(r"^[?~]?\s*([\d.]+)\s+([\d.]+)\s*\|\s*([WBY-])\s*\|\s*(.*)$", line)
        if not m or float(m[2]) <= float(m[1]):
            sys.exit(f"{path.name} line {k}: can't read {line!r}")
        if m[3] != "-" and m[4]:
            rows.append((float(m[1]), float(m[2]), m[3], m[4]))
    return sorted(rows)


def _font(name):
    out = subprocess.run(["fc-match", "-f", "%{file}|%{index}|%{family}|%{style}", name], capture_output=True, text=True)
    return out.stdout.split("|")


def fit(text, size, width, font="Inter Black"):
    """Largest font size <= size at which every line of `text` is narrower than `width` px."""
    from PIL import ImageFont
    f = ImageFont.truetype(_font(font)[0], 200)
    widest = max(f.getlength(t) for t in text.split("\\N")) / 200
    # libass scales fonts by line height, not em size: cap at 1.0 to stay on the safe side
    return min(size, int(width / widest))


def clean_hook(text, setup: Path):
    """"\\n" typed for "\\N" would shrink the hook to one tiny line. The setup file's "_never" words
    ({regex: what to write instead}) stop the burn: a name spelled wrong can't be fixed after posting."""
    text = re.sub(r"\s*(?:\\n|\n)\s*", r"\\N", text)
    never = json.loads(setup.read_text(encoding="utf-8")).get("_never", {}) if setup.exists() else {}
    for pat, say in never.items():
        if m := re.search(pat, text.replace(r"\N", " "), re.I):
            sys.exit(f"hook says {m[0]!r}: {say}")
    return text


def ass(rows, hook=None, y=668, hook_y=830, size=76, hook_len=2.0):
    st = lambda n, c, sz, y, box: (f"Style: {n},{'Inter ExtraBold' if box else 'Inter Black'},{sz},{c},{c},"  # noqa: E731
                                   + ("&H28000000,&H28000000" if box else "&H00000000,&H00000000")
                                   + f",0,0,0,0,100,100,0,0,{3 if box else 1},{14 if box else 7},0,8,{EDGE},{EDGE},{y},1\n")
    out = ("[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 2\n\n[V4+ Styles]\n"
           "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,"
           "Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,"
           "MarginV,Encoding\n"
           + st("W", _style_color("white"), size, y, False) + st("B", _style_color("softblue"), size, y, False)
           + st("Y", _style_color("#FFD400"), size, y, False) + st("H", _style_color("white"), 62, hook_y, True)
           + "\n[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n")
    room = 1080 - 2 * EDGE - 14
    if hook:
        z = fit(hook, 62, room - 28, "Inter ExtraBold")
        out += f"Dialogue: 0,{_ass_time(0)},{_ass_time(hook_len)},H,,0,0,0,,{{\\fs{z}}}{hook}\n"
    shrunk = []
    for i, (s, e, sp, t) in enumerate(rows):
        t = " ".join(censor(w) for w in t.replace("{", "").replace("}", "").split()).upper()
        z = fit(t, size, room)
        if z < size:
            shrunk.append(t)
        # talking over someone: whoever started first stays on top
        under = any(a < s < b and q != sp for a, b, q, _ in rows[:i])
        out += (f"Dialogue: 1,{_ass_time(s)},{_ass_time(e)},{sp},,0,0,{y + int(size * 1.2) if under else 0},,"
                f"{{\\fs{z}}}{t}\n")
    return out, shrunk


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m autoclipper.subs", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["draft", "burn"])
    ap.add_argument("clip", type=Path)
    ap.add_argument("--cam", default="0,0,1080,800", help="x,y,w,h of the streamer in the clip, pixels")
    ap.add_argument("--mouth", choices=["auto", "face", "avatar"], default="auto")
    ap.add_argument("--skin", help="avatar only: B,G,R colour around its mouth")
    ap.add_argument("--names", default="", help='names to spell right: "Dantes,Closey=Cloakzy"')
    ap.add_argument("--streamer", help="take cam, mouth, names and y from the setup file")
    ap.add_argument("--setup", type=Path, default=Path("/mnt/project-files/jobo-setups/captions.json"))
    ap.add_argument("--hook", help="hook text; \\N for a new line")
    ap.add_argument("--y", type=int, default=668, help="top of the captions, px")
    ap.add_argument("--hook-y", type=int, default=830)
    ap.add_argument("-o", "--out", type=Path)
    a = ap.parse_args(argv)
    if a.streamer:
        setup = json.loads(a.setup.read_text(encoding="utf-8"))
        if a.streamer not in setup:
            sys.exit(f"{a.streamer} is not in {a.setup}: {', '.join(setup)}")
        ap.set_defaults(**setup[a.streamer])  # what is typed on the command line still wins
        a = ap.parse_args(argv)
    names = [n.strip() for n in a.names.split(",") if n.strip()]
    txt = a.clip.with_suffix(".subs.txt")
    if a.step == "draft":
        if txt.exists():
            sys.exit(f"{txt} exists (your edits?); delete it to start over")
        rows = draft(a.clip, tuple(map(int, a.cam.split(","))), a.mouth, names,
                     a.skin and [float(v) for v in a.skin.split(",")])
        write(rows, txt)
        print(txt.read_text(encoding="utf-8"))
        print(f"{sum(bool(r[4]) for r in rows)} of {len(rows)} lines to check -> {txt}")
        return
    if a.out and a.out.exists():
        sys.exit(f"{a.out} exists; pick another name")
    out = a.out or free(a.clip.with_name(a.clip.stem + "_captions.mp4"))
    hook = clean_hook(a.hook, a.setup) if a.hook else None
    sub, src, look = a.clip.with_suffix(".ass"), a.clip, look_of(txt)
    if look:
        if hook:
            sys.exit(f'burn without --hook, then: python -m autoclipper hook "{out}" "{a.hook}"')
        src, shrunk = a.clip.parent / look.pop("clip"), []
        if not src.exists():  # CLIP itself already has captions in the picture
            sys.exit(f"{src} is gone, so there is no copy without captions to burn on")
        write_captions(parse(txt), sub, **look)
    else:
        text, shrunk = ass(parse(txt), hook, a.y, a.hook_y)
        sub.write_text(text, encoding="utf-8")
    esc = str(sub).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", f"ass='{esc}'", "-c:v", "libx264",
                    "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "copy",
                    "-movflags", "+faststart", str(out)], check=True)
    for t in shrunk:
        print(f"made smaller to fit the screen: {t}")
    print(out)


if __name__ == "__main__":
    main()
