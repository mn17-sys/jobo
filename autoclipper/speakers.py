"""Who is talking: tells the main streamer apart from a second voice (duo partner, guest,
Discord call) so captions can color them differently.

Each transcribed word gets a voice fingerprint (a WeSpeaker ResNet34 embedding of the ~1.5s
around it, run with onnxruntime, which faster-whisper already installs). The streamer is the
voice that dominates the run, or the saved voice profile from an earlier run. In each clip,
words are split into two groups, and the group that sounds clearly unlike the streamer is
labeled the second voice."""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 16000
MAIN, OTHER = 0, 1
PROFILES = Path.home() / ".autoclipper" / "voices.json"
MODEL_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
MODEL_FILE = "voxceleb_resnet34_LM.onnx"
WIN = 1.5          # seconds of audio fingerprinted around each word
SPLIT = 0.35       # two groups in a clip count as two people below this centroid similarity
OTHER_MAX = 0.45   # ...and the second group must sound this unlike the streamer
MIN_OTHER = 2      # words needed before anything is labeled as the second voice


# --- features: Kaldi-style 80-bin log-mel fbank (what WeSpeaker was trained on) ------------

@lru_cache(maxsize=1)
def _mel_bank(n_fft=512, n_mels=80, lo=20.0, hi=SR / 2):
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    m_lo, m_hi = mel(lo), mel(hi)
    centers = np.linspace(m_lo, m_hi, n_mels + 2)
    freqs = mel(np.arange(n_fft // 2 + 1) * SR / n_fft)
    bank = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    for i in range(n_mels):
        l, c, r = centers[i], centers[i + 1], centers[i + 2]
        up, down = (freqs - l) / (c - l), (r - freqs) / (r - c)
        bank[i] = np.maximum(0.0, np.minimum(up, down))
    return bank


def fbank(x: np.ndarray) -> np.ndarray:
    """x: float waveform in [-1, 1] at 16 kHz -> (frames, 80), mean-normalized."""
    x = x.astype(np.float32) * 32768.0
    flen, shift = 400, 160
    if len(x) < flen:
        x = np.pad(x, (0, flen - len(x)))
    n = 1 + (len(x) - flen) // shift
    idx = np.arange(flen)[None, :] + shift * np.arange(n)[:, None]
    fr = x[idx]
    fr = fr - fr.mean(axis=1, keepdims=True)
    fr = np.concatenate([fr[:, :1] * 0.03, fr[:, 1:] - 0.97 * fr[:, :-1]], axis=1)
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(flen) / (flen - 1))) ** 0.85
    spec = np.abs(np.fft.rfft(fr * win, 512)) ** 2
    feats = np.log(np.maximum(spec @ _mel_bank().T, np.finfo(np.float32).eps))
    return (feats - feats.mean(axis=0, keepdims=True)).astype(np.float32)


# --- embeddings ----------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _session():
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(MODEL_REPO, MODEL_FILE)
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def available() -> bool:
    try:
        _session()
        return True
    except Exception:
        return False


def embed(x: np.ndarray) -> np.ndarray:
    s = _session()
    e = s.run(None, {s.get_inputs()[0].name: fbank(x)[None]})[0][0]
    return e / (np.linalg.norm(e) + 1e-9)


def word_embeddings(samples: np.ndarray, words, t0: float) -> np.ndarray:
    """One fingerprint per word. samples start at VOD time t0; words are (start, end, text)
    in VOD time. Returns (len(words), 256)."""
    out = []
    half = int(WIN * SR / 2)
    for a, b, _ in words:
        c = int(((a + b) / 2 - t0) * SR)
        lo, hi = max(0, c - half), min(len(samples), c + half)
        if hi - lo < SR // 2:  # too close to the edge: widen inward
            lo, hi = max(0, hi - 2 * half), min(len(samples), lo + 2 * half)
        out.append(embed(samples[lo:hi]))
    return np.array(out, np.float32).reshape(len(out), -1)


# --- deciding who is who -------------------------------------------------------------------

def _two_groups(E: np.ndarray):
    """Spherical 2-means. Returns (labels, centroid_a, centroid_b)."""
    sims = E @ E.T
    i, j = np.unravel_index(np.argmin(sims), sims.shape)
    ca, cb = E[i], E[j]
    lab = np.zeros(len(E), int)
    for _ in range(20):
        new = (E @ cb > E @ ca).astype(int)
        if (new == lab).all() and _ > 0:
            break
        lab = new
        if lab.all() or not lab.any():
            break
        ca, cb = E[lab == 0].mean(0), E[lab == 1].mean(0)
        ca, cb = ca / np.linalg.norm(ca), cb / np.linalg.norm(cb)
    return lab, ca, cb


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def streamer_voice(per_clip, saved=None) -> np.ndarray:
    """The main streamer's voice: the saved profile if any, else the voice that does most of
    the talking across every clip of the run."""
    E = np.concatenate([e for e in per_clip if len(e)]) if per_clip else np.zeros((0, 256))
    if saved is not None:
        return _unit(np.asarray(saved, np.float32))
    if len(E) < 2:
        return _unit(E.mean(0)) if len(E) else None
    lab, ca, cb = _two_groups(E)
    if float(ca @ cb) >= SPLIT:  # really one voice
        return _unit(E.mean(0))
    return ca if (lab == 0).sum() >= (lab == 1).sum() else cb


def label_clip(E: np.ndarray, ref: np.ndarray) -> list[int]:
    """MAIN/OTHER per word for one clip."""
    n = len(E)
    if n < MIN_OTHER + 1 or ref is None:
        return [MAIN] * n
    lab, ca, cb = _two_groups(E)
    if float(ca @ cb) >= SPLIT:
        return [MAIN] * n
    sa, sb = float(ca @ ref), float(cb @ ref)
    other = 1 if sb < sa else 0
    if min(sa, sb) > OTHER_MAX or (lab == other).sum() < MIN_OTHER:
        return [MAIN] * n
    out = [OTHER if l == other else MAIN for l in lab]
    # smooth single-word flips inside a run of the other speaker's words
    for k in range(1, n - 1):
        if out[k - 1] == out[k + 1] != out[k]:
            out[k] = out[k - 1]
    return out


def load_profile(streamer: str | None):
    if not streamer or not PROFILES.exists():
        return None
    try:
        return json.loads(PROFILES.read_text()).get(streamer.lower())
    except Exception:
        return None


def save_profile(streamer: str | None, per_clip, labels):
    """Remember the streamer's voice (mean of the words labeled MAIN), blended with any
    earlier profile."""
    if not streamer:
        return
    main = [e[i] for e, ls in zip(per_clip, labels) for i, l in enumerate(ls) if l == MAIN]
    if len(main) < 10:
        return
    v = _unit(np.mean(main, axis=0))
    try:
        data = json.loads(PROFILES.read_text()) if PROFILES.exists() else {}
    except Exception:
        data = {}
    old = data.get(streamer.lower())
    if old is not None:
        v = _unit(0.5 * v + 0.5 * np.asarray(old, np.float32))
    data[streamer.lower()] = [round(float(x), 5) for x in v]
    PROFILES.parent.mkdir(parents=True, exist_ok=True)
    PROFILES.write_text(json.dumps(data))


def by_sentence(words, labels, pause=0.5):
    """One speaker per sentence: a sentence (ended by . ! ? or a pause) takes its words'
    majority label, so a line isn't split between two people mid-way. words: (start, end,
    text, ...) in time order."""
    out, sent, last = list(labels), [], [MAIN]

    def flush():
        if sent:
            votes = sum(1 if out[i] == OTHER else -1 for i in sent)
            who = OTHER if votes > 0 else MAIN if votes < 0 else last[0]  # tie: same as before
            for i in sent:
                out[i] = who
            last[0] = who
        sent.clear()

    for i, w in enumerate(words):
        if sent and w[0] - words[sent[-1]][1] > pause:
            flush()
        sent.append(i)
        if w[2].rstrip('"\'').endswith((".", "!", "?")):
            flush()
    flush()
    return out
