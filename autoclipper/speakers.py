"""Who is talking: the streamer on facecam (primary) or someone else (Discord, duo partner...).

The streamer's own mic is by far the most common voice in their VOD, so we sample speech from
across the analyzed audio, embed it with a speaker-recognition model and take the densest
voice cluster as the primary. Other recurring voices become secondary references. Caption
words are then labeled by comparing short windows around them against those references.
"""
import os
import urllib.request
import wave
from pathlib import Path

import numpy as np

SR = 16000
MODEL_DIR = Path.home() / ".autoclipper" / "models"
MODEL_NAME = "wespeaker_en_voxceleb_resnet34_LM.onnx"
MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
             f"speaker-recongition-models/{MODEL_NAME}")
SAME = 0.5          # cosine similarity above which two windows count as the same voice
WIN, HOP = 1.5, 0.25  # labeling windows inside a clip (seconds)


def _model_path(log=print) -> str:
    p = MODEL_DIR / MODEL_NAME
    if not p.exists():
        log("downloading speaker-recognition model...")
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        with urllib.request.urlopen(urllib.request.Request(
                MODEL_URL, headers={"User-Agent": "autoclipper"}), timeout=300) as r:
            tmp.write_bytes(r.read())
        tmp.rename(p)
    return str(p)


class Embedder:
    def __init__(self, log=print):
        import sherpa_onnx
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=_model_path(log), num_threads=max(1, (os.cpu_count() or 2)))
        self.ext = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        s = self.ext.create_stream()
        s.accept_waveform(sample_rate=SR, waveform=x.astype(np.float32))
        s.input_finished()
        e = np.asarray(self.ext.compute(s), dtype=np.float32)
        return e / (np.linalg.norm(e) + 1e-9)


def read(wav: Path, start: float, end: float) -> np.ndarray:
    with wave.open(str(wav), "rb") as w:
        n = w.getnframes()
        a, b = max(0, int(start * SR)), min(n, int(end * SR))
        w.setpos(a)
        return np.frombuffer(w.readframes(max(0, b - a)), np.int16).astype(np.float32) / 32768


def _speech(x: np.ndarray):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(min_silence_duration_ms=300, speech_pad_ms=100, min_speech_duration_ms=800)
    return [(t["start"] / SR, t["end"] / SR) for t in get_speech_timestamps(x, opts)]


def _cluster(E: np.ndarray, min_size: int):
    """Greedy density clustering on unit vectors -> list of (centroid, member indices)."""
    left = np.arange(len(E))
    out = []
    while len(left) >= min_size:
        S = E[left] @ E[left].T
        seed = int(np.argmax((S > SAME).sum(1)))
        c = E[left][S[seed] > SAME].mean(0)
        for _ in range(5):  # refine around the centroid
            c /= np.linalg.norm(c) + 1e-9
            mem = left[E[left] @ c > SAME]
            if len(mem) == 0:
                break
            c = E[mem].mean(0)
        c /= np.linalg.norm(c) + 1e-9
        mem = left[E[left] @ c > SAME]
        if len(mem) < min_size:
            break
        out.append((c, mem))
        left = np.setdiff1d(left, mem)
    return out


class Voices:
    """primary: centroid of the streamer's voice; others: centroids of recurring other voices."""

    def __init__(self, primary, others, stats):
        self.primary, self.others, self.stats = primary, others, stats

    def margin(self, e: np.ndarray) -> float:
        """> 0: sounds like the primary; < 0: sounds like someone else."""
        p = float(e @ self.primary)
        o = max([float(e @ c) for c in self.others], default=SAME - 0.15)
        return p - o


def learn(pieces, embed: Embedder, log=print, n_chunks=160, chunk=20.0) -> Voices:
    """pieces: [(wav, vod_offset, loudness)] as built by the CLI."""
    spans = [(wav, len(l)) for wav, _, l in pieces if wav is not None]
    total = sum(n for _, n in spans)
    E = []
    for k in range(n_chunks):
        pos = total * (k + 0.5) / n_chunks
        for wav, n in spans:
            if pos < n:
                break
            pos -= n
        x = read(wav, pos, min(n, pos + chunk))
        for a, b in _speech(x):
            t = a
            while b - t >= 1.0:  # 1-3 s windows of continuous speech
                e2 = min(b, t + 3.0)
                E.append(embed(x[int(t * SR):int(e2 * SR)]))
                t = e2
    if len(E) < 20:
        raise RuntimeError("not enough speech to learn the streamer's voice")
    E = np.stack(E)
    # small clusters matter: a teammate who talks less is still someone else's voice
    clusters = _cluster(E, min_size=max(8, len(E) // 50))
    if not clusters:
        raise RuntimeError("couldn't find a dominant voice")
    primary = clusters[0][0]
    # a cluster close to the primary is the streamer in another state (yelling, whispering)
    clusters = [clusters[0]] + [(c, m) for c, m in clusters[1:] if float(c @ primary) < SAME]
    others = [c for c, _ in clusters[1:]]
    stats = {"windows": len(E), "clusters": [len(m) for _, m in clusters]}
    log(f"voices: {len(E)} speech windows, primary {len(clusters[0][1])}, "
        f"others {[len(m) for _, m in clusters[1:]]}")
    return Voices(primary, others, stats)


def label_words(wav: Path, off: float, words, voices: Voices, embed: Embedder, segs=()):
    """words: [(start, end, text)] on the VOD clock -> [(start, end, text, is_primary, margin)].
    segs: Whisper's sentence segments [(start, end, text)], used to place speaker changes."""
    if not words:
        return []
    a = min(w[0] for w in words) - WIN
    b = max(w[1] for w in words) + WIN
    x = read(wav, max(0.0, a - off), b - off)
    base = max(0.0, a - off) + off  # VOD time of x[0]
    centers, margins = [], []
    t = 0.0
    while t + WIN <= len(x) / SR:
        seg = x[int(t * SR):int((t + WIN) * SR)]
        if np.sqrt(np.mean(seg ** 2)) > 1e-3:
            centers.append(base + t + WIN / 2)
            margins.append(voices.margin(embed(seg)))
        t += HOP
    centers, margins = np.array(centers), np.array(margins)
    scores = []
    for s, e, _ in words:
        mid = (s + e) / 2
        near = np.abs(centers - mid) <= max(0.3, (e - s) / 2 + 0.15)
        if not near.any():
            near = np.abs(centers - mid) == np.abs(centers - mid).min()
        scores.append(float(margins[near].mean()))
    # a lone word flipped against both neighbours on a weak margin is almost always noise
    lab = [sc > 0 for sc in scores]
    for i in range(1, len(lab) - 1):
        if lab[i - 1] == lab[i + 1] != lab[i] and abs(scores[i]) < 0.08:
            lab[i] = lab[i - 1]
    lab = _refine_boundaries(words, lab, x, base, embed)
    if segs:
        lab = _snap_to_sentences(words, lab, scores, segs)
    return [(s, e, txt, l, sc) for (s, e, txt), l, sc in zip(words, lab, scores)]


def _clip(x, base, a, b, min_len=0.0):
    if b - a < min_len:
        mid = (a + b) / 2
        a, b = mid - min_len / 2, mid + min_len / 2
    return x[max(0, int((a - base) * SR)):max(0, int((b - base) * SR))]


def _refine_boundaries(words, lab, x, base, embed, side=1.6):
    """Windows centred on a word smear across a speaker change, so the first word of a new
    speaker often gets the previous speaker's label. At each change, compare the words right
    at the change with the audio just before and just after it, in this clip's own acoustics."""
    lab = list(lab)
    i = 0
    while i < len(lab) - 1:
        if lab[i] == lab[i + 1]:
            i += 1
            continue
        j = i + 1  # change between words i and j
        cands = [k for k in (i - 1, i, j, j + 1) if 0 <= k < len(words)]
        before = [k for k in range(i, -1, -1) if lab[k] == lab[i] and k not in cands]
        after = [k for k in range(j, len(words)) if lab[k] == lab[j] and k not in cands]
        # references: up to `side` seconds of the runs either side, minus the words in question
        ref = {}
        for name, ks, l in (("a", before, lab[i]), ("b", after, lab[j])):
            ks = [k for k in ks if abs(words[k][0] - words[i][1]) < 6][:6]
            if not ks:
                continue
            seg = [_clip(x, base, words[k][0] - 0.05, words[k][1] + 0.05) for k in sorted(ks)]
            seg = np.concatenate(seg) if seg else np.zeros(0)
            if len(seg) >= 0.8 * SR:
                ref[name] = (embed(seg[: int(side * SR)] if name == "b" else seg[-int(side * SR):]), l)
        if len(ref) == 2:
            for k in cands:
                if k not in (i, j):
                    continue
                e = embed(_clip(x, base, words[k][0] - 0.1, words[k][1] + 0.1, min_len=0.7))
                sa, sb = float(e @ ref["a"][0]), float(e @ ref["b"][0])
                if abs(sa - sb) > 0.05:
                    lab[k] = ref["a"][1] if sa > sb else ref["b"][1]
        i = j
    return lab


def _snap_to_sentences(words, lab, scores, segs, weak=0.25):
    """A speaker change one word away from a Whisper sentence break is almost always really
    at the break (word timings blur at turns): move the edge word to its own sentence's
    speaker, unless the voice evidence for that word is strong."""
    def seg_of(w):
        mid = (w[0] + w[1]) / 2
        return min(range(len(segs)), key=lambda k: 0 if segs[k][0] - 0.05 <= mid <= segs[k][1] + 0.05
                   else min(abs(mid - segs[k][0]), abs(mid - segs[k][1])) + 1)
    sid = [seg_of(w) for w in words]
    lab = list(lab)
    n = len(words)
    for i in range(n - 1):
        j = i + 1
        if lab[i] == lab[j]:
            continue
        # word i starts a sentence that otherwise belongs to j's speaker
        if sid[i] == sid[j] and (i == 0 or sid[i - 1] != sid[i]) and abs(scores[i]) < weak:
            lab[i] = lab[j]
        # word j ends a sentence that otherwise belongs to i's speaker
        elif sid[i] == sid[j] and (j == n - 1 or sid[j + 1] != sid[j]) and abs(scores[j]) < weak:
            lab[j] = lab[i]
    return lab
