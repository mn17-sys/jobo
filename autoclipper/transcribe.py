"""Local speech-to-text with faster-whisper; only the candidate windows get transcribed."""
import os
import re
from functools import lru_cache
from pathlib import Path

SR = 16000

# Whisper's usual misspellings of stream words. Applied after transcription: steering Whisper
# with a prompt instead can make it silently skip whole sentences.
FIXES = {"fortnight": "Fortnite", "fortnights": "Fortnite's", "lacey": "Lacy",
         "lacey's": "Lacy's"}


@lru_cache(maxsize=1)
def _model(size: str):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain CDN download, no xet servers
    from faster_whisper import WhisperModel
    return WhisperModel(size, device="cpu", compute_type="int8")


def _read(wav: Path, start: float, end: float):
    import wave
    import numpy as np
    with wave.open(str(wav), "rb") as w:
        n = w.getnframes()
        a, b = max(0, int(start * SR)), min(n, int(end * SR))
        w.setpos(a)
        return np.frombuffer(w.readframes(max(0, b - a)), np.int16).astype(np.float32) / 32768


def _run(x, size, t0):
    segs, words = [], []
    # temperature 0 only: the default random fallback gives different words on every run
    segments, _ = _model(size).transcribe(x, word_timestamps=True, vad_filter=True,
                                          condition_on_previous_text=False, temperature=0.0,
                                          beam_size=5)
    for s in segments:
        segs.append((t0 + s.start, t0 + s.end, s.text.strip()))
        for w in s.words or []:
            words.append((t0 + w.start, t0 + w.end, w.word.strip()))
    return segs, words


def _speech_regions(x, t0):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(min_silence_duration_ms=400, speech_pad_ms=150, min_speech_duration_ms=400)
    return [(t0 + r["start"] / SR, t0 + r["end"] / SR) for r in get_speech_timestamps(x, opts)]


def fix_word(word: str, names=()) -> str:
    core = re.sub(r"^\W+|\W+$", "", word)
    rep = FIXES.get(core.lower())
    if rep is None:
        for n in names:  # e.g. "Clicks" stays, but a 1-letter slip of a long name is fixed
            if len(n) >= 5 and core.lower() != n.lower() and _dist(core.lower(), n.lower()) == 1 \
                    and core[:1].lower() == n[:1].lower():
                rep = n
                break
    return word.replace(core, rep) if rep and core else word


def _dist(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def transcribe_window(wav: Path, start: float, end: float, workdir: Path = None, size="small",
                      names=(), pad=(6.0, 3.0)):
    """Transcribe [start, end] (seconds into `wav`) with some context either side, then fill
    any stretch of speech Whisper skipped. Returns (segments, words) in wav time; only those
    overlapping [start, end]."""
    a, b = max(0.0, start - pad[0]), end + pad[1]
    x = _read(wav, a, b)
    segs, words = _run(x, size, a)
    # Whisper sometimes drops a whole sentence: re-transcribe speech regions left without words
    for ra, rb in _speech_regions(x, a):
        if rb < start or ra > end or rb - ra < 0.6:
            continue
        covered = sum(max(0.0, min(rb, we) - max(ra, ws)) for ws, we, _ in words)
        if covered < 0.3 * (rb - ra):
            ga, gb = max(a, ra - 1.0), min(b, rb + 1.0)
            s2, w2 = _run(_read(wav, ga, gb), size, ga)
            def norm(t):
                return re.sub(r"\W", "", t.lower())
            new = [w for w in w2 if ra - 0.3 <= (w[0] + w[1]) / 2 <= rb + 0.3
                   # only words in the part nobody covered, and never a repeat of a nearby word
                   and not any(min(w[1], we + 0.3) - max(w[0], ws - 0.3) > 0 for ws, we, _ in words)
                   and not any(norm(t) == norm(w[2]) and abs(ws - w[0]) < 2.5 for ws, _, t in words)]
            if new:
                words = sorted(words + new)
                segs = sorted(segs + [(new[0][0], new[-1][1], " ".join(w[2] for w in new))])
    words = [(s, e, fix_word(t, names)) for s, e, t in words if e > start and s < end]
    segs = [(s, e, " ".join(fix_word(t, names) for t in txt.split()))
            for s, e, txt in segs if e > start and s < end]
    return segs, words
