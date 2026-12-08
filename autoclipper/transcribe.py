"""Local speech-to-text with faster-whisper; only the candidate windows get transcribed.

Whisper skips speech in clips like these: quieter voices on a call, two people talking at
once, shouting over game audio, and swear words. Three things fix most of it:
  * no VAD pre-filter (it was cutting real speech), and every speech region of the clip is
    transcribed twice: once in context, once on its own (which makes Whisper deal with
    exactly that stretch); per region, the version that heard more is kept
  * a verbatim prompt, so Whisper writes what was said (swearing included) instead of a
    cleaned-up paraphrase, plus the streamer's name for spelling
  * a second of audio either side of the clip, so the first and last words aren't clipped"""
import os
from functools import lru_cache
from pathlib import Path

from .util import run

SR = 16000
PAD = 1.0  # seconds of context transcribed either side of the clip
VERBATIM = "Uh, fuck, shit, um, like... {names}"
NAMES = Path.home() / ".autoclipper" / "names.json"


def remember_names(streamer: str, given: str | None) -> list[str]:
    """Spelling hints for a streamer's captions (duo partners, friends, places). Names given
    with --names are added to the ones remembered from earlier runs."""
    import json
    try:
        data = json.loads(NAMES.read_text()) if NAMES.exists() else {}
    except (OSError, ValueError):
        data = {}
    key = (streamer or "").lower()
    names = list(data.get(key, []))
    for n in (given or "").split(","):
        n = n.strip()
        if n and n.lower() not in {x.lower() for x in names}:
            names.append(n)
    if key and given:
        data[key] = names
        NAMES.parent.mkdir(parents=True, exist_ok=True)
        NAMES.write_text(json.dumps(data, indent=1))
    return names


@lru_cache(maxsize=1)
def _model(size: str):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain CDN download, no xet servers
    from faster_whisper import WhisperModel
    return WhisperModel(size, device="cpu", compute_type="int8")


def _words(model, x, t0, prompt):
    segs, _ = model.transcribe(x, language="en", word_timestamps=True, vad_filter=False,
                               condition_on_previous_text=False, beam_size=5,
                               initial_prompt=prompt, hallucination_silence_threshold=2.0,
                               # deterministic: no random-sampling retries, so the same audio
                               # always gives the same words; and no "no speech" skipping,
                               # which dropped real lines (the region and loop checks above
                               # catch hallucinations instead)
                               temperature=0.0, no_speech_threshold=None)
    out = []
    for s in segs:
        for w in s.words or []:
            if w.word.strip():
                out.append((t0 + w.start, t0 + w.end, w.word.strip(), w.probability))
    return out


def _regions(x, gap=0.4):
    """Stretches of speech (seconds), merged across short pauses. Low threshold: it's only
    used to find where to look again, never to throw audio away."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    sp = get_speech_timestamps(x, VadOptions(threshold=0.3, min_silence_duration_ms=300,
                                             speech_pad_ms=200))
    out = []
    for r in sp:
        a, b = r["start"] / SR, r["end"] / SR
        if out and a - out[-1][1] < gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def transcribe_samples(x, size="large-v3-turbo", names=""):
    """All words in x (float32 mono 16 kHz) as (start, end, text, prob), seconds from x[0]."""
    model = _model(size)
    prompt = VERBATIM.format(names=names).strip()
    full = _words(model, x, 0.0, prompt)
    mid = lambda w: (w[0] + w[1]) / 2
    regs = _regions(x)
    keep, used = [], set()
    for k, (a, b) in enumerate(regs):
        # the voice detector often starts a beat late: give each region up to 0.3s either
        # side, but never past halfway to its neighbor
        lo_t = max(a - MARGIN, (regs[k - 1][1] + a) / 2 if k else 0.0)
        hi_t = min(b + MARGIN, (b + regs[k + 1][0]) / 2 if k + 1 < len(regs) else len(x) / SR)
        ctx = [w for w in full if lo_t <= mid(w) < hi_t and id(w) not in used]
        lo, hi = int(lo_t * SR), int(hi_t * SR)
        alone = [w for w in _words(model, x[lo:hi], lo_t, prompt) if lo_t <= mid(w) < hi_t]
        span = hi_t - lo_t
        ok = [c for c in (ctx, alone) if _plausible(c, span)]
        if ok:  # confidence-weighted word count: more heard (and heard clearly) wins
            best = max(ok, key=lambda c: sum(w[3] for w in c) + (0.5 if c is ctx else 0))
        else:   # both look like a hallucination loop: take the calmer one, loops cut down
            best = _deloop(min((ctx, alone), key=lambda c: len(c) / span))
        keep += best
        used.update(id(w) for w in ctx)
    keep += [w for w in full if id(w) not in used and w[3] >= 0.5]  # outside any region
    keep.sort(key=lambda w: w[0])
    # a word caught on both sides of a region boundary: same word, overlapping in time
    norm = lambda w: w[2].lower().strip(".,!?-")
    deduped = []
    for w in keep:
        if deduped and norm(w) == norm(deduped[-1]) and w[0] < deduped[-1][1] + 0.05:
            continue
        deduped.append(w)
    return _deloop(_drop_crammed_repeats(deduped))


def _drop_crammed_repeats(words):
    """A phrase heard by two passes can come out twice, the first copy squeezed into a
    fraction of the time. Drop that copy when the same phrase follows right after it and takes
    over twice as long (real repeats like 'don't move, don't move' take about the same time)."""
    norm = lambda w: w[2].lower().strip(".,!?-")
    out = list(words)
    for n in range(8, 2, -1):  # 3+ words: short repeats ('help me, help me') are real
        i = 0
        while i + 2 * n <= len(out):
            a, b = out[i:i + n], out[i + n:i + 2 * n]
            if [norm(w) for w in a] == [norm(w) for w in b] and a[-1][1] - a[0][0] < 0.5 * (b[-1][1] - b[0][0]):
                del out[i:i + n]
            else:
                i += 1
    return out


MARGIN = 0.3
MAX_RATE = 5.5  # words per second: faster than anyone talks, so it's a Whisper loop


def _plausible(cand, span):
    if not cand:
        return True
    rate = len(cand) / max(span, 0.5)
    conf = sum(w[3] for w in cand) / len(cand)
    return rate <= MAX_RATE and conf >= 0.45


def _deloop(words, max_rep=6):
    """Cut a phrase repeated back to back more than max_rep times (Whisper's repetition
    loop) down to max_rep. Real repeats ('don't move' x5) are left alone."""
    norm = lambda w: w[2].lower().strip(".,!?-")
    out = list(words)
    for n in (1, 2, 3, 4):
        res, i = [], 0
        while i < len(out):
            gram = [norm(w) for w in out[i:i + n]]
            reps = 1
            if len(gram) == n:
                while [norm(w) for w in out[i + reps * n:i + (reps + 1) * n]] == gram:
                    reps += 1
            if reps > 1:
                res += out[i:i + min(reps, max_rep) * n]
                i += reps * n
            else:
                res.append(out[i])
                i += 1
        out = res
    return out


def transcribe_window(wav: Path, start: float, end: float, workdir: Path, size="large-v3-turbo",
                      voices: bool = False, names: str = ""):
    """Return (segments, words, fingerprints): segments and words are (start, end, text) in
    `wav` time; fingerprints is one voice embedding per word if voices=True, else None."""
    t0 = max(0.0, start - PAD)
    piece = workdir / f"tx_{int(start)}_{int(end)}.wav"
    run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t0}", "-to", f"{end + PAD}",
         "-i", str(wav), "-ac", "1", "-ar", str(SR), str(piece)])
    import wave
    import numpy as np
    with wave.open(str(piece), "rb") as w:  # pass samples directly: avoids PyAV version issues
        samples = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    piece.unlink(missing_ok=True)
    found = transcribe_samples(samples, size, names)
    words = [(t0 + a, t0 + b, t) for a, b, t, _ in found
             if t0 + b > start and t0 + a < end]
    # sentence-ish segments for the transcript / AI review: split on pauses and punctuation
    segs, cur = [], []
    for wd in words:
        if cur and (wd[0] - cur[-1][1] > 0.8):
            segs.append(cur)
            cur = []
        cur.append(wd)
        if wd[2].endswith((".", "!", "?")):
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    segs = [(s[0][0], s[-1][1], " ".join(w[2] for w in s)) for s in segs]
    embs = None
    if voices:
        from . import speakers
        embs = speakers.word_embeddings(samples, words, t0)
    return segs, words, embs
