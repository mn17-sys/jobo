"""Fast, free transcription of whole streams with NVIDIA Parakeet (runs on any CPU).

  python -m autoclipper.stt STREAM.wav OUT.txt               # "h:mm:ss text" lines; stops and resumes
  python -m autoclipper.stt STREAM.wav OUT.txt --from 4:40:00 # keep OUT.txt up to there, add only the rest
  python -m autoclipper.stt STREAM.wav --at 1:02:00-1:02:40  # every word with its time, to set clip edges

On ten hand-captioned clips it got 18% of words wrong, against 23% for Whisper base.en, and it
transcribes a stream about twice as fast. English only.
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

SR = 16000
NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{NAME}.tar.bz2"
PART = 600          # seconds per job: small enough to share the work evenly and to resume
LATE = 0.15         # the model's word starts run this much behind hand-timed captions
GAP = 2.0           # seconds without words, where a voice is heard, that are listened to again
_R = None


def model(log=print) -> Path:
    """The model folder, downloaded once (480 MB)."""
    root = Path.home() / ".autoclipper" / "models"
    d = root / NAME
    if not (d / "tokens.txt").exists():
        log("downloading the Parakeet speech model (480 MB, once)...")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as t:
            tar = Path(t) / "m.tar.bz2"
            with urllib.request.urlopen(URL, timeout=300) as r, open(tar, "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
            with tarfile.open(tar) as z:
                z.extractall(t, filter="data")
            (Path(t) / NAME).rename(d)
    return d


def recognizer(threads=1):
    import sherpa_onnx as so
    d = model()
    return so.OfflineRecognizer.from_transducer(
        *(str(d / f"{p}.int8.onnx") for p in ("encoder", "decoder", "joiner")), str(d / "tokens.txt"),
        num_threads=threads, model_type="nemo_transducer")


def split(x, lo=16, hi=24):
    """Cut points (samples) every 16-24 s, each at the quietest moment in that range."""
    n = len(x) // 1600
    r = np.sqrt((x[:n * 1600].reshape(n, 1600) ** 2).mean(1)) if n else np.zeros(0)
    cuts = [0]
    while n - cuts[-1] > hi * 10 + 40:
        i = cuts[-1] + lo * 10
        cuts.append(i + int(np.argmin(np.convolve(r[i:i + (hi - lo) * 10], np.ones(3) / 3, "same"))))
    return [c * 1600 for c in cuts] + [len(x)]


def _decode(x, a, b, rec):
    """Words in x[a:b] as [start, end, word], in seconds of x."""
    s = rec.create_stream()
    s.accept_waveform(SR, x[a:b])
    rec.decode_stream(s)
    out, t0 = [], a / SR - LATE
    for tok, t in zip(s.result.tokens, s.result.timestamps):
        if not out or tok[:1] in " ▁":
            out.append([max(a / SR, t0 + t), t0 + t + 0.23, tok.strip(" ▁")])
        else:
            out[-1][1], out[-1][2] = t0 + t + 0.23, out[-1][2] + tok
    return [w for w in out if w[2]]


def speech(x):
    """[(start, end)] seconds that sound at all like a voice (Silero, tuned to let too much through)."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError:
        return [(0.0, len(x) / SR)]
    o = VadOptions(threshold=0.25, min_speech_duration_ms=100, min_silence_duration_ms=300, speech_pad_ms=200)
    return [(t["start"] / SR, t["end"] / SR) for t in get_speech_timestamps(x, o)]


def words(x, rec, offset=0.0, stream=True):
    """[(start, end, word)] for float32 16 kHz sound. stream: skip parts without voices, and listen again
    where a voice gave no words (finds more of a stream; on short clips it adds more junk than words)."""
    out = []
    voices = speech(x) if stream else []
    cuts = split(x)
    for a, b in zip(cuts, cuts[1:]):
        if b - a < SR // 5:
            continue
        if stream:
            here = [(s, e) for s, e in voices if s * SR < b and e * SR > a]
            if not here:
                continue
            a, b = max(a, int((here[0][0] - 1) * SR)), min(b, int((here[-1][1] + 1) * SR))
        got = _decode(x, a, b, rec)
        if stream:
            # The model sometimes goes silent for the rest of a piece, usually after shouting.
            edges = [a / SR] + [t for w in got for t in w[:2]] + [b / SR]
            for s, e in list(zip(edges[::2], edges[1::2])):
                if e - s > GAP and sum(max(0, min(e, q) - max(s, p)) for p, q in here) > 0.8:
                    more = _decode(x, max(a, int((s - 0.5) * SR)), min(b, int((e + 0.5) * SR)), rec)
                    got += [w for w in more if s + 0.1 < w[0] < e - 0.1]
        out += sorted(got, key=lambda w: w[0])
    for w, nxt in zip(out, out[1:]):  # a word ends by the time the next one starts
        w[1] = max(w[0] + 0.05, min(w[1], nxt[0]))
    return [(offset + s, offset + e, w) for s, e, w in out]


def sentences(ws, longest=12, gap=1.2):
    """Words -> lists of words, split at sentence ends, pauses, and every ~12 s."""
    out = []
    for i, (s, e, w) in enumerate(ws):
        prev = ws[i - 1] if i else None
        if (not out or prev[2][-1] in ".?!" and not re.search(r"\d\.$", prev[2]) or s - prev[1] > gap
                or s - out[-1][0][0] > longest):
            out.append([])
        out[-1].append((s, e, w))
    return out


def lines(ws):
    return [(g[0][0], " ".join(w[2] for w in g)) for g in sentences(ws)]


def seconds(x) -> float:
    t = 0.0
    for v in str(x).split(":"):
        t = t * 60 + float(v)
    return t


def _wav(path, a, b):
    import wave
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            raise ValueError("needs a 16 kHz mono 16-bit wav")
        w.setpos(int(a * SR))
        return np.frombuffer(w.readframes(int((b - a) * SR)), np.int16).astype(np.float32) / 32768


def _job(q):
    global _R
    path, a, b, out = q
    if _R is None:
        _R = recognizer(1)
    tmp = Path(str(out) + ".tmp")
    tmp.write_text(json.dumps(words(_wav(path, a, b), _R, a)))
    tmp.replace(out)


def transcribe(wav, out, procs=None, log=print, start=0):
    """Transcribe a wav to `out`. Finished 10-minute parts are kept until all are done.
    start: seconds already in `out` (a stream that was still live); only the rest is transcribed."""
    import wave
    with wave.open(str(wav)) as w:
        dur = w.getnframes() / w.getframerate()
    out, parts = Path(out), Path(str(out) + ".stt")
    parts.mkdir(parents=True, exist_ok=True)
    model(log)
    # a part starts where the last one ended; a word on the seam may be cut (1 in ~1,500)
    jobs = [(str(wav), a, min(dur, a + PART), parts / f"{a:06d}.json") for a in range(int(start), int(dur) or 1, PART)]
    todo = [j for j in jobs if not j[3].exists()]
    if todo:
        with mp.get_context("spawn").Pool(min(procs or os.cpu_count() or 2, len(todo))) as pool:
            for i, _ in enumerate(pool.imap_unordered(_job, todo), 1):
                log(f"  {i}/{len(todo)} parts")
    ws = [tuple(w) for j in jobs for w in json.loads(j[3].read_text())]
    old = out.read_text(encoding="utf-8").splitlines(keepends=True) if start and out.exists() else []
    text = "".join(k for k in old if seconds(k.split(" ", 1)[0]) < int(start))
    text += "".join(f"{int(s) // 3600}:{int(s) % 3600 // 60:02d}:{int(s) % 60:02d} {t}\n" for s, t in lines(ws))
    tmp = Path(str(out) + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)
    for j in jobs:
        j[3].unlink()
    parts.rmdir()
    return len(ws)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--at", nargs="+", metavar="START-END")
    ap.add_argument("--procs", type=int)
    ap.add_argument("--from", dest="start", default="0", metavar="H:MM:SS")
    a = ap.parse_args()
    if a.at:
        rec = recognizer(os.cpu_count() or 2)
        for r in a.at:
            s, e = map(seconds, r.split("-"))
            print(f"[{r}]")
            for line in sentences(words(_wav(a.wav, s, e), rec, s)):
                print("  " + " ".join(f"{w}@{t:.1f}" for t, _, w in line))
        return
    if not a.out:
        ap.error("give an output file, or --at START-END")
    print(f"{a.out}: {transcribe(a.wav, a.out, a.procs, start=seconds(a.start)):,} words")


if __name__ == "__main__":
    main()
