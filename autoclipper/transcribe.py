"""Local speech-to-text with faster-whisper; only the candidate windows get transcribed."""
import os
from functools import lru_cache
from pathlib import Path

from .util import run


@lru_cache(maxsize=1)
def _model(size: str):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain CDN download, no xet servers
    from faster_whisper import WhisperModel
    return WhisperModel(size, device="cpu", compute_type="int8")


def transcribe_window(wav: Path, start: float, end: float, workdir: Path, size="small",
                      voices: bool = False):
    """Return (segments, words, fingerprints): segments and words are (start, end, text) in
    `wav` time; fingerprints is one voice embedding per word if voices=True, else None."""
    piece = workdir / f"tx_{int(start)}_{int(end)}.wav"
    run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start}", "-to", f"{end}",
         "-i", str(wav), "-ac", "1", "-ar", "16000", str(piece)])
    import wave
    import numpy as np
    with wave.open(str(piece), "rb") as w:  # pass samples directly: avoids PyAV version issues
        samples = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    segments, _ = _model(size).transcribe(samples, word_timestamps=True, vad_filter=True)
    segs, words = [], []
    for s in segments:
        segs.append((start + s.start, start + s.end, s.text.strip()))
        for w in s.words or []:
            words.append((start + w.start, start + w.end, w.word.strip()))
    piece.unlink(missing_ok=True)
    embs = None
    if voices:
        from . import speakers
        embs = speakers.word_embeddings(samples, words, start)
    return segs, words, embs
