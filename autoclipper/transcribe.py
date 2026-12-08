"""Local speech-to-text with faster-whisper; only the candidate windows get transcribed."""
from functools import lru_cache
from pathlib import Path

from .util import run


@lru_cache(maxsize=1)
def _model(size: str):
    from faster_whisper import WhisperModel
    return WhisperModel(size, device="auto", compute_type="int8")


def transcribe_window(wav: Path, start: float, end: float, workdir: Path, size="small"):
    """Return list of (start, end, text) in VOD time, plus word timings for captions."""
    piece = workdir / f"tx_{int(start)}_{int(end)}.wav"
    run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start}", "-to", f"{end}",
         "-i", str(wav), "-ac", "1", "-ar", "16000", str(piece)])
    segments, _ = _model(size).transcribe(str(piece), word_timestamps=True, vad_filter=True)
    segs, words = [], []
    for s in segments:
        segs.append((start + s.start, start + s.end, s.text.strip()))
        for w in s.words or []:
            words.append((start + w.start, start + w.end, w.word.strip()))
    piece.unlink(missing_ok=True)
    return segs, words
