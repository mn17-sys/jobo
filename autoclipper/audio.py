"""Audio signal: loudness spikes (yelling, screaming, big laughs, sound alerts)."""
from pathlib import Path

import numpy as np

from .util import run

SR = 16000


def to_wav(src: Path, dst: Path) -> Path:
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-vn", "-ac", "1", "-ar", str(SR), "-f", "wav", str(dst)])
    return dst


def duration(src: Path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", str(src)])
    return float(out.strip())


def loudness_per_second(wav: Path) -> np.ndarray:
    """RMS loudness in dB for every second of audio, streamed so long VODs fit in memory."""
    import wave

    out = []
    with wave.open(str(wav), "rb") as w:
        assert w.getsampwidth() == 2, "expected 16-bit PCM"
        while True:
            frames = w.readframes(SR * 60)  # one minute at a time
            if not frames:
                break
            a = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            n = len(a) // SR
            if n == 0:
                break
            a = a[: n * SR].reshape(n, SR)
            # 0.25s sub-windows: take the loudest one so short screams aren't averaged away
            sub = a.reshape(n, 4, SR // 4)
            rms = np.sqrt(np.mean(sub ** 2, axis=2)).max(axis=1)
            out.append(20 * np.log10(rms + 1e-6))
    return np.concatenate(out) if out else np.zeros(0)


def envelope(wav: Path, t0: float, t1: float, step: float = 0.05) -> np.ndarray:
    """RMS loudness in dB every `step` s from t0 to t1 (seconds into the wav). Fine enough
    to find the gaps between lines, which the per-second loudness smears over."""
    import wave

    with wave.open(str(wav), "rb") as w:
        sr = w.getframerate()
        t0 = max(0.0, t0)
        w.setpos(min(int(t0 * sr), w.getnframes()))
        a = np.frombuffer(w.readframes(max(0, int((t1 - t0) * sr))), dtype=np.int16)
    a = a.astype(np.float32) / 32768.0
    s = max(1, int(sr * step))
    n = len(a) // s
    if n == 0:
        return np.zeros(0)
    return 20 * np.log10(np.sqrt(np.mean(a[: n * s].reshape(n, s) ** 2, axis=1)) + 1e-6)
