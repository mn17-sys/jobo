"""Automatic check of finished clips. Nothing is changed; quiet clips can get a louder copy.

  python -m autoclipper.qc CLIP.mp4|FOLDER... [--fix-loudness] [--words]

FAIL = don't post (broken file, wrong shape, no sound, black or silent opening).
WARN = look at it (length, quiet, frozen or black stretch, long silence, sound and picture end apart).
--words listens to each finished clip and FAILs it when a slur is heard, with the second it is at.
"""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SHORT, LONG = 11, 45  # 4 of our 8 posts of 34-50 s passed 10K views (12/24), so only longer ones are flagged
QUIET = -22  # LUFS; TikTok flags clips quieter than about this
SLUR = re.compile(r"n[i1]gg|f[a4]gg|^fags?$|retard|trann(y|ies)|^chinks?$|^kikes?$|^spics?$")


def slurs(words):
    """["word at 3.2s"] in [(start, end, word)]."""
    return [f"slur heard at {s:.1f}s ({w[:2]}...)" for s, _, w in words
            if SLUR.search(re.sub(r"[^a-z0-9]", "", w.lower()))]


def listen(p: Path, rec):
    from . import stt, subs
    return slurs(stt.words(subs.audio(p), rec, stream=False))


def check(p: Path, fix=False):
    """(status, seconds, LUFS, [notes])"""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,duration:format=duration",
                        "-of", "json", str(p)], capture_output=True, text=True)
    info = json.loads(r.stdout or "{}")
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    dur = float(info.get("format", {}).get("duration") or 0)
    if not v or not dur:
        return "FAIL", dur, None, ["not a playable video"]
    bad, warn = [], []
    if (v["width"], v["height"]) != (1080, 1920):
        bad.append(f"{v['width']}x{v['height']}, not 1080x1920")
    if not SHORT <= dur <= LONG:
        warn.append(f"{dur:.0f}s long")
    cmd = ["ffmpeg", "-nostats", "-i", str(p), "-vf", "fps=10,scale=270:-2,blackdetect=d=0.3:pix_th=0.06,freezedetect=n=0.001:d=2"]
    if a:
        cmd += ["-af", "ebur128,silencedetect=n=-45dB:d=1.5"]
    r = subprocess.run([*cmd, "-f", "null", "-"], capture_output=True, text=True)
    log = r.stderr
    if r.returncode or re.search(r"Invalid data|Error while decoding|corrupt", log):
        bad.append("damaged: ffmpeg can't read all of it")
    for s, e in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", log):
        (bad if float(s) < 0.2 else warn).append(f"black {float(s):.1f}-{float(e):.1f}s")
    ends = re.findall(r"freeze_end: ([\d.]+)", log) + [str(dur)]
    for s, e in zip(re.findall(r"freeze_start: ([\d.]+)", log), ends):
        warn.append(f"picture frozen {float(s):.1f}-{float(e):.1f}s")
    lufs = None
    if not a:
        bad.append("no sound")
    else:
        m = re.findall(r"I:\s+(-?[\d.]+) LUFS", log)
        lufs = float(m[-1]) if m else -70.0
        ends = re.findall(r"silence_end: ([\d.]+)", log) + [str(dur)]
        for s, e in zip(re.findall(r"silence_start: (-?[\d.]+)", log), ends):
            (bad if float(s) < 0.2 else warn).append(f"silent {max(0, float(s)):.1f}-{float(e):.1f}s")
        if v.get("duration") and a.get("duration") and abs(float(v["duration"]) - float(a["duration"])) > 0.3:
            warn.append(f"sound ends {float(a['duration']) - float(v['duration']):+.1f}s from the picture")
        if lufs < QUIET:
            warn.append("quiet")
            if fix:
                o = p.parent / "normalized" / f"{p.stem}_loud.mp4"
                o.parent.mkdir(exist_ok=True)
                if not o.exists():
                    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(p), "-c:v", "copy", "-af",
                                    "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
                                    str(o)], check=True)
                warn[-1] += f" (louder copy: {o.parent.name}/{o.name})"
    return "FAIL" if bad else "WARN" if warn else "PASS", dur, lufs, bad + warn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--fix-loudness", action="store_true")
    ap.add_argument("--words", action="store_true")
    a = ap.parse_args(argv)
    clips = [f for p in a.paths for f in (sorted(p.glob("*.mp4")) if p.is_dir() else [p])]
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda p: check(p, a.fix_loudness), clips))
    if a.words:
        from . import stt
        rec = stt.recognizer(4)
        for i, p in enumerate(clips):
            st, dur, lufs, notes = got[i]
            if lufs is not None and (bad := listen(p, rec)):
                got[i] = "FAIL", dur, lufs, bad + notes
    for p, (st, dur, lufs, notes) in zip(clips, got):
        print(f"{st} {p.name}: {dur:.1f}s {'' if lufs is None else f'{lufs:.1f} LUFS '}{'; '.join(notes)}".rstrip())
    return int(any(g[0] == "FAIL" for g in got))


if __name__ == "__main__":
    raise SystemExit(main())
