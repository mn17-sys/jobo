"""Hand-picked cuts from a VOD: one tool for Twitch (both of its video formats) and Kick.

  python -m autoclipper.cut clip   VOD OUT.mp4 LAYOUT 1:02:03.5-1:02:20 [more ranges...]
  python -m autoclipper.cut frames VOD OUT.jpg 1:02:03 1:02:10 ...     # contact sheet, to pick a layout
  python -m autoclipper.cut audio  VOD OUT.wav                         # whole stream, 16 kHz mono

VOD: a Twitch id, a twitch.tv or kick.com VOD link, a .m3u8 link, a Twitch clip link, or a video file.
A range can be "all" for a clip link or file.
LAYOUT (numbers are fractions of the picture):
  crop[:cx]               9:16 window centred at cx (default .5)
  zoom:cx:cy:scale        a smaller 9:16 window, `scale` of the picture's height
  cam:x,y,w,h[:gx]        facecam box on the top third, game centred at gx below ("camg" also works)
  blur                    whole picture over a blurred copy of itself
  raw                     no layout: the stream's own picture
Only the few segments that hold each range are downloaded, and several ranges are joined in one render.
"""
import argparse
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import hls
from .render import CAM_H

VIDEO = "1080p60/1080p/best[height<=1080]/best"
SMALL = "360p/360p30/480p/480p30/worst[height>=360]/worst"
AUDIO = "audio_only/Audio_Only/worst"


def seconds(x: str) -> float:
    t = 0.0
    for v in str(x).split(":"):
        t = t * 60 + float(v)
    return t


def playlist(vod: str, fmt: str = VIDEO) -> str:
    """The .m3u8 link for a VOD."""
    if ".m3u8" in vod:
        return vod
    url = f"https://www.twitch.tv/videos/{vod.lstrip('v')}" if vod.lstrip("v").isdigit() else vod
    r = subprocess.run([sys.executable, "-m", "yt_dlp", "--no-warnings", "-g", "-f", fmt, url],
                       capture_output=True, text=True, timeout=180)
    out = r.stdout.split()
    if not out:
        raise SystemExit(f"can't open {url}: {r.stderr.strip()[-300:] or 'no video found'}")
    return out[0]


def layout_filter(layout: str) -> str:
    """ffmpeg filter from [in] to [v] for a layout string."""
    name, *rest = layout.split(":")
    if name == "raw":
        return "[in]null[v]"
    if name == "crop":
        cx = float(rest[0]) if rest else 0.5
        return f"[in]crop=ih*9/16:ih:max(0\\,min(iw-ih*9/16\\,iw*{cx}-ih*9/32)):0,scale=1080:1920[v]"
    if name == "zoom":
        cx, cy, sc = map(float, rest)
        return (f"[in]crop=ih*{sc}*9/16:ih*{sc}:max(0\\,min(iw-ih*{sc}*9/16\\,iw*{cx}-ih*{sc}*9/32)):"
                f"max(0\\,min(ih-ih*{sc}\\,ih*{cy}-ih*{sc}/2)),scale=1080:1920[v]")
    if name in ("cam", "camg"):
        x, y, w, h = map(float, rest[0].split(","))
        gx = float(rest[1]) if len(rest) > 1 else 0.5
        gh = 1920 - CAM_H
        return (f"[in]split=2[a][b];[a]crop=iw*{w}:ih*{h}:iw*{x}:ih*{y},"
                f"scale=1080:{CAM_H}:force_original_aspect_ratio=increase,crop=1080:{CAM_H}[c];"
                f"[b]crop=ih*1080/{gh}:ih:max(0\\,min(iw-ih*1080/{gh}\\,iw*{gx}-ih*540/{gh})):0,"
                f"scale=1080:{gh}[g];[c][g]vstack=inputs=2[v]")
    if name == "blur":
        # blurred at quarter size: looks the same, much cheaper
        return ("[in]split=2[a][b];[a]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
                "boxblur=5:2,scale=1080:1920:flags=bicubic[bg];[b]scale=1080:-2[fg];"
                "[bg][fg]overlay=(W-w)/2:(H-h)/2[v]")
    raise SystemExit(f"unknown layout {layout!r}\n{__doc__}")


def _ffmpeg(*args):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("ffmpeg failed: " + r.stderr.strip()[-600:])


def _length(src):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
                       capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def _check(vod, end, ranges):
    for a, b in ranges:
        if not 0 <= a < b:
            raise SystemExit(f"bad range {a}-{b}: the end must come after the start")
        if b > end + 1:
            raise SystemExit(f"{b:.0f}s is past the end of {vod} ({end:.0f}s)")


def clip(vod, out, layout, ranges, fps=None, crf=19):
    vf = layout_filter(layout)
    rate = f",fps={fps or 30}" if fps or layout != "raw" else ""
    link = vod if Path(vod).is_file() else playlist(vod)
    out = Path(out)
    with tempfile.TemporaryDirectory(prefix="cut") as tmp:
        whole = None
        if ".m3u8" not in link:  # a clip or a file: one piece, no segments
            whole = Path(link)
            if not whole.is_file():
                whole = Path(tmp) / "clip.mp4"
                whole.write_bytes(hls._get(link))
            end = _length(whole)
            ranges = [(0, end) if r == "all" else r for r in ranges]
        else:
            if "all" in ranges:
                raise SystemExit('"all" only works for a clip link or a video file')
            segs, _ = hls._playlist(link)
            end = segs[-1][0] + segs[-1][1] if segs else 0
        _check(vod, end, ranges)
        inputs, graph, pads = [], "", ""
        for i, (a, b) in enumerate(ranges):
            src, off = whole, a
            if not whole:
                src = Path(tmp) / f"{i}.media"
                off = a - hls.download_range(link, src, a, b + 0.5)
            inputs += ["-i", src]
            graph += (f"[{i}:v]trim=start={off:.3f}:duration={b - a:.3f},setpts=PTS-STARTPTS{rate}[v{i}];"
                      f"[{i}:a]atrim=start={off:.3f}:duration={b - a:.3f},asetpts=PTS-STARTPTS[a{i}];")
            pads += f"[v{i}][a{i}]"
        graph += f"{pads}concat=n={len(ranges)}:v=1:a=1[in][aout];" + vf
        part = out.with_name(out.stem + ".part.mp4")
        _ffmpeg(*inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[aout]", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", crf, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                "-ar", "48000", "-movflags", "+faststart", part)
        part.replace(out)
    return out


def audio(vod, out):
    out = Path(out)
    with tempfile.TemporaryDirectory(prefix="aud", dir=out.resolve().parent) as tmp:
        src = Path(tmp) / "a.media"
        hls.download_range(playlist(vod, AUDIO), src)
        part = Path(tmp) / "a.wav"
        _ffmpeg("-i", src, "-vn", "-ac", 1, "-ar", 16000, part)
        part.replace(out)
    return out


def frames(vod, out, times, cols=4):
    """One picture with the frame at each time, labelled."""
    m3u8 = playlist(vod, SMALL)
    segs, init = hls._playlist(m3u8)
    head = hls._get(init) if init else b""
    with tempfile.TemporaryDirectory(prefix="fr") as tmp:
        def one(q):
            i, t = q
            s = next((s for s in segs if s[0] <= t < s[0] + s[1]), segs[-1])
            f, j = Path(tmp) / f"{i}.media", Path(tmp) / f"{i}.jpg"
            f.write_bytes(head + hls._segment(s[2]))
            label = f"{int(t) // 3600}\\:{int(t) % 3600 // 60:02d}\\:{int(t) % 60:02d}"
            _ffmpeg("-i", f, "-vf", f"select=gte(t\\,{max(0, min(t - s[0], s[1] - 0.2)):.2f}),scale=480:270,"
                    f"drawtext=text='{label}':x=5:y=5:fontsize=24:fontcolor=yellow:box=1:boxcolor=black@0.5",
                    "-frames:v", 1, j)
            return j
        with ThreadPoolExecutor(4) as ex:
            pics = list(ex.map(one, enumerate(times)))
        lst = Path(tmp) / "l.txt"
        lst.write_text("".join(f"file '{p}'\nduration 1\n" for p in pics))
        rows = -(-len(pics) // cols)
        _ffmpeg("-f", "concat", "-safe", 0, "-i", lst, "-vf", f"tile={min(cols, len(pics))}x{rows}",
                "-frames:v", 1, "-q:v", 3, out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    for name in ("clip", "frames", "audio"):
        p = sub.add_parser(name)
        p.add_argument("vod")
        p.add_argument("out")
        if name == "clip":
            p.add_argument("layout")
            p.add_argument("ranges", nargs="+", metavar="START-END")
            p.add_argument("--fps", type=int, help="default 30 (raw: the stream's own)")
        if name == "frames":
            p.add_argument("times", nargs="+")
    a = ap.parse_args(argv)
    if a.do == "clip":
        print(clip(a.vod, a.out, a.layout, [r if r == "all" else tuple(seconds(v) for v in r.split("-"))
                                              for r in a.ranges], a.fps))
    elif a.do == "frames":
        print(frames(a.vod, a.out, [seconds(t) for t in a.times]))
    else:
        print(audio(a.vod, a.out))


if __name__ == "__main__":
    main()
