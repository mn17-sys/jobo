"""Cutting and formatting clips with ffmpeg (vertical 9:16 for TikTok/Shorts/Reels)."""
from pathlib import Path

from .util import run


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def write_captions(words, clip_start, clip_end, path: Path, vertical: bool):
    """Short-form style captions: 2-4 words at a time, big and centered-low."""
    w, h = (1080, 1920) if vertical else (1920, 1080)
    size = 78 if vertical else 64
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginV
Style: Cap,Arial Black,{size},&H00FFFFFF,&H00000000,&H64000000,1,1,6,2,2,{int(h * 0.22)}

[Events]
Format: Layer, Start, End, Style, Text
"""
    words = [x for x in words if x[1] > clip_start and x[0] < clip_end and x[2]]
    lines, chunk = [], []
    for wd in words:
        chunk.append(wd)
        if len(chunk) >= 3 or wd[2].endswith((".", "!", "?", ",")):
            lines.append(chunk)
            chunk = []
    if chunk:
        lines.append(chunk)
    events = []
    for ch in lines:
        s, e = ch[0][0] - clip_start, ch[-1][1] - clip_start
        text = " ".join(x[2] for x in ch).upper().replace("{", "").replace("}", "")
        events.append(f"Dialogue: 0,{_ass_time(s)},{_ass_time(e + 0.05)},Cap,{text}")
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return path


def render(src: Path, out: Path, start: float, end: float, *, vertical=True,
           layout="blur", captions: Path | None = None, src_offset: float = 0.0):
    """
    src_offset: VOD time at which `src` begins (non-zero when src is a downloaded section).
    layout: "blur"  -> full gameplay centered over a blurred, zoomed copy (safe default)
            "crop"  -> center-crop to 9:16 (good for just-chatting / facecam-centered streams)
    """
    ss = max(0.0, start - src_offset)
    dur = end - start
    if vertical and layout == "crop":
        vf = "crop=ih*9/16:ih,scale=1080:1920"
        fc = f"[0:v]{vf}[v]"
    elif vertical:
        fc = ("[0:v]split=2[a][b];"
              "[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:2[bg];"
              "[b]scale=1080:-2[fg];"
              "[bg][fg]overlay=(W-w)/2:(H-h)/2[v]")
    else:
        fc = "[0:v]scale=-2:1080[v]"
    if captions:
        esc = str(captions).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
        fc = fc[:-3] + f"[pre];[pre]subtitles='{esc}'[v]"
    run(["ffmpeg", "-y", "-loglevel", "error",
         "-ss", f"{ss:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
         "-filter_complex", fc, "-map", "[v]", "-map", "0:a?",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)])
    return out
