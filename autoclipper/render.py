"""Cutting and formatting clips with ffmpeg (vertical 9:16 for TikTok/Shorts/Reels)."""
from pathlib import Path

from .util import run


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


CAM_H = 640  # facecam layout: top third of 1920


def ass_color(name_or_hex: str) -> str:
    """'white', 'lightblue' or '#RRGGBB' -> ASS &HBBGGRR& colour."""
    named = {"white": "#FFFFFF", "lightblue": "#ADD8E6", "yellow": "#FFFF00",
             "green": "#00FF00", "red": "#FF0000", "orange": "#FFA500", "pink": "#FFC0CB"}
    h = named.get(name_or_hex.lower().replace(" ", ""), name_or_hex).lstrip("#")
    if len(h) != 6:
        raise ValueError(f"unknown colour {name_or_hex!r}")
    return f"&H{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


def write_captions(words, clip_start, clip_end, path: Path, vertical: bool, seam: bool = False,
                   primary_color="white", secondary_color="lightblue"):
    """Short-form style captions: 2-3 words at a time, big. seam=True puts them right
    under the facecam (the usual spot for facecam-on-top shorts); else centered-low.
    words: (start, end, text) or (start, end, text, is_primary, ...): when speakers are known,
    a caption never mixes speakers and the facecam streamer is primary_color, others
    secondary_color."""
    w, h = (1080, 1920) if vertical else (1920, 1080)
    size = 78 if vertical else 64
    align, margin = (8, CAM_H + 60) if (vertical and seam) else (2, int(h * 0.22))
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginV
Style: Cap,Arial Black,{size},&H00FFFFFF,&H00000000,&H64000000,1,1,6,2,{align},{margin}

[Events]
Format: Layer, Start, End, Style, Text
"""
    words = [x for x in words if x[1] > clip_start and x[0] < clip_end and x[2]]
    lines, chunk = [], []
    spk = lambda wd: wd[3] if len(wd) > 3 else True
    for wd in words:
        if chunk and spk(chunk[-1]) != spk(wd):  # speaker change: new caption
            lines.append(chunk)
            chunk = []
        chunk.append(wd)
        if len(chunk) >= 3 or wd[2].endswith((".", "!", "?", ",")):
            lines.append(chunk)
            chunk = []
    if chunk:
        lines.append(chunk)
    events = []
    cols = {True: ass_color(primary_color), False: ass_color(secondary_color)}
    for k, ch in enumerate(lines):
        s, e = ch[0][0] - clip_start, ch[-1][1] - clip_start
        if k + 1 < len(lines):  # never overlap the next caption
            e = min(e + 0.05, lines[k + 1][0][0] - clip_start)
        else:
            e += 0.05
        text = " ".join(x[2] for x in ch).upper().replace("{", "").replace("}", "")
        events.append(f"Dialogue: 0,{_ass_time(s)},{_ass_time(e)},Cap,"
                      f"{{\\c{cols[spk(ch[0])]}}}{text}")
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return path


def layout_filter(layout: str, vertical: bool, cam=None) -> str:
    """ffmpeg filter_complex producing [v]."""
    if vertical and layout == "facecam" and cam:
        x, y, w, h = cam
        game_h = 1920 - CAM_H
        return (f"[0:v]split=2[a][b];"
                # top third: the facecam box, filled edge to edge
                f"[a]crop=iw*{w}:ih*{h}:iw*{x}:ih*{y},"
                f"scale=1080:{CAM_H}:force_original_aspect_ratio=increase,crop=1080:{CAM_H}[cam];"
                # bottom two thirds: center of the gameplay
                f"[b]crop=ih*1080/{game_h}:ih:(iw-ih*1080/{game_h})/2:0,scale=1080:{game_h}[game];"
                f"[cam][game]vstack=inputs=2[v]")
    if vertical and layout == "crop":
        return "[0:v]crop=ih*9/16:ih,scale=1080:1920[v]"
    if vertical:  # "blur", or facecam with no cam found
        return ("[0:v]split=2[a][b];"
                "[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:2[bg];"
                "[b]scale=1080:-2[fg];"
                "[bg][fg]overlay=(W-w)/2:(H-h)/2[v]")
    return "[0:v]scale=-2:1080[v]"


def render(src: Path, out: Path, start: float, end: float, *, vertical=True,
           layout="facecam", cam=None, captions: Path | None = None, src_offset: float = 0.0):
    """
    src_offset: VOD time at which `src` begins (non-zero when src is a downloaded section).
    layout: "facecam" -> streamer cam in the top third, gameplay below (needs cam box)
            "blur"    -> full gameplay centered over a blurred, zoomed copy
            "crop"    -> center-crop to 9:16 (good for just-chatting)
    cam: facecam box as fractions of the frame (x, y, w, h)
    """
    ss = max(0.0, start - src_offset)
    dur = end - start
    # Seeking straight to `ss` lands mid-GOP: the decoder can't rebuild the first frames, so
    # the clip opened frozen for up to ~1 s and a caption timed in that stretch never showed.
    # Seek a few seconds early instead and cut the exact range inside the filter graph.
    coarse = max(0.0, ss - 6.0)
    cut = ss - coarse
    has_audio = bool(run(["ffprobe", "-v", "error", "-select_streams", "a",
                          "-show_entries", "stream=index", "-of", "csv=p=0", str(src)]).strip())
    fc = layout_filter(layout, vertical, cam).replace(
        "[0:v]", f"[0:v]trim=start={cut:.3f}:duration={dur:.3f},setpts=PTS-STARTPTS[src];[src]", 1)
    if captions:
        esc = str(captions).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
        fc = fc[:-3] + f"[pre];[pre]subtitles='{esc}'[v]"
    maps = ["-map", "[v]"]
    if has_audio:
        fc += f";[0:a]atrim=start={cut:.3f}:duration={dur:.3f},asetpts=PTS-STARTPTS[aout]"
        maps += ["-map", "[aout]"]
    run(["ffmpeg", "-y", "-loglevel", "error",
         "-ss", f"{coarse:.3f}", "-i", str(src),
         "-filter_complex", fc, *maps,
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)])
    return out
