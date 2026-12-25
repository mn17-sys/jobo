"""Cutting and formatting clips with ffmpeg (vertical 9:16 for TikTok/Shorts/Reels)."""
import re
from pathlib import Path

from .util import run


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


CAM_H = 640  # facecam layout: top third of 1920


# Swear words are censored in captions (TikTok/Shorts friendly).
_SWEARS = {
    "fuck": "f*ck", "shit": "sh*t", "bitch": "b*tch", "cunt": "c*nt", "dick": "d*ck",
    "cock": "c*ck", "pussy": "p*ssy", "bastard": "b*stard", "whore": "wh*re", "slut": "sl*t",
    "nigga": "n****", "nigger": "n*****", "fag": "f*g", "faggot": "f*ggot", "retard": "r*tard",
    "twat": "tw*t", "wank": "w*nk",
}
_INSIDE = ("fuck", "shit")  # censored anywhere in a word: motherf*cker, bullsh*t
_INSIDE_RE = re.compile("|".join(_INSIDE), re.I)
_WHOLE_RE = re.compile(r"^(" + "|".join(k for k in _SWEARS if k not in _INSIDE)
                       + r")(s|es|y|ed|ing|in|er|ers|ty|head|heads|face)?$", re.I)
_ASS_RE = re.compile(r"^(dumb|jack|bad|smart|lazy|kick)?(ass)(es|hole|holes)?$", re.I)


def censor(word: str) -> str:
    """'fucking' -> 'f*cking', 'shit!' -> 'sh*t!', 'dumbass' -> 'dumba**'.
    Only real swear words: 'class', 'Dickens', 'assassin' are left alone."""
    core = re.sub(r"[^\w']", "", word)
    if not core:
        return word
    fixed = _INSIDE_RE.sub(lambda m: _SWEARS[m.group(0).lower()], core)
    m = _WHOLE_RE.match(fixed)
    if m:
        fixed = _SWEARS[m.group(1).lower()] + fixed[m.end(1):]
    m = _ASS_RE.match(fixed)
    if m:
        fixed = (m.group(1) or "") + "a**" + (m.group(3) or "")
    return word.replace(core, fixed) if fixed != core else word


def ass_color(name_or_hex: str) -> str:
    """'white', 'lightblue' or '#RRGGBB' -> ASS &HBBGGRR& colour."""
    named = {"white": "#FFFFFF", "lightblue": "#ADD8E6", "softblue": "#8FC3E3",
             "yellow": "#FFFF00", "green": "#00FF00", "red": "#FF0000", "orange": "#FFA500",
             "pink": "#FFC0CB"}
    h = named.get(name_or_hex.lower().replace(" ", ""), name_or_hex).lstrip("#")
    if len(h) != 6:
        raise ValueError(f"unknown colour {name_or_hex!r}")
    return f"&H{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


def _style_color(name_or_hex: str) -> str:
    """Style-line form of ass_color: '&H00BBGGRR'."""
    return "&H00" + ass_color(name_or_hex)[2:-1]


HOLD = 0.35  # a caption stays up this long after its last word (unless the same speaker goes on)


def _speaker(wd) -> str:
    """"W" = the streamer on facecam, "B" = another voice. Words are (start, end, text) or
    (start, end, text, is_primary, ...)."""
    return "W" if len(wd) <= 3 or wd[3] else "B"


def caption_lines(words, clip_start, clip_end):
    """Group words into 1-3 word captions, one speaker each. Returns
    [(start, end, speaker, text)] in clip time, the rows of a .subs.txt file (see subs.py)."""
    words = [x for x in words if x[1] > clip_start and x[0] < clip_end and x[2]]
    chunks, cur = [], []
    for wd in words:
        if cur and (_speaker(wd) != _speaker(cur[-1]) or wd[0] - cur[-1][1] > 0.6):
            chunks.append(cur)
            cur = []
        cur.append(wd)
        if len(cur) >= 3 or wd[2].endswith((".", "!", "?", ",")):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    lines = []
    for ch in chunks:
        s = max(0.0, ch[0][0] - clip_start)
        e = min(clip_end - clip_start, ch[-1][1] - clip_start + HOLD)
        lines.append([s, e, _speaker(ch[0]), " ".join(x[2] for x in ch)])
    last = {}  # the same speaker's next caption replaces their previous one
    for ln in lines:
        prev = last.get(ln[2])
        if prev is not None and prev[1] > ln[0]:
            prev[1] = ln[0]
        last[ln[2]] = ln
    return [tuple(ln) for ln in lines if ln[1] > ln[0]]


def write_captions(lines, path: Path, vertical: bool, seam: bool = False,
                   primary_color="white", secondary_color="softblue", do_censor: bool = True):
    """Short-form style captions: 1-3 words at a time, big. seam=True puts them directly under
    the facecam (the usual spot for facecam-on-top shorts); else centered-low.
    lines: [(start, end, speaker, text)] from caption_lines or a .subs.txt file. Speaker W (the
    facecam streamer) is primary_color, B secondary_color, Y yellow. When both talk at once,
    whoever spoke second is stacked directly below the first caption. Swear words are censored
    unless do_censor=False."""
    w, h = (1080, 1920) if vertical else (1920, 1080)
    size = 78 if vertical else 64
    row_h = int(size * 1.2)
    if vertical and seam:
        align, margin, step = 8, CAM_H + 28, row_h      # top-aligned: row 1 sits lower
    else:
        align, margin, step = 2, int(h * 0.22), -row_h  # bottom-aligned: row 1 sits lower
    style = ("Arial Black,{size},{col},&H000000FF,&H00000000,&H64000000,1,0,0,0,100,100,0,0,"
             "1,6,2,{align},40,40,{margin},1")
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{style.format(size=size, col=_style_color(primary_color), align=align, margin=margin)}
Style: Cap2,{style.format(size=size, col=_style_color(secondary_color), align=align, margin=margin)}
Style: Cap3,{style.format(size=size, col=_style_color("#FFD400"), align=align, margin=margin)}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events, rows = [], []
    for k, (s, e, sp, text) in enumerate(lines):
        # other speaker still up -> whoever started second goes below
        up = [j for j in range(k) if lines[j][2] != sp and lines[j][1] > s]
        row = 1 - rows[up[-1]] if up else 0
        rows.append(row)
        text = " ".join(censor(x) if do_censor else x for x in text.split())
        text = text.upper().replace("{", "").replace("}", "")
        events.append(f"Dialogue: 0,{_ass_time(s)},{_ass_time(e)},{dict(W='Cap', B='Cap2', Y='Cap3')[sp]},,"
                      f"0,0,{margin + row * step},,{text}")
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
           layout="facecam", cam=None, captions: Path | None = None, src_offset: float = 0.0,
           clean: Path | None = None):
    """
    src_offset: VOD time at which `src` begins (non-zero when src is a downloaded section).
    layout: "facecam" -> streamer cam in the top third, gameplay below (needs cam box)
            "blur"    -> full gameplay centered over a blurred, zoomed copy
            "crop"    -> center-crop to 9:16 (good for just-chatting)
    cam: facecam box as fractions of the frame (x, y, w, h)
    clean: with captions, also write the same clip without them here (to burn a fixed text on)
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
        fc = fc[:-3] + (",split[clean]" if clean else "") + f"[pre];[pre]subtitles='{esc}'[v]"
    maps = ["-map", "[v]"]
    second = ["-map", "[clean]"] if clean else []
    if has_audio:
        fc += (f";[0:a]atrim=start={cut:.3f}:duration={dur:.3f},asetpts=PTS-STARTPTS"
               + (",asplit[aclean]" if clean else "") + "[aout]")
        maps += ["-map", "[aout]"]
        second += ["-map", "[aclean]"] if clean else []
    sound = ["-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart"]
    if clean:
        second += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", *sound, str(clean)]
    run(["ffmpeg", "-y", "-loglevel", "error",
         "-ss", f"{coarse:.3f}", "-i", str(src),
         "-filter_complex", fc, *maps,
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         *sound, str(out), *second])
    return out
