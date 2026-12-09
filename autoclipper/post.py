"""Getting clips ready to post on TikTok: title options, hashtags, and the hook text
overlay (big text in the middle of the screen for the first ~2 seconds).

Background music is left to you on purpose."""
import json
import re
from pathlib import Path

from .util import run

# Campaign hashtags that go with a streamer (Content Rewards campaigns ask for these).
# Add a streamer here once and every clip of theirs gets the tags.
CAMPAIGN_TAGS = {
    "ohnepixel": ["ohnepixel", "caedrel"],
    "caedrel": ["caedrel", "ohnepixel"],
    "lacy": ["lacy", "stableronaldo"],
    "stableronaldo": ["stableronaldo", "lacy"],
}
DISPLAY = {"jasontheween": "Jason", "stableronaldo": "Ron", "ohnepixel": "ohnePixel",
           "adapt": "Adapt", "lacy": "Lacy", "caedrel": "Caedrel", "clix": "Clix"}


def display_name(streamer: str) -> str:
    s = (streamer or "").strip()
    return DISPLAY.get(s.lower(), s[:1].upper() + s[1:] if s else "Streamer")


def hashtags(streamer: str, game: str | None = None, extra=()):
    tags = []
    if game:
        tags.append(re.sub(r"[^a-z0-9]", "", game.lower()))
    s = (streamer or "").lower()
    tags += CAMPAIGN_TAGS.get(s, [s] if s else [])
    tags += [re.sub(r"[^a-z0-9]", "", t.lower()) for t in extra]
    return " ".join(f"#{t}" for t in dict.fromkeys(t for t in tags if t))


def _best_line(transcript: str):
    """The punchiest short sentence in a transcript (prefers ! and ?, 3-9 words)."""
    sents = [x.strip(" .,") for x in re.split(r"(?<=[.!?])\s+", transcript or "") if x.strip()]
    sents = [x for x in sents if 2 <= len(x.split()) <= 9]
    if not sents:
        return None
    return max(sents, key=lambda x: (x.endswith(("!", "?")), -abs(len(x.split()) - 5)))


def titles(m, streamer, game=None, n=3):
    """A few title options for a clip. Template-based (free, no AI): they say what kind of
    moment it is; quote-based ones are added when there's a transcript (--captions)."""
    name = display_name(streamer)
    g = (game or "").strip().title() or "this game"
    group = _group(m)
    opts = []
    quote = _best_line(getattr(m, "transcript", "") or "")
    if quote:
        opts += [f'"{quote}" 😭', f'{name}: "{quote}"']
    opts += {
        "W": [f"{name} and the squad really pulled this off", f"Chat spammed W for this {name} moment",
              f"{name} wasn't losing this one"],
        "funny": [f"{name} had chat crying 😭", f"{name} wasn't ready for this 💀",
                  f"Nobody expected this from {name}"],
        "hype": [f"Chat went crazy when {name} did this", f"{name}'s {g} moment had chat going nuts",
                 f"The moment {name}'s chat exploded"],
    }.get(group, [f"{name} in {g} is something else", f"This {name} moment 😭",
                  f"{name} had everyone watching"])
    return opts[:n] if not quote else opts[:n + 1]


def _group(m):
    from .ratings import group
    return group(m.kind, m.source)


def hook_ideas(m):
    """Short hook-text ideas that tease the payoff without giving it away."""
    quote = _best_line(getattr(m, "transcript", "") or "")
    ideas = {"W": ["Wait for the ending…", "They actually did it 😳"],
             "funny": ["He did NOT just say that 💀", "Watch his reaction 😭"],
             "hype": ["Chat lost it at this 😳", "Watch till the end…"]}.get(
        _group(m), ["Wait for it…", "Watch till the end…"])
    if quote:
        ideas.insert(0, f'When he said "{quote}"')
    return ideas


def write_post(out_dir, moments, streamer, game=None):
    """post.txt: for each clip, title options, hashtags and hook-text ideas."""
    tags = hashtags(streamer, game)
    lines = [f"Post kit for {display_name(streamer)}" + (f" ({game})" if game else ""),
             f"Hashtags: {tags}", "",
             "Add hook text (on screen for the first 2 s):",
             '  python -m autoclipper hook "<clip.mp4>" "your hook text"', ""]
    for i, m in enumerate(moments, 1):
        lines.append(f"Clip {i}: {getattr(m, 'file', '') or ''}  [{m.kind}]")
        lines.append("  Titles:")
        lines += [f"    - {t}" for t in titles(m, streamer, game)]
        lines.append("  Hook text ideas:")
        lines += [f"    - {h}" for h in hook_ideas(m)]
        lines.append(f"  Hashtags: {tags}")
        lines.append("")
    path = Path(out_dir) / "post.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --- hook text overlay ------------------------------------------------------------------

def _wrap(text, width=16):
    words, rows, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            rows.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        rows.append(cur)
    return rows


def hook_ass(text, path: Path, secs=2.0, w=1080, h=1920):
    rows = _wrap(text.replace("{", "").replace("}", ""))
    size = 92 if len(rows) <= 2 else 78
    style = (f"Style: Hook,Arial Black,{size},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,"
             f"1,0,0,0,100,100,0,0,1,7,3,5,60,60,0,1")
    end = f"0:00:{secs:05.2f}"
    body = r"\N".join(rows)
    path.write_text(f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{style}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,{end},Hook,,0,0,0,,{{\\fad(0,150)}}{body}
""", encoding="utf-8")
    return path


def add_hook(clip: Path, text: str, out: Path | None = None, secs: float = 2.0):
    """Burn `text` into the middle of `clip` for its first `secs` seconds -> *_hook.mp4."""
    clip = Path(clip)
    out = Path(out) if out else clip.with_name(clip.stem + "_hook.mp4")
    dims = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=width,height", "-of", "csv=p=0", str(clip)]).strip().split(",")
    w, h = int(dims[0]), int(dims[1])
    ass = out.with_suffix(".hook.ass")
    hook_ass(text, ass, secs, w, h)
    esc = str(ass).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
    try:
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip), "-vf", f"subtitles='{esc}'",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "copy",
             "-movflags", "+faststart", str(out)])
    finally:
        ass.unlink(missing_ok=True)
    return out


def main(argv):
    import argparse
    p = argparse.ArgumentParser(prog="autoclipper hook",
                                description="Put hook text in the middle of a clip for its "
                                            "first ~2 seconds (writes <clip>_hook.mp4).")
    p.add_argument("clip", help="the clip .mp4")
    p.add_argument("text", help='the hook text, e.g. "Ron trying to get a Fortnite dub as Drake"')
    p.add_argument("--secs", type=float, default=2.0, help="how long it stays up (default 2)")
    p.add_argument("-o", "--out", help="output file (default: <clip>_hook.mp4)")
    a = p.parse_args(argv)
    if not Path(a.clip).exists():
        raise SystemExit(f"error: {a.clip} not found")
    print(add_hook(Path(a.clip), a.text, Path(a.out) if a.out else None, a.secs))
