"""Per-streamer "clip-farming" emotes from StreamElements chat stats.

Every chat has its own reaction language (ohnePixel's chat laughs with LOL, not KEKW). We take
the channel's most-used emotes across Twitch / BTTV / FFZ / 7TV, drop the ones that never mark
a clip moment (hearts, greetings, sub-hype spam...), and keep the top 3, or 4 when the 4th is
nearly as popular as the 3rd. Those become the main signal for finding moments."""
import json
import re
import time
import urllib.request
from pathlib import Path

CACHE = Path.home() / ".autoclipper" / "emotes.json"
API = "https://api.streamelements.com/kappa/v2/chatstats/{}/stats"

# Emotes that are popular but don't mean "something just happened".
NON_CLIP = re.compile(
    r"(<3|heart|love|luv|hug|kiss|wave|hii*|hello|hey|bye|gn|night|sleep|cozy|comfy|pat|"
    r"blankies|vibe|sub|prime|gift|hype ?train|catjam|ratjam|pepejam|dance|jam|kappa|"
    r"notlikethis|biblethump|elegiggle|^o7$|salute|nod|yep|nope|ok|okay|clap$|wink|smile|"
    r"pepega$|5head|3head|sadge|peeposad|mods|banned|bedge|hmm+|think|^gg$|^ggs?$|^f$)", re.I)

# What a reaction emote means (for labels and to recognise custom emotes like ohnePrayge).
KINDS = [
    ("funny", r"lol|lul|kek|lmao|lmfao|omegalul|icant|xd|dead|skull|laugh|haha|pepelaugh|sob|"
              r"\U0001f602|\U0001f923|\U0001f480"),
    ("hype", r"pog|gigachad|chad|banger|edm|ooo+|letsgo|hype|goat|fire|sheesh|insane|clip|"
             r"\U0001f525|peepohype|catjam_hype"),
    ("tense", r"pray|monka|scared|nervous|copium|hopium|cope"),
    ("L", r"ripbozo|bozo|^ez$|l+$|wtf|huh|what|weird|wha|shock|ayo|sus|cringe|aware|clueless"),
    ("W", r"^w+$|dub"),
]


def _get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "autoclipper"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def channel_emotes(channel: str):
    """[(emote, uses)] across all emote platforms, most used first. Cached for a day."""
    channel = channel.lower()
    try:
        cache = json.loads(CACHE.read_text())
    except (OSError, ValueError):
        cache = {}
    hit = cache.get(channel)
    if hit and time.time() - hit["at"] < 86400:
        return [tuple(x) for x in hit["emotes"]]
    data = _get_json(API.format(channel))
    combined = {}
    for key in ("twitchEmotes", "bttvEmotes", "ffzEmotes", "sevenTVEmotes"):
        for e in data.get(key) or []:
            combined[e["emote"]] = combined.get(e["emote"], 0) + int(e.get("amount", 0))
    emotes = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)
    cache[channel] = {"at": time.time(), "emotes": emotes}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache))
    return emotes


def _strip_prefix(emote: str, channel: str) -> str:
    """Channel emotes are prefixed (ohnePrayge -> Prayge). Strip a lowercase prefix."""
    m = re.match(r"^([a-z0-9]{2,})([A-Z].*)$", emote)
    return m.group(2) if m else emote


def kind_of(emote: str, channel: str = "") -> str | None:
    base = _strip_prefix(emote, channel)
    for name, pat in KINDS:
        if re.search(pat, base, re.I) or re.search(pat, emote, re.I):
            return name
    return None


def is_clip_emote(emote: str, channel: str = "") -> bool:
    if emote.startswith("!"):  # bot commands, not emotes
        return False
    base = _strip_prefix(emote, channel)
    if NON_CLIP.search(base) and not kind_of(emote, channel):
        return False
    if emote in ("<3", "❤️", "❤"):
        return False
    return True


def clip_emotes(channel: str, max_n: int = 4, fourth_ratio: float = 0.9):
    """Top 3 (or 4) clip-farming emotes: [(emote, uses, kind)]."""
    picks = []
    for emote, uses in channel_emotes(channel):
        if not is_clip_emote(emote, channel):
            continue
        picks.append((emote, uses, kind_of(emote, channel) or "reaction"))
        if len(picks) == max_n:
            break
    if len(picks) == 4 and picks[3][1] < fourth_ratio * picks[2][1]:
        picks = picks[:3]
    return picks


def describe(picks) -> str:
    names = ["primary", "secondary", "tertiary", "4th"]
    return ", ".join(f"{names[i]} {e} ({u / 1000:.0f}K, {k})" for i, (e, u, k) in enumerate(picks))
