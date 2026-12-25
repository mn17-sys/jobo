"""
autoclipper  —  find funny / hype moments in a stream VOD and cut them into shorts.

  python -m autoclipper https://www.twitch.tv/videos/123456789
  python -m autoclipper "jasontheween fortnite 12/7/26"   # only the Fortnite part of that day's stream
  python -m autoclipper "jasontheween 12/7/26"            # the whole stream
  python -m autoclipper "jasontheween fortnite 12/7/26 5" # 5 clips
  python -m autoclipper "kick:trainwreckstv 12/7/26"      # Kick: same, with a kick: prefix
  python -m autoclipper ./my_vod.mp4 --top 5 --no-vertical
  python -m autoclipper URL --ai --captions          # Whisper + Claude reranking & titles
  python -m autoclipper URL --analyze-only           # just print timestamps, cut nothing
  python -m autoclipper URL --only-w                 # only moments where chat spams W
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import audio, detect
from .util import fmt_ts, is_url, need, slugify


def log(*a):
    print("[autoclipper]", *a, file=sys.stderr, flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="autoclipper", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help='VOD URL, local video file, or "streamer [category] date" '
                   '(Twitch; prefix kick: for Kick), e.g. "jasontheween fortnite 12/7/26"')
    p.add_argument("-o", "--out", default="clips", help="output folder (default: clips)")
    p.add_argument("--top", type=int, default=8, help="max clips to output")
    p.add_argument("--candidates", type=int, default=None,
                   help="candidates to consider before AI reranking (default: 3x --top with --ai)")
    p.add_argument("--pre", type=int, default=8,
                   help="at most this many seconds of setup before the payoff; the clip then "
                        "starts on the first real line after that (was 10)")
    p.add_argument("--post", type=int, default=3,
                   help="at least this many seconds after the payoff; the clip runs on until "
                        "the last big reaction ends (was a fixed 6)")
    p.add_argument("--hold", type=float, default=3.5,
                   help="seconds to hold after the last reaction so it sits (default 3.5)")
    p.add_argument("--loose-edges", action="store_true",
                   help="old cuts: don't snap the start to the first line or the end to the "
                        "last reaction")
    p.add_argument("--min-len", type=int, default=15, help="min clip length (s)")
    p.add_argument("--max-len", type=int, default=20, help="max clip length (s)")
    p.add_argument("--min-gap", type=int, default=90, help="min seconds between clip peaks")
    p.add_argument("--threshold", type=float, default=None,
                   help="min excitement score (default: no cutoff, always output --top clips)")
    p.add_argument("--chat", choices=["auto", "on", "off"], default="auto",
                   help="use the VOD's chat replay as a signal (default: auto for URLs)")
    p.add_argument("--chat-delay", type=int, default=6, help="seconds chat lags the action")
    p.add_argument("--emotes", help="override the streamer's clip emotes, most important first, "
                   "e.g. LOL,GIGACHAD,KEKW (default: researched from StreamElements)")
    p.add_argument("--no-emote-research", action="store_true",
                   help="don't look up the streamer's emotes")
    p.add_argument("--w-weight", type=float, default=1.5,
                   help="how much chat spamming W boosts a moment (0 = ignore)")
    p.add_argument("--only-w", action="store_true",
                   help="only clip moments where chat is spamming W")
    p.add_argument("--keep-gift-hype", action="store_true",
                   help="don't discount chat hype that follows gifted subs / bits / donations")
    p.add_argument("--no-look", action="store_true",
                   help="skip the quick look at each candidate's gameplay (frozen screens "
                        "like menus/dashboards rank lower)")
    p.add_argument("--no-learn", action="store_true",
                   help="don't use your ratings (ratings.csv) to rank the picks")
    p.add_argument("--no-checks", action="store_true",
                   help="skip the after-render checks and review.html")
    p.add_argument("--range", help="only analyze part of the VOD, e.g. 1:30:00-3:00:00 or 0-45:00")
    p.add_argument("--chat-file", help="chat JSON to use instead of downloading: a TwitchDownloaderCLI "
                   "chatdownload file, or a list of {t, msg}")
    p.add_argument("--ai", action="store_true", help="rerank + title clips with Claude (needs API key)")
    p.add_argument("--model", default="claude-opus-5-5", help="Claude model for --ai")
    p.add_argument("--captions", action="store_true", help="burn in word-by-word captions (Whisper)")
    p.add_argument("--primary-color", default="white",
                   help="caption colour for the streamer on facecam (name or #RRGGBB)")
    p.add_argument("--secondary-color", default="softblue",
                   help="caption colour for every other voice (Discord, duo partner...); "
                        "default softblue (#8FC3E3), a light blue that isn't too bright")
    p.add_argument("--no-captions", dest="captions", action="store_false",
                   help="no captions (the default; --captions turns them on)")
    p.add_argument("--no-censor", action="store_true", help="don't censor swear words in captions")
    p.add_argument("--no-speakers", action="store_true",
                   help="don't tell voices apart: all captions in --primary-color")
    p.add_argument("--vocab", "--names", dest="vocab",
                   help="names to spell right in captions, e.g. \"Lacy, Ron, Clix\" "
                   "(the streamer's name is always used; remembered per streamer)")
    p.add_argument("--spike-share", type=float, default=0.4,
                   help="share of clips reserved for chat message-rate spikes (hype moments), "
                        "default 0.4; 0 to rank on the combined score only")
    p.add_argument("--whisper", default="large-v3",
                   help="faster-whisper model size (tiny/base/small/medium/large-v3; default large-v3, the most accurate)")
    p.add_argument("--no-vertical", action="store_true", help="keep 16:9 instead of 9:16")
    p.add_argument("--layout", choices=["facecam", "blur", "crop"], default="facecam",
                   help="9:16 layout (default facecam: streamer cam in the top third, gameplay below)")
    p.add_argument("--cam", help="facecam box as fractions of the frame x,y,w,h "
                   "(default: auto-detect, remembered per streamer)")
    p.add_argument("--cam-side", choices=["largest", "right", "left"], default="largest",
                   help="which facecam to use if the stream shows several "
                        "(default largest: the streamer's own cam is usually the biggest)")
    p.add_argument("--one-cam", action="store_true",
                   help="use one facecam box for the whole stream instead of finding it in "
                        "each clip (layouts often change between lobby, game and dashboard)")
    p.add_argument("--redetect-cam", action="store_true", help="ignore the remembered facecam box")
    p.add_argument("--max-height", type=int, default=1080, help="max source resolution to download")
    p.add_argument("--full-download", action="store_true",
                   help="download the whole VOD instead of only the clip sections")
    p.add_argument("--chat-only", action="store_true",
                   help="skip audio/video entirely: find moments from chat replay alone "
                        "(implies --analyze-only; for environments that can't reach video CDNs)")
    p.add_argument("--analyze-only", action="store_true", help="find moments, don't render")
    p.add_argument("--keep-work", action="store_true", help="keep temp files (audio, chat)")
    return p.parse_args(argv)


def to_sec(t: str) -> int:
    parts = [int(x) for x in t.strip().split(":")]
    sec = 0
    for x in parts:
        sec = sec * 60 + x
    return sec


def parse_range(r):
    if not r:
        return (None, None)
    a, b = r.split("-")
    return (to_sec(a) if a else None, to_sec(b) if b else None)


def vod_link(url, sec):
    if not url:
        return ""
    sec = int(max(0, sec))
    if "twitch.tv" in url:
        return f"{url.split('?')[0]}?t={sec // 3600}h{sec % 3600 // 60}m{sec % 60}s"
    if "youtube.com" in url or "youtu.be" in url:
        return f"{url}{'&' if '?' in url else '?'}t={sec}s"
    return url


def _at_edge(box, tol=0.04) -> bool:
    """Facecam overlays sit against an edge of the frame; a face floating mid-screen is
    usually a character in the game (e.g. a Fortnite skin in the lobby)."""
    x, y, w, h = box
    return x <= tol or y <= tol or x + w >= 1 - tol or y + h >= 1 - tol


def spike_note(m) -> str:
    """'  chat 4.2x normal' for moments picked from a chat message-rate spike."""
    if m.source != "chat spike":
        return ""
    return f"  chat {m.signals.get('rate_x', 0):.1f}x normal"


NAMES = Path.home() / ".autoclipper" / "names.json"


def remember_names(streamer: str, vocab: str | None) -> str:
    """Merge this run's --vocab with the names remembered for this streamer; save and
    return them all as one comma-separated string."""
    key = (streamer or "").lower()
    try:
        data = json.loads(NAMES.read_text()) if NAMES.exists() else {}
    except (OSError, ValueError):
        data = {}
    names = list(data.get(key, []))
    for n in (vocab or "").split(","):
        n = n.strip()
        if n and n.lower() not in {x.lower() for x in names}:
            names.append(n)
    if key and names != data.get(key, []):
        data[key] = names
        try:
            NAMES.parent.mkdir(parents=True, exist_ok=True)
            NAMES.write_text(json.dumps(data, indent=2))
        except OSError:
            pass
    return ", ".join(names)


def write_review(path, title, streamer, url, moments, msgs, chat_delay):
    """Human/AI-readable dossier: what chat was saying in and around each moment."""
    from .chat import is_w_spam
    out = [f"# Clip candidates: {title}", f"Streamer: {streamer}", f"Source: {url or ''}", ""]
    for i, m in enumerate(moments, 1):
        lo, hi = m.start - 30, m.end + chat_delay + 10
        win = sorted((x for x in msgs if lo <= x["t"] <= hi), key=lambda x: x["t"])
        inside = [x for x in win if m.start <= x["t"] - chat_delay <= m.end]
        w = sum(is_w_spam(x["msg"]) for x in inside)
        out += [f"## {i}. {fmt_ts(m.start)} - {fmt_ts(m.end)}  [{m.kind}]  score {m.score:.1f}",
                f"Watch: {vod_link(url, m.start)}",
                f"Chat during clip: {len(inside)} msgs, {w} W-spam"
                + (f"  |  transcript: {m.transcript}" if m.transcript else ""),
                "```"]
        # cap volume but keep the shape: sample evenly if huge
        step = max(1, len(win) // 120)
        for x in win[::step]:
            out.append(f"{fmt_ts(x['t'])}  {x['msg'][:120]}")
        out += ["```", ""]
    path.write_text("\n".join(out), encoding="utf-8")


def sample_frames(url, local, info, times, work, max_height):
    """Grab one still per time (VOD seconds) as BGR arrays."""
    import cv2
    from . import hls
    from .util import run
    frames = []
    fmt = hls.pick_format(info, audio_only=False, max_height=max_height) if url and info else None
    for k, t in enumerate(times):
        png = work / f"cam_{k}.png"
        try:
            if local is not None:
                run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.1f}", "-i", str(local),
                     "-frames:v", "1", str(png)])
            elif fmt:
                ts = work / f"cam_{k}.ts"
                off = hls.download_range(fmt["url"], ts, t, t + 1)
                run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0, t - off):.1f}",
                     "-i", str(ts), "-frames:v", "1", str(png)])
                ts.unlink(missing_ok=True)
            else:
                continue
            img = cv2.imread(str(png))
            if img is not None:
                frames.append(img)
        except Exception as e:
            log(f"  couldn't grab frame at {fmt_ts(t)}: {e}")
    return frames


def find_cam(args, url, local, info, streamer, ranges, work):
    from . import facecam
    if args.cam:
        return facecam.parse_box(args.cam)
    if streamer and not args.redetect_cam:
        box = facecam.load_preset(streamer)
        if box:
            log(f"using remembered facecam box for {streamer}: {box}")
            return box
    total = int(info.get("duration") or 0) if info else 0
    spans = [((a or 0), (b or total)) for a, b in ranges] if total or local is None else []
    if local is not None and not total:
        from .audio import duration
        total = int(duration(local))
        spans = [((a or 0), (b or total)) for a, b in ranges]
    spans = [(a, b) for a, b in spans if b > a]
    if not spans:
        return None
    length = sum(b - a for a, b in spans)
    times = []
    for k in range(16):  # 16 stills spread over the analyzed footage
        pos = length * (k + 0.5) / 16
        for a, b in spans:
            if pos < b - a:
                times.append(a + pos)
                break
            pos -= b - a
    log("finding the facecam...")
    frames = sample_frames(url, local, info, times, work, args.max_height)
    box = facecam.detect(frames, args.cam_side)
    if box:
        log(f"facecam at x={box[0]:.0%} y={box[1]:.0%} w={box[2]:.0%} h={box[3]:.0%} of the frame")
        if streamer:
            facecam.save_preset(streamer, box)
    return box


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rate":  # python -m autoclipper rate <folder> [scores...]
        from . import ratings
        return ratings.main(argv[1:])
    if argv and argv[0] == "intel":  # python -m autoclipper intel <command>
        from .intel.cli import main as intel_main
        return intel_main(argv[1:])
    if argv and argv[0] == "hook":  # python -m autoclipper hook <clip.mp4> "text"
        from . import post
        return post.main(argv[1:])
    args = parse_args(argv)
    if args.chat_only:
        args.analyze_only = True
        if args.ai or args.captions:
            sys.exit("error: --ai/--captions need audio; drop --chat-only")
    else:
        need("ffmpeg"); need("ffprobe")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="autoclip_", dir=out_dir if args.keep_work else None))
    url = args.source if is_url(args.source) else None
    local = None if url else Path(args.source)
    title = local.stem if local else ""
    ranges = [parse_range(args.range)]
    query_streamer = None

    # 0. "streamer [category] date" -> VOD + category time ranges ------------
    if local is not None and not local.exists():
        from . import find
        if find.looks_like_query(args.source):
            try:
                url, found_ranges, label, count = find.resolve(args.source, log)
                if count:
                    args.top = count
            except (LookupError, ValueError) as e:
                sys.exit(f"error: {e}")
            local = None
            query_streamer = find.parse_query(args.source)[0]
            if args.range is None:
                ranges = found_ranges
            if args.out == "clips":
                out_dir = Path("clips") / label
                out_dir.mkdir(parents=True, exist_ok=True)
    whole = ranges == [(None, None)]

    # 1. audio --------------------------------------------------------------
    info = {}
    streamer = ""
    pieces = []  # (wav, vod_offset_seconds, loudness_per_second)
    if url:
        from . import download
        info = download.probe(url, metadata_only=args.chat_only)
        title = info.get("title") or info.get("id") or "vod"
        streamer = info.get("uploader") or info.get("channel") or ""
        log(f"VOD: {title}  ({fmt_ts(info.get('duration') or 0)})")
    if args.chat_only:
        if not url and not args.chat_file:
            sys.exit("error: --chat-only needs a VOD URL or --chat-file")
    elif url and args.full_download:
        log("downloading full video...")
        local = download.download_full(url, work, args.max_height)
    elif url:
        for k, (a, b) in enumerate(ranges):
            span = "" if (a is None and b is None) else f" ({fmt_ts(a or 0)}-{fmt_ts(b) if b else 'end'})"
            log(f"downloading audio{span}...")
            sub = work / f"r{k}"
            sub.mkdir()
            raw, off = download.download_audio(url, sub, a, b, info)
            wav = audio.to_wav(raw, sub / "audio.wav")
            raw.unlink(missing_ok=True)
            # exact start time: rounding it would shift transcripts/captions by up to 0.5 s
            pieces.append((wav, float(off), audio.loudness_per_second(wav)))
    elif not local.exists():
        sys.exit(f"error: {local} not found (and it doesn't look like a URL or "
                 f'"streamer category date")')
    if local is not None and not args.chat_only and not pieces:
        wav = audio.to_wav(local, work / "audio.wav")
        pieces.append((wav, 0, audio.loudness_per_second(wav)))
    if pieces:
        log(f"analyzed {fmt_ts(sum(len(l) for _, _, l in pieces))} of audio")

    # 2. chat ---------------------------------------------------------------
    msgs = []
    use_chat = args.chat == "on" or (args.chat == "auto" and (url or args.chat_file))
    if args.chat_file:
        from .chat import load_chat_file
        msgs = load_chat_file(args.chat_file)
        log(f"loaded {len(msgs):,} chat messages from {args.chat_file}")
    elif use_chat and url and "twitch.tv/videos/" in url:
        from . import tdl
        spans = ranges if not whole else [(None, None)]
        log("downloading Twitch chat...")
        try:
            msgs = tdl.download_chat(url, spans, work, log)
            log(f"{len(msgs):,} chat messages")
        except Exception as e:
            log(f"Twitch chat unavailable ({e}); using audio only")
    elif use_chat and url and "kick.com/" in url and "/videos/" in url:
        from . import kick
        log("downloading Kick chat...")
        try:
            a, b = (ranges[0] if len(ranges) == 1 else (None, None))
            msgs = kick.fetch_chat(url, start=a, end=b, progress=log)
            (work / "chat.json").write_text(json.dumps(msgs))
            log(f"{len(msgs):,} chat messages")
        except Exception as e:
            log(f"Kick chat unavailable ({type(e).__name__}: {e}); using audio only")
    elif use_chat and url:
        from . import chat as chatmod
        log("downloading chat replay (can take a few minutes on long VODs)...")
        try:
            a, b = (ranges[0] if len(ranges) == 1 else (None, None))
            msgs = chatmod.fetch_chat(url, start=a, end=b, progress=log)
            (work / "chat.json").write_text(json.dumps(msgs))
        except Exception as e:  # chat not available for this site/VOD
            log(f"chat unavailable ({type(e).__name__}: {e}); using audio only")
    if not pieces:  # chat-only: flat audio track, chat does all the work
        if not msgs:
            sys.exit("error: no chat available for this VOD, nothing to analyze in --chat-only mode")
        n = max(int(info.get("duration") or 0), int(max(m["t"] for m in msgs))) + 2
        pieces.append((None, 0, np.zeros(n)))
    if args.only_w and not msgs:
        sys.exit("error: --only-w needs chat (a Twitch/YouTube VOD URL or --chat-file)")

    # 2b. the streamer's own clip-farming emotes ------------------------------
    targets = []
    channel = (query_streamer or info.get("uploader_id") or streamer or "").lower()
    if args.emotes:
        targets = [e.strip() for e in args.emotes.split(",") if e.strip()]
    elif channel and not args.no_emote_research:
        from . import emotes as emod
        try:
            picks = emod.clip_emotes(channel)
            targets = [e for e, _, _ in picks]
            log(f"{channel}'s clip emotes: {emod.describe(picks)}")
        except Exception as e:
            log(f"emote research unavailable for {channel} ({e}); using generic reactions")
    if targets and not msgs:
        log("  (emotes are only counted when chat is available)")

    # 3. detect: score each analyzed piece, then put it on the VOD clock -----
    from .chat import chat_series
    total = max(int(round(off)) + len(l) for _, off, l in pieces)
    total = max(total, int(info.get("duration") or 0) + 1)
    score = np.zeros(total)
    parts = {}
    for _, off_exact, loud in pieces:
        off = int(round(off_exact))  # per-second score arrays
        chat_arrays = None
        if msgs:
            chat_arrays = chat_series([{"t": m["t"] - off, "msg": m["msg"]} for m in msgs],
                                      len(loud), targets)
        sc, pa = detect.build_score(loud, chat_arrays, chat_delay=args.chat_delay,
                                    w_wspam=args.w_weight,
                                    discount_support=not args.keep_gift_hype)
        score[off:off + len(sc)] = sc
        for k, v in pa.items():
            parts.setdefault(k, np.zeros(total))[off:off + len(v)] = v
    if not whole:  # only allow peaks inside the requested ranges
        mask = np.zeros(total, dtype=bool)
        for a, b in ranges:
            mask[(a or 0):(b or total)] = True
        score = np.where(mask, score, -np.inf)
    look = not args.no_look and not args.chat_only and not args.ai
    n_cand = args.candidates or (args.top * 3 if args.ai else args.top * 2 if look else args.top)
    moments = detect.pick_moments(score, parts, top_k=n_cand, min_gap=args.min_gap,
                                  pre=args.pre, post=args.post, min_len=args.min_len,
                                  max_len=args.max_len,
                                  threshold=args.threshold, only_w=args.only_w,
                                  spike_share=args.spike_share)
    if not whole:  # keep clip windows inside the ranges too
        for m in moments:
            for a, b in ranges:
                if (a or 0) <= m.peak <= (b or total):
                    m.start, m.end = max(m.start, a or 0), min(m.end, b or total)
    if not args.loose_edges:  # cut on the first real line, end on the last reaction
        for m in moments:
            wav, off = next(((w, o) for w, o, l in pieces if w is not None and o <= m.payoff < o + len(l)),
                            (None, 0))
            if wav is None or m.payoff < 0:
                continue
            t0 = m.payoff - args.pre - 3
            try:
                env = audio.envelope(wav, t0 - off, max(m.payoff, m.peak + args.chat_delay)
                                     + args.max_len + args.hold - off)
                r = detect.tighten_edges(env, t0, m.payoff, pre=args.pre, post=args.post,
                                         min_len=args.min_len, max_len=args.max_len,
                                         # chat can lag less than --chat-delay: look for the
                                         # reaction up to when chat actually went off
                                         react_by=m.peak + args.chat_delay + 6 if msgs else None,
                                         hold=args.hold)
            except Exception as e:
                log(f"  couldn't tighten {fmt_ts(m.start)} ({e})")
                r = None
            if r:
                m.start, m.end = r
                if not whole:
                    for a, b in ranges:
                        if (a or 0) <= m.peak <= (b or total):
                            m.start, m.end = max(m.start, a or 0), min(m.end, b or total)
    if targets and msgs:  # label each moment with the emote chat farmed
        from .chat import top_target
        for m in moments:
            em = top_target(msgs, m.start, m.end + args.chat_delay, targets)
            if em and m.kind != "W" and m.source != "chat spike":
                m.kind = em
    if not moments:
        log("no moments found" + (" above --threshold" if args.threshold is not None else ""))
        return
    for m in moments:  # say when gifted subs / bits took the air out of chat's reaction
        sf = m.signals.get("support_factor", 1.0)
        if sf < 0.8:
            m.notes.append(f"chat hype discounted {1 - sf:.0%}: it followed gifted subs/bits")
    if look:
        from . import visual
        log(f"taking a quick look at the gameplay in {len(moments)} candidate moments...")
        for k, m in enumerate(moments):
            try:
                m.look = visual.check(url, local, info, m.start, m.end, work, k)
            except Exception as e:
                log(f"  couldn't look at {fmt_ts(m.start)} ({e})")
            pen = visual.penalty(m.look)
            m.signals["look_factor"] = 1 - pen
            if pen >= 0.05:
                m.score *= 1 - pen
                m.notes.append(f"screen frozen {m.look['still']:.0%} of the clip "
                               f"(menu/dashboard?): score -{pen:.0%}")
    if not args.no_learn and not args.ai:
        from . import ratings
        rows = ratings.load()
        bonus = ratings.learn(rows, query_streamer or streamer)
        if bonus:
            log(ratings.describe(bonus, len(rows)))
            ratings.apply(moments, bonus, rows, (info or {}).get("id", ""))
    if (look or not args.no_learn) and not args.ai:
        moments = detect.select(moments, args.top, args.spike_share)
    log(f"{len(moments)} candidate moments")

    # 4. transcripts + AI rerank -------------------------------------------
    words_by_moment = {}
    if args.ai or args.captions:
        from . import transcribe
        # names fix near-miss spellings in the transcript (e.g. "Lacey" -> "Lacy")
        import re as _re
        names = [w for w in _re.findall(r"[A-Za-z][A-Za-z']+", f"{remember_names(query_streamer or streamer, args.vocab)} {streamer}")
                 if len(w) >= 3]
        names = list(dict.fromkeys(w if not w.isupper() else w.capitalize() for w in names))
        for i, m in enumerate(moments):
            log(f"transcribing {i + 1}/{len(moments)} @ {fmt_ts(m.peak)}")
            wav, off = next(((w, o) for w, o, l in pieces if o <= m.peak < o + len(l)), (None, 0))
            if wav is None:
                continue
            segs, words = transcribe.transcribe_window(wav, m.start - off, m.end - off, work,
                                                       args.whisper, names=names)
            segs = [(a + off, b + off, t) for a, b, t in segs]
            words = [(a + off, b + off, t) for a, b, t in words]
            m.transcript = " ".join(t for _, _, t in segs)
            words_by_moment[id(m)] = (segs, words)
        if args.captions and not args.no_speakers:
            from . import speakers
            try:
                embed = speakers.Embedder(log)
                log("learning the streamer's voice...")
                voices = speakers.learn(pieces, embed, log)
                for m in moments:
                    if id(m) not in words_by_moment:
                        continue
                    wav, off = next(((w, o) for w, o, l in pieces if o <= m.peak < o + len(l)))
                    segs, words = words_by_moment[id(m)]
                    lab = speakers.label_words(wav, off, words, voices, embed, segs)
                    words_by_moment[id(m)] = (segs, lab)
                    m.speakers = [{"t": round(w[0], 2), "word": w[2], "primary": w[3],
                                   "margin": round(w[4], 3)} for w in lab]
            except Exception as e:
                log(f"speaker detection failed ({e}); captions will be one colour")
    if args.ai:
        from .llm import Judge
        from .chat import top_messages
        judge = Judge(args.model)
        for i, m in enumerate(moments):
            segs = words_by_moment.get(id(m), ([], []))[0]
            try:
                r = judge.review(m.start, m.end, segs,
                                 top_messages(msgs, m.start, m.end + args.chat_delay), streamer)
            except Exception as e:
                log(f"AI review failed for {fmt_ts(m.peak)}: {e}")
                r = None
            if r:
                m.ai_score, m.title, m.reason = r["score"], r["title"], r["reason"]
                m.reason = ("[chat spammed W] " if m.kind == "W" else "") + m.reason
                m.kind = "W" if m.kind == "W" and r["category"] != "not_a_clip" else r["category"]
                m.start, m.end = r["start"], r["end"]
                log(f"  {fmt_ts(m.peak)}  {r['score']:.1f}/10  {r['category']:<9} {r['title']}")
        moments = [m for m in moments if m.kind != "not_a_clip"]
        moments.sort(key=lambda m: (m.ai_score or 0, m.score), reverse=True)
    moments = moments[: args.top]

    # 5. report -------------------------------------------------------------
    print(f"\nTop moments in: {title}")
    for i, m in enumerate(moments, 1):
        label = m.title or m.transcript[:60]
        print(f"{i:2d}. {fmt_ts(m.start)} - {fmt_ts(m.end)}  [{m.kind:<5}] "
              f"score {m.score:4.1f}{f' ai {m.ai_score:.1f}' if m.ai_score is not None else ''}"
              f"{spike_note(m)}  {label}")
        for note in m.notes:
            print(f"      - {note}")
    report = {"source": args.source, "title": title, "moments": [m.to_dict() for m in moments]}
    (out_dir / "highlights.json").write_text(json.dumps(report, indent=2))
    np.save(work / "score.npy", score) if args.keep_work else None
    if msgs:
        write_review(out_dir / "review.md", title, streamer, url, moments, msgs, args.chat_delay)
    stream_date = ""
    if query_streamer:
        from . import find
        stream_date = f"{find.parse_query(args.source)[2]:%Y-%m-%d}"
    feat_args = (out_dir, query_streamer or streamer, stream_date, info.get("id", "") if info else "")
    from . import ratings as _ratings
    _ratings.write_features(*feat_args, moments)
    if args.analyze_only:
        log(f"wrote {out_dir / 'highlights.json'}" + (f" and {out_dir / 'review.md'}" if msgs else ""))
        return

    # 6. render -------------------------------------------------------------
    from . import render
    cam = None
    if not args.no_vertical and args.layout == "facecam":
        cam = find_cam(args, url, local, info, streamer, ranges, work)
        if cam is None:
            log("no facecam found; using the blurred-background layout instead "
                "(set one with --cam x,y,w,h)")
    for i, m in enumerate(moments, 1):
        name = f"{i:02d}_{fmt_ts(m.start).replace(':', '-')}_{slugify(m.title or m.kind)}.mp4"
        dst = out_dir / name
        m.file = name
        caps = clean = None
        if args.captions and id(m) in words_by_moment:
            from . import subs
            caps, clean = subs.keep(dst, render.caption_lines(words_by_moment[id(m)][1], m.start, m.end),
                                    work / f"cap_{i}.ass", vertical=not args.no_vertical,
                                    seam=cam is not None,
                                    primary_color=args.primary_color,
                                    secondary_color=args.secondary_color,
                                    do_censor=not args.no_censor)
        if local:
            src, offset = local, 0.0
        else:
            from . import download
            pad = 3.0  # keyframe slack
            s0 = max(0.0, m.start - pad)
            src, offset = download.download_section(url, s0, m.end + pad, work / f"sec_{i}.mp4",
                                                    args.max_height, info)
        clip_cam = cam
        if cam is not None and not args.cam and not args.one_cam:
            from . import facecam
            ts = [m.start + (m.end - m.start) * (k + 0.5) / 6 for k in range(6)]
            frames = sample_frames(None, src, None, [t - offset for t in ts], work, args.max_height)
            box = facecam.detect(frames, args.cam_side)
            if box and not _at_edge(box):  # a face mid-screen is a game skin, not a cam overlay
                log(f"  ignoring a face mid-screen at x={box[0]:.0%} y={box[1]:.0%} (not a facecam)")
                box = None
            elif box and (box[2] > 0.45 or box[3] > 0.5):  # a webcam overlay is never most of the screen
                log(f"  ignoring a {box[2]:.0%} x {box[3]:.0%} 'facecam' (a face in the game, not a cam)")
                box = None
            if box and not facecam.same_cam(box, cam):  # layout changed in this clip
                clip_cam = box
                if any(abs(a - b) > 0.02 for a, b in zip(box, cam)):
                    log(f"  facecam moved in this clip: x={box[0]:.0%} y={box[1]:.0%} "
                        f"w={box[2]:.0%} h={box[3]:.0%}")
        m.cam = list(clip_cam) if clip_cam else None
        log(f"rendering {name}")
        render.render(src, dst, m.start, m.end, vertical=not args.no_vertical,
                      layout=args.layout if clip_cam or args.layout != "facecam" else "blur",
                      cam=clip_cam, captions=caps, src_offset=offset, clean=clean)
        if not local:
            src.unlink(missing_ok=True)
    report = {"source": args.source, "title": title, "moments": [m.to_dict() for m in moments]}
    (out_dir / "highlights.json").write_text(json.dumps(report, indent=2))
    _ratings.write_features(*feat_args, moments)
    if not args.no_checks:
        from . import checks
        log("checking every clip (facecam, frozen or silent opening)...")
        results = []
        for i, m in enumerate(moments, 1):
            try:
                r = checks.check_clip(out_dir / m.file, facecam=bool(m.cam) and not args.no_vertical)
            except Exception as e:
                r = {"duration": m.end - m.start, "face": None, "warnings": [f"check failed: {e}"]}
            results.append(r)
            for w in r["warnings"]:
                log(f"  ⚠ clip {i}: {w}")
        flagged = sum(bool(r["warnings"]) for r in results)
        page = checks.write_html(out_dir, title, moments, results,
                                 (lambda t: vod_link(url, t)) if url else None)
        log(f"all {len(moments)} clips passed the checks" if not flagged
            else f"{flagged} of {len(moments)} clips flagged; see {page.name}")
    try:
        from . import post
        game = find.parse_query(args.source)[1] if query_streamer else None
        post.write_post(out_dir, moments, query_streamer or streamer, game)
    except Exception as e:
        log(f"couldn't write post.txt ({e})")
    log(f"done → {out_dir.resolve()}  (rate them: python -m autoclipper rate \"{out_dir}\")")
    if not args.keep_work:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
