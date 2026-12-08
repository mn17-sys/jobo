"""
autoclipper  —  find funny / hype moments in a stream VOD and cut them into shorts.

  python -m autoclipper https://www.twitch.tv/videos/123456789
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
    p.add_argument("source", help="VOD URL (Twitch/YouTube/Kick/...) or local video file")
    p.add_argument("-o", "--out", default="clips", help="output folder (default: clips)")
    p.add_argument("--top", type=int, default=8, help="max clips to output")
    p.add_argument("--candidates", type=int, default=None,
                   help="candidates to consider before AI reranking (default: 3x --top with --ai)")
    p.add_argument("--pre", type=int, default=20, help="seconds of setup before the peak")
    p.add_argument("--post", type=int, default=8, help="seconds after the peak")
    p.add_argument("--max-len", type=int, default=60, help="max clip length (s)")
    p.add_argument("--min-gap", type=int, default=90, help="min seconds between clip peaks")
    p.add_argument("--threshold", type=float, default=1.5, help="min excitement score")
    p.add_argument("--chat", choices=["auto", "on", "off"], default="auto",
                   help="use the VOD's chat replay as a signal (default: auto for URLs)")
    p.add_argument("--chat-delay", type=int, default=6, help="seconds chat lags the action")
    p.add_argument("--w-weight", type=float, default=1.5,
                   help="how much chat spamming W boosts a moment (0 = ignore)")
    p.add_argument("--only-w", action="store_true",
                   help="only clip moments where chat is spamming W")
    p.add_argument("--range", help="only analyze part of the VOD, e.g. 1:30:00-3:00:00 or 0-45:00")
    p.add_argument("--chat-file", help="chat JSON to use instead of downloading: a TwitchDownloaderCLI "
                   "chatdownload file, or a list of {t, msg}")
    p.add_argument("--ai", action="store_true", help="rerank + title clips with Claude (needs API key)")
    p.add_argument("--model", default="claude-opus-5-5", help="Claude model for --ai")
    p.add_argument("--captions", action="store_true", help="burn in word-by-word captions (Whisper)")
    p.add_argument("--whisper", default="small", help="faster-whisper model size (tiny/base/small/medium/large-v3)")
    p.add_argument("--no-vertical", action="store_true", help="keep 16:9 instead of 9:16")
    p.add_argument("--layout", choices=["blur", "crop"], default="blur", help="9:16 layout")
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


def main(argv=None):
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
    rng = parse_range(args.range)
    audio_offset = 0.0

    # 1. audio --------------------------------------------------------------
    if url:
        from . import download
        info = download.probe(url, metadata_only=args.chat_only)
        title = info.get("title") or info.get("id") or "vod"
        streamer = info.get("uploader") or info.get("channel") or ""
        log(f"VOD: {title}  ({fmt_ts(info.get('duration') or 0)})")
        if args.chat_only:
            raw_audio = None
        elif args.full_download:
            log("downloading full video...")
            local = download.download_full(url, work, args.max_height)
            raw_audio = local
        else:
            log("downloading audio only...")
            raw_audio, audio_offset = download.download_audio(url, work, rng[0], rng[1], info)
    else:
        streamer = ""
        if args.chat_only:
            raw_audio = None  # chat file does all the work; the source may be just a name
        elif not local.exists():
            sys.exit(f"error: {local} not found")
        else:
            raw_audio = local
    if raw_audio is None:  # chat-only: flat audio track, chat does all the work
        if not args.chat_file and not url:
            sys.exit("error: --chat-only needs a VOD URL or --chat-file")
        if not url:
            info = {}
        wav = None
        n = int(((info.get("duration") or 0) if url else 0)) + 1
        loud = None
    else:
        wav = audio.to_wav(raw_audio, work / "audio.wav")
        loud = audio.loudness_per_second(wav)
        n = len(loud)
        log(f"analyzed {fmt_ts(n)} of audio")

    # 2. chat ---------------------------------------------------------------
    msgs = []
    use_chat = args.chat == "on" or (args.chat == "auto" and (url or args.chat_file))
    if args.chat_file:
        from .chat import load_chat_file
        msgs = load_chat_file(args.chat_file)
        log(f"loaded {len(msgs):,} chat messages from {args.chat_file}")
    elif use_chat and url and "twitch.tv" in url:
        log("Twitch chat: auto-download is unsupported; pass --chat-file from TwitchDownloaderCLI "
            "for chat-based detection. Using audio only.")
    elif use_chat and url:
        from . import chat as chatmod
        log("downloading chat replay (can take a few minutes on long VODs)...")
        try:
            msgs = chatmod.fetch_chat(url, start=rng[0], end=rng[1], progress=log)
            (work / "chat.json").write_text(json.dumps(msgs))
        except Exception as e:  # chat not available for this site/VOD
            log(f"chat unavailable ({type(e).__name__}: {e}); using audio only")
    if loud is None:
        if not msgs:
            sys.exit("error: no chat available for this VOD, nothing to analyze in --chat-only mode")
        n = max(n, int(max(m["t"] for m in msgs)) + 2)
        loud = np.zeros(n)
    off = int(round(audio_offset))
    chat_arrays = None
    if msgs:
        from . import chat as chatmod
        shifted = [{"t": m["t"] - off, "msg": m["msg"]} for m in msgs]
        chat_arrays = chatmod.chat_series(shifted, n)
        log(f"{len(msgs):,} chat messages")

    # 3. detect -------------------------------------------------------------
    if args.only_w and chat_arrays is None:
        sys.exit("error: --only-w needs chat (a Twitch/YouTube VOD URL or --chat-file)")
    score, parts = detect.build_score(loud, chat_arrays, chat_delay=args.chat_delay,
                                      w_wspam=args.w_weight)
    if off:
        # the analyzed audio starts `off` seconds into the VOD: put scores on the VOD clock
        score = np.concatenate([np.zeros(off), score])
        parts = {k: np.concatenate([np.zeros(off), v]) for k, v in parts.items()}
    if rng != (None, None):
        lo, hi = rng[0] or 0, rng[1] or len(score)
        score = score.copy(); score[:lo] = 0; score[hi:] = 0
    n_cand = args.candidates or (args.top * 3 if args.ai else args.top)
    moments = detect.pick_moments(score, parts, top_k=n_cand, min_gap=args.min_gap,
                                  pre=args.pre, post=args.post, max_len=args.max_len,
                                  threshold=args.threshold, only_w=args.only_w)
    if not moments:
        log("no moments above threshold; try --threshold 1.0")
        return
    log(f"{len(moments)} candidate moments")

    # 4. transcripts + AI rerank -------------------------------------------
    words_by_moment = {}
    if args.ai or args.captions:
        from . import transcribe
        for i, m in enumerate(moments):
            log(f"transcribing {i + 1}/{len(moments)} @ {fmt_ts(m.peak)}")
            segs, words = transcribe.transcribe_window(wav, m.start, m.end, work, args.whisper)
            m.transcript = " ".join(t for _, _, t in segs)
            words_by_moment[id(m)] = (segs, words)
    if args.ai:
        from .llm import Judge
        from .chat import top_messages
        judge = Judge(args.model)
        for i, m in enumerate(moments):
            segs = words_by_moment[id(m)][0]
            try:
                r = judge.review(m.start, m.end, segs,
                                 top_messages(msgs, m.start, m.end + args.chat_delay), streamer)
            except Exception as e:
                log(f"AI review failed for {fmt_ts(m.peak)}: {e}")
                r = None
            if r:
                m.ai_score, m.title, m.reason = r["score"], r["title"], r["reason"]
                m.reason = (f"[chat spammed W] " if m.kind == "W" else "") + m.reason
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
              f"score {m.score:4.1f}{f' ai {m.ai_score:.1f}' if m.ai_score is not None else ''}  {label}")
    report = {"source": args.source, "title": title, "moments": [m.to_dict() for m in moments]}
    (out_dir / "highlights.json").write_text(json.dumps(report, indent=2))
    np.save(work / "score.npy", score) if args.keep_work else None
    if msgs:
        write_review(out_dir / "review.md", title, streamer, url, moments, msgs, args.chat_delay)
    if args.analyze_only:
        log(f"wrote {out_dir / 'highlights.json'}" + (f" and {out_dir / 'review.md'}" if msgs else ""))
        return

    # 6. render -------------------------------------------------------------
    from . import render
    for i, m in enumerate(moments, 1):
        name = f"{i:02d}_{fmt_ts(m.start).replace(':', '-')}_{slugify(m.title or m.kind)}.mp4"
        dst = out_dir / name
        caps = None
        if args.captions and id(m) in words_by_moment:
            caps = render.write_captions(words_by_moment[id(m)][1], m.start, m.end,
                                         work / f"cap_{i}.ass", not args.no_vertical)
        if local:
            src, offset = local, 0.0
        else:
            from . import download
            pad = 3.0  # keyframe slack
            s0 = max(0.0, m.start - pad)
            src, offset = download.download_section(url, s0, m.end + pad, work / f"sec_{i}.mp4",
                                                    args.max_height, info)
        log(f"rendering {name}")
        render.render(src, dst, m.start, m.end, vertical=not args.no_vertical,
                      layout=args.layout, captions=caps, src_offset=offset)
        if not local:
            src.unlink(missing_ok=True)
    log(f"done → {out_dir.resolve()}")
    if not args.keep_work:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
