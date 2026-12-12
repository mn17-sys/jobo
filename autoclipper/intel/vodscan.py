"""VOD pass: find clip candidates in a finished stream, resumably.

Reuses jobo's detectors (audio loudness, chat rate/emotes/W spam with gift-sub discounting,
payoff-anchored edges) and adds: transcripts of every candidate window (local
faster-whisper, free), a visual motion check, the rubric pre-score, an "already clipped by
viewers" check (official Twitch API only), and a candidate row per moment in the database.

Each stage writes its output into the job folder and the job row records the last finished
stage, so a crashed or killed scan picks up where it stopped."""
import json
import time
from pathlib import Path

import numpy as np

from .. import audio, detect
from ..util import fmt_ts
from . import db as dbm
from . import scoring

STAGES = ["probe", "audio", "chat", "detect", "transcribe", "look", "score"]


def _log(*a):
    print(*a, flush=True)


def _vod_id(url):
    import re
    m = re.search(r"videos/(\d+)", url or "")
    return m.group(1) if m else None


def _done(job, stage):
    return job["stage"] and STAGES.index(job["stage"]) >= STAGES.index(stage)


def scan(source, *, con=None, count=12, rng=None, work_root=None, whisper="small",
         look_top=None, log=_log, chat=True):
    """source: a VOD URL or a jobo query like "jasontheween fortnite 12/10/26".
    rng: (start, end) seconds to limit the scan. Returns the candidate ids, best first."""
    from .. import find
    con = con or dbm.connect()
    ranges = [rng] if rng else [(None, None)]
    if not source.startswith("http"):
        url, found, _label, n = find.resolve(source, log)
        if not rng:
            ranges = found
        count = n or count
    else:
        url = source
    vod = _vod_id(url)
    work = Path(work_root or Path.home() / ".autoclipper" / "jobs") / f"vod_{vod or abs(hash(url))}"
    work.mkdir(parents=True, exist_ok=True)
    job = dbm.get_or_create_job(con, "vod_scan", url, work)
    jid = job["id"]
    if job["state"] == "done" and job["stage"] == "score":
        log(f"already scanned (job {jid}); re-scoring from saved stages")
        dbm.update_job(con, jid, stage="look")
        job = con.execute("SELECT * FROM processing_jobs WHERE id=?", (jid,)).fetchone()
    dbm.update_job(con, jid, state="running", error=None)
    t_start = time.time()
    try:
        out = _run(con, job, url, vod, work, ranges, count, whisper, look_top, log, chat)
        dbm.update_job(con, jid, state="done", progress=1.0)
        return out
    except Exception as e:
        dbm.update_job(con, jid, state="failed", error=f"{type(e).__name__}: {e}"[:500])
        raise
    finally:
        dbm.add_cost(con, jid, "wall_seconds", time.time() - t_start)


def _stage(con, jid, name, progress):
    dbm.update_job(con, jid, stage=name, progress=progress)


def _run(con, job, url, vod, work, ranges, count, whisper, look_top, log, use_chat):
    from .. import download
    jid = job["id"]
    info_p = work / "info.json"
    if not info_p.exists():
        info_p.write_text(json.dumps(download.probe(url)))
    info = json.loads(info_p.read_text())
    login = (info.get("uploader_id") or info.get("uploader") or "").lower()
    log(f"VOD {vod}: {info.get('title', '')[:70]} ({fmt_ts(info.get('duration') or 0)})")
    _stage(con, jid, "probe", 0.05)

    # audio: one wav per range, with its VOD offset
    pieces = []
    for k, (a, b) in enumerate(ranges):
        sub = work / f"r{k}"
        sub.mkdir(exist_ok=True)
        wav, meta = sub / "audio.wav", sub / "audio.json"
        if not (wav.exists() and meta.exists()):
            span = "" if a is None and b is None else f" {fmt_ts(a or 0)}-{fmt_ts(b) if b else 'end'}"
            log(f"downloading audio{span}...")
            raw, off = download.download_audio(url, sub, a, b, info)
            audio.to_wav(raw, wav)
            raw.unlink(missing_ok=True)
            np.save(sub / "loud.npy", audio.loudness_per_second(wav))
            meta.write_text(json.dumps({"offset": float(off)}))
        pieces.append((wav, json.loads(meta.read_text())["offset"], np.load(sub / "loud.npy")))
    media_s = sum(len(l) for _, _, l in pieces)
    if not _done(job, "audio"):
        dbm.add_cost(con, jid, "media_seconds", media_s)
    _stage(con, jid, "audio", 0.25)

    msgs = []
    chat_p = work / "chat.json"
    if use_chat and "twitch.tv/videos/" in url:
        if not chat_p.exists():
            from .. import tdl
            log("downloading chat replay...")
            try:
                chat_p.write_text(json.dumps(tdl.download_chat(url, ranges, work, log)))
            except Exception as e:
                log(f"chat unavailable ({e}); audio only")
                chat_p.write_text("[]")
        msgs = json.loads(chat_p.read_text())
    _stage(con, jid, "chat", 0.35)

    # detect with jobo's scorer, but keep more candidates than clips wanted
    from ..chat import chat_series
    total = max(int(round(o)) + len(l) for _, o, l in pieces)
    total = max(total, int(info.get("duration") or 0) + 1)
    score = np.full(total, -np.inf)
    parts = {}
    for _, off_x, loud in pieces:
        off = int(round(off_x))
        ca = chat_series([{"t": m["t"] - off, "msg": m["msg"]} for m in msgs], len(loud)) \
            if msgs else None
        sc, pa = detect.build_score(loud, ca)
        score[off:off + len(sc)] = sc
        for k, v in pa.items():
            parts.setdefault(k, np.zeros(total))[off:off + len(v)] = v
    moments = detect.pick_moments(score, parts, top_k=count * 2, min_gap=60, pre=10, post=4,
                                  min_len=12, max_len=22)
    for m in moments:  # tighten on the speech envelope, like jobo's default
        wav, off = next(((w, o) for w, o, l in pieces if o <= m.payoff < o + len(l)), (None, 0))
        if wav is None:
            continue
        try:
            env = audio.envelope(wav, m.payoff - 13 - off, m.payoff + 26 - off)
            r = detect.tighten_edges(env, m.payoff - 13, m.payoff, pre=10, post=3, min_len=12,
                                     max_len=22, hold=2.0)
            if r:
                m.start, m.end = r
        except Exception:
            pass
    con.execute("DELETE FROM events WHERE job_id=?", (jid,))
    for m in moments:
        con.execute("INSERT INTO events(job_id, t, kind, strength, detail) VALUES (?,?,?,?,?)",
                    (jid, m.peak, m.source if m.source == "chat spike" else m.kind,
                     m.score, json.dumps({k: round(v, 2) for k, v in m.signals.items()
                                          if k in ("audio", "chat", "spike", "w_share",
                                                   "support_factor", "funny", "hype")})))
    con.commit()
    log(f"{len(moments)} candidate windows from audio+chat")
    _stage(con, jid, "detect", 0.45)

    # transcribe each window with context (cached per window)
    from ..transcribe import transcribe_window
    tr_p = work / "transcripts.json"
    tr = json.loads(tr_p.read_text()) if tr_p.exists() else {}
    t0 = time.time()
    for k, m in enumerate(moments):
        key = f"{int(m.start)}-{int(m.end)}"
        if key in tr:
            continue
        wav, off = next(((w, o) for w, o, l in pieces if o <= m.start < o + len(l)), (None, 0))
        if wav is None:
            tr[key] = []
            continue
        _, words = transcribe_window(wav, m.start - off, m.end - off, size=whisper,
                                     pad=(4.0, 2.0))
        tr[key] = [(s + off, e + off, t) for s, e, t in words]
        tr_p.write_text(json.dumps(tr))
        dbm.update_job(con, jid, progress=0.45 + 0.35 * (k + 1) / len(moments))
    dbm.add_cost(con, jid, "transcribe_cpu_seconds", time.time() - t0)
    _stage(con, jid, "transcribe", 0.8)

    # visual check on the strongest few (downloads ~0.3 MB per window at 160p)
    from .. import visual
    look_p = work / "look.json"
    looks = json.loads(look_p.read_text()) if look_p.exists() else {}
    ranked = sorted(moments, key=lambda m: m.score, reverse=True)[: look_top or count]
    for k, m in enumerate(ranked):
        key = f"{int(m.start)}-{int(m.end)}"
        if key not in looks:
            try:
                looks[key] = visual.check(url, None, info, m.start, m.end, work, k)
            except Exception as e:
                log(f"  visual check failed at {fmt_ts(m.start)}: {e}")
                looks[key] = None
            look_p.write_text(json.dumps(looks))
    _stage(con, jid, "look", 0.9)

    # already clipped? (official API only)
    clipped = _existing_clips(info, login, log)

    acc = con.execute("""SELECT c.name, c.priority, c.campaigns FROM creator_accounts a
                         JOIN creators c ON c.id=a.creator_id
                         WHERE a.platform='twitch' AND a.login=?""", (login,)).fetchone()
    creator, prio, camp = (acc["name"], acc["priority"], acc["campaigns"]) if acc else \
        (info.get("uploader") or login, 3, "")
    bonus = _learned_bonus(login)
    ids = []
    for m in moments:
        key = f"{int(m.start)}-{int(m.end)}"
        words = [tuple(w) for w in tr.get(key, [])]
        tf = scoring.text_features(words, m.start, m.end)
        sig = {k: round(float(v), 3) for k, v in m.signals.items()
               if isinstance(v, (int, float)) and k != "loud"}
        sig["jobo_score"] = round(m.score, 2)
        if m.payoff >= 0 and "audio" in parts:
            p0 = int(m.payoff)
            sig["react_z"] = round(float(np.max(parts["audio"][max(0, p0 - 2):p0 + 4])), 2)
        n_clipped = sum(1 for c in (clipped or []) if m.start - 30 <= c <= m.end + 30)
        total, breakdown, flags, conf = scoring.score(
            sig, tf, look=looks.get(key), priority=prio, already_clipped=n_clipped or None,
            payoff_at=(m.payoff - m.start) if m.payoff >= 0 else None,
            learned_bonus=bonus.get(_kind_group(m), 0.0))
        if clipped is None:
            flags.append("viewer clips not checked (needs Twitch API credentials)")
        cid, new = dbm.upsert_candidate(con, {
            "job_id": jid, "creator": creator, "platform": "twitch", "vod_id": vod,
            "source_url": f"{url}?t={int(m.start)//3600}h{int(m.start)%3600//60}m{int(m.start)%60}s",
            "start": round(m.start, 2), "end": round(m.end, 2), "payoff": round(m.payoff, 2),
            "category": scoring.category(tf, sig), "transcript": tf["text"],
            "signals": {**sig, **{k: v for k, v in tf.items() if k != "text"},
                        "look": looks.get(key), "detector": m.source},
            "flags": flags, "prescore": total, "confidence": conf, "breakdown": breakdown,
            "campaign": camp, "status": "awaiting_review"})
        ids.append((total, cid))
    _stage(con, jid, "score", 1.0)
    ids.sort(reverse=True)
    log(f"{len(ids)} candidates saved; best pre-score {ids[0][0] if ids else 0}")
    return [c for _, c in ids]


def _kind_group(m):
    from ..ratings import group
    return group(m.kind, m.source)


def _learned_bonus(login):
    """Per-kind bonus (rating points) from Mason's ratings.csv, jobo's existing learner."""
    try:
        from .. import ratings
        return ratings.learn(ratings.load(), login)
    except Exception:
        return {}


def _existing_clips(info, login, log):
    """VOD offsets (s) of viewer clips made from this VOD, or None when we can't check."""
    from .platforms import NotConfigured, TwitchHelix
    try:
        api = TwitchHelix()
    except NotConfigured:
        return None
    import datetime as dt
    try:
        uid = api.users([login])[login]["id"]
        ts = info.get("timestamp")
        start = dt.datetime.fromtimestamp(ts, dt.timezone.utc)
        end = start + dt.timedelta(seconds=int(info.get("duration") or 0) + 3600)
        offs = []
        clips = api.clips_between(uid, start.isoformat().replace("+00:00", "Z"),
                                  end.isoformat().replace("+00:00", "Z"))
        vid = str(info.get("id", "")).lstrip("v")
        for c in clips:
            if str(c.get("video_id")) == vid and c.get("vod_offset") is not None:
                offs.append(float(c["vod_offset"]))
        log(f"{len(clips)} viewer clips on this stream ({len(offs)} with a VOD offset)")
        return offs
    except Exception as e:
        log(f"viewer-clip check failed: {e}")
        return None
