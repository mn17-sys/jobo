"""Live pass: watch one live stream's audio, keep a rolling buffer, and when something
spikes, save the window around it (with lead-up) as a candidate.

Only for creators whose capture_basis allows it (an active campaign asking for clips).
Twitch has no official live-media API: like jobo's VOD path, this reads the public HLS
playlist that the web player uses (via yt-dlp). See the research notes for what that means
for Twitch's terms. Nothing is kept beyond the buffer except the saved event windows.

Design:
  - LiveBuffer keeps the last `buffer_s` seconds of segments (default 150 s) in memory,
    each with its wall-clock time (EXT-X-PROGRAM-DATE-TIME), so an event can be saved
    with `pre` seconds of lead-up even though it was detected after it happened.
  - Detection is cheap and local: per-second loudness from the audio, scored against the
    last few minutes (robust z). Transcription only runs on saved windows.
  - When the playlist stops (stream ended / network), it retries with backoff and stops
    after `max_gap_s` without new segments."""
import collections
import datetime as dt
import json
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np

from ..util import fmt_ts, robust_z, smooth
from . import db as dbm
from . import scoring

SR = 16000


class LiveBuffer:
    """Rolling window of HLS segments: [(seq, wall_start, dur, bytes)]."""

    def __init__(self, buffer_s=150.0):
        self.buffer_s = buffer_s
        self.segs = collections.deque()
        self.last_seq = -1
        self.init = None  # fMP4 init segment, if the playlist has one

    def add(self, seq, wall, dur, data):
        if seq <= self.last_seq:
            return False
        self.segs.append((seq, wall, dur, data))
        self.last_seq = seq
        while self.segs and self.segs[-1][1] + self.segs[-1][2] - self.segs[0][1] > self.buffer_s:
            self.segs.popleft()
        return True

    def span(self):
        if not self.segs:
            return None, None
        return self.segs[0][1], self.segs[-1][1] + self.segs[-1][2]

    def window(self, t0, t1):
        """Bytes of the segments overlapping wall-clock [t0, t1], and the wall time they start."""
        pick = [s for s in self.segs if s[1] + s[2] > t0 and s[1] < t1]
        if not pick:
            return b"", None
        return (self.init or b"") + b"".join(s[3] for s in pick), pick[0][1]


def parse_media_playlist(text, base):
    """[(seq, wall_epoch, dur, url)], init_url. Wall time from EXT-X-PROGRAM-DATE-TIME,
    carried forward by segment durations when a segment has none."""
    seq0, out, wall, dur, init, k = 0, [], None, None, None, 0
    for ln in text.splitlines():
        ln = ln.strip()
        if ln.startswith("#EXT-X-MEDIA-SEQUENCE:"):
            seq0 = int(ln.split(":")[1])
        elif ln.startswith("#EXT-X-MAP:"):
            m = re.search(r'URI="([^"]+)"', ln)
            init = urllib.parse.urljoin(base, m[1]) if m else None
        elif ln.startswith("#EXT-X-PROGRAM-DATE-TIME:"):
            wall = dt.datetime.fromisoformat(ln.split(":", 1)[1].replace("Z", "+00:00")).timestamp()
        elif ln.startswith("#EXTINF:"):
            dur = float(ln[8:].split(",")[0])
        elif ln and not ln.startswith("#") and dur is not None:
            if wall is None:
                wall = out[-1][1] + out[-1][2] if out else time.time()
            out.append((seq0 + k, wall, dur, urllib.parse.urljoin(base, ln)))
            k += 1
            wall, dur = wall + dur, None
    return out, init


def loudness(data: bytes):
    """Per-second loudness (dB) of a media chunk, via ffmpeg -> 16 kHz mono PCM."""
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-vn", "-ac", "1",
                          "-ar", str(SR), "-f", "s16le", "pipe:1"], input=data,
                         capture_output=True).stdout
    a = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    n = len(a) // SR
    if n == 0:
        return np.zeros(0)
    sub = a[: n * SR].reshape(n, 4, SR // 4)
    return 20 * np.log10(np.sqrt(np.mean(sub ** 2, axis=2)).max(axis=1) + 1e-6)


class Detector:
    """Loudness spike detector over a rolling history (seconds).

    Fires when the 3-second loudness rises above the `pct` percentile of the last few
    minutes by `margin_db`. Percentile, not z-score: stream audio is heavily compressed
    (on Jason's 12/6 VOD the robust z of loudness never passed 1.4, even at the Thor's
    hammer win), so a fixed z threshold either never fires or fires constantly."""

    def __init__(self, history_s=240, pct=95.0, margin_db=0.0, cooldown_s=45, warmup_s=60):
        self.hist = collections.deque(maxlen=history_s)
        self.pct, self.margin, self.cooldown, self.warmup = pct, margin_db, cooldown_s, warmup_s
        self.last_fire = -1e9

    def push(self, wall0, db_per_s):
        """Feed per-second loudness starting at wall time wall0; returns [(wall, excess_db)]."""
        fired = []
        for k, v in enumerate(db_per_s):
            self.hist.append(float(v))
            if len(self.hist) < self.warmup:
                continue
            x = np.asarray(self.hist)
            now3 = float(np.mean(x[-3:]))
            ref = float(np.percentile(x[:-3], self.pct))
            t = wall0 + k
            if now3 >= ref + self.margin and t - self.last_fire >= self.cooldown:
                self.last_fire = t
                fired.append((t, now3 - ref))
        return fired


class ChatTap:
    """Read-only live chat over Twitch's IRC interface (anonymous "justinfan" login, which
    Twitch documents for reading chat). Runs in a thread; `rate(t0, t1)` counts messages.
    Untested in the cloud sandbox: irc.chat.twitch.tv is not on its network allowlist."""

    def __init__(self, login, host="irc.chat.twitch.tv", port=6697):
        import threading
        self.login, self.host, self.port = login.lower(), host, port
        self.times, self.msgs, self.ok, self.error = collections.deque(maxlen=50000), \
            collections.deque(maxlen=2000), False, None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        import random
        import socket
        import ssl
        while not self._stop.is_set():
            try:
                raw = socket.create_connection((self.host, self.port), timeout=30)
                s = ssl.create_default_context().wrap_socket(raw, server_hostname=self.host)
                s.sendall(f"NICK justinfan{random.randint(10000, 99999)}\r\n"
                          f"JOIN #{self.login}\r\n".encode())
                self.ok, buf = True, b""
                while not self._stop.is_set():
                    data = s.recv(65536)
                    if not data:
                        break
                    buf += data
                    *lines, buf = buf.split(b"\r\n")
                    for ln in lines:
                        line = ln.decode("utf-8", "replace")
                        if line.startswith("PING"):
                            s.sendall(b"PONG :tmi.twitch.tv\r\n")
                        elif " PRIVMSG #" in line:
                            self.times.append(time.time())
                            self.msgs.append((time.time(), line.split(" :", 1)[-1]))
            except Exception as e:
                self.ok, self.error = False, str(e)
                time.sleep(5)

    def per_second(self, t0, n):
        out = np.zeros(n)
        for t in list(self.times):
            k = int(t - t0)
            if 0 <= k < n:
                out[k] += 1
        return out

    def stop(self):
        self._stop.set()


def live_playlist(login, quality="480p"):
    """The live HLS media playlist URL (public player playlist, via yt-dlp)."""
    fmt = f"best[height<={quality.rstrip('p')}]/worst" if quality != "audio_only" else "audio_only/worst"
    res = subprocess.run([sys.executable, "-m", "yt_dlp", "--no-warnings", "-g", "-f", fmt,
                          f"https://www.twitch.tv/{login}"], capture_output=True, text=True,
                         timeout=60)
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"{login} is not live (or the playlist is unavailable): "
                           f"{res.stderr.strip()[-200:]}")
    return res.stdout.strip().splitlines()[0]


def _get(url, timeout=15):
    from ..hls import _get as get
    return get(url)


def watch(login, *, con=None, minutes=30, buffer_s=150, pre=40, post=20, pct=95.0,
          quality="480p", out_root=None, whisper="small", max_events=20, max_gap_s=90,
          log=print, transcribe=True, replay=None, replay_from=0.0):
    """Monitor `login` for `minutes`, saving event windows as candidates. Returns ids.
    replay=<VOD url>: feed that VOD's segments through the same buffer/detector as if live
    (from `replay_from` s, as fast as they download). Tests the live path end to end on a
    finished stream, e.g. where live playlist hosts are blocked."""
    con = con or dbm.connect()
    acc = con.execute("""SELECT a.*, c.name, c.priority, c.campaigns FROM creator_accounts a
                         JOIN creators c ON c.id=a.creator_id
                         WHERE a.platform='twitch' AND a.login=?""", (login.lower(),)).fetchone()
    if acc is None or acc["capture_basis"] == "none":
        raise PermissionError(f"{login} is not on the watchlist with a capture basis "
                              "(capture_basis 'campaign' or 'permission'); refusing to capture")
    started = time.strftime("%Y%m%d-%H%M%S")
    out = Path(out_root or Path.home() / ".autoclipper" / "live") / f"{login}_{started}"
    out.mkdir(parents=True, exist_ok=True)
    job = dbm.get_or_create_job(con, "live_watch", f"twitch:{login}:{started}", out)
    dbm.update_job(con, job["id"], state="running")
    st = {"buf": LiveBuffer(buffer_s), "det": Detector(pct=pct), "pending": [], "ids": []}
    stream_start = None
    cpu0 = time.process_time()
    log(f"watching {login} ({'replay of ' + replay if replay else quality}, buffer "
        f"{buffer_s:.0f} s, pre {pre:.0f} s / post {post:.0f} s)")
    try:
        if replay:
            stream_start = _replay(replay, replay_from, minutes, st, con, job, acc, pre, post,
                                   out, whisper, transcribe, max_events, log)
        else:
            stream_start = _live_loop(login, quality, minutes, max_gap_s, st, con, job, acc,
                                      pre, post, out, whisper, transcribe, max_events, log)
    finally:
        dbm.add_cost(con, job["id"], "cpu_seconds", time.process_time() - cpu0)
        dbm.update_job(con, job["id"], state="done", progress=1.0)
    log(f"done: {len(st['ids'])} live candidates")
    return st["ids"]


def _feed(st, seq, wall, dur, data, con, job, acc, pre, post, out, stream_start, whisper,
          transcribe, log):
    buf = st["buf"]
    if not buf.add(seq, wall, dur, data):
        return
    for t, z in st["det"].push(wall, loudness((buf.init or b"") + data)):
        log(f"  event at {_clock(t, stream_start)} (+{z:.1f} dB over the recent loud level)")
        st["pending"].append((t, z))
    _, buf_end = buf.span()
    for ev in [p for p in st["pending"] if buf_end >= p[0] + post]:
        st["pending"].remove(ev)
        cid = _save_event(con, job["id"], acc, buf, ev, pre, post, out, stream_start, whisper,
                          transcribe, log)
        if cid:
            st["ids"].append(cid)


def _clock(t, stream_start):
    return fmt_ts(t - stream_start) + " into the stream" if stream_start else \
        time.strftime("%H:%M:%S", time.localtime(t))


def _live_loop(login, quality, minutes, max_gap_s, st, con, job, acc, pre, post, out, whisper,
               transcribe, max_events, log):
    pl = live_playlist(login, quality)
    stream_start = None
    try:
        from .platforms import twitch
        api, kind = twitch()
        info = api.live([login]).get(login, {})
        if kind == "helix" and info.get("user_id"):  # the live stream's archive VOD
            for v in api.recent_vods(info["user_id"], 3):
                if str(v.get("stream_id")) == str(info.get("stream_id")):
                    st_vod["id"] = v["vod_id"]
        if info.get("started_at"):
            stream_start = dt.datetime.fromisoformat(info["started_at"].replace("Z", "+00:00")).timestamp()
    except Exception:
        pass
    buf, t_end, last_new = st["buf"], time.time() + minutes * 60, time.time()
    chat = ChatTap(login)
    st["chat"], chat_det, chat_t = chat, Detector(pct=98.0, margin_db=0.0, cooldown_s=45), time.time()
    while time.time() < t_end and len(st["ids"]) < max_events:
        # chat bursts: messages per second (6 s chat delay -> moment happened earlier)
        now_s = int(time.time())
        if now_s > chat_t + 1:
            rate = chat.per_second(chat_t, now_s - int(chat_t))
            for t, x in chat_det.push(int(chat_t), rate):  # detector averages 3 s itself
                log(f"  chat burst at {_clock(t - 6, stream_start)}")
                st["pending"].append((t - 6, x))
            chat_t = now_s
        try:
            text = _get(pl).decode("utf-8", "replace")
        except Exception as e:
            if time.time() - last_new > max_gap_s:
                log(f"playlist gone for {max_gap_s} s ({e}); stopping")
                break
            time.sleep(5)
            try:
                pl = live_playlist(login, quality)  # tokens expire: re-resolve
            except Exception:
                pass
            continue
        segs, init = parse_media_playlist(text, pl)
        if init and buf.init is None:
            buf.init = _get(init)
        new = [s for s in segs if s[0] > buf.last_seq]
        for seq, wall, dur, u in new:
            try:
                data = _get(u)
            except Exception:
                continue
            last_new = time.time()
            _feed(st, seq, wall, dur, data, con, job, acc, pre, post, out, stream_start,
                  whisper, transcribe, log)
        if not new and time.time() - last_new > max_gap_s:
            log("no new segments; stream probably ended")
            break
        time.sleep(2.0)
    chat.stop()
    return stream_start


def _replay(url, start, minutes, st, con, job, acc, pre, post, out, whisper, transcribe,
            max_events, log):
    from .. import download, hls
    info = download.probe(url)
    st_vod["id"] = str(info.get("id", "")).lstrip("v") or None
    fmt = hls.pick_format(info, audio_only=False, max_height=160)
    segs, init = hls._playlist(fmt["url"])
    if init:
        st["buf"].init = _get(init)
    t0 = 1_000_000_000.0  # fake wall clock: stream "started" here, so offsets = VOD time
    pick = [s for s in segs if start <= s[0] < start + minutes * 60]
    for k, (s0, dur, u) in enumerate(pick):
        if len(st["ids"]) >= max_events:
            break
        _feed(st, k, t0 + s0, dur, _get(u), con, job, acc, pre, post, out, t0, whisper,
              transcribe, log)
    return t0


st_vod = {}  # {"id": vod id of the stream being watched}, set by the loops


def _save_event(con, jid, acc, buf, ev, pre, post, out, stream_start, whisper, transcribe, log):
    t, z = ev
    data, w0 = buf.window(t - pre, t + post)
    if not data:
        return None
    f = out / f"event_{int(t)}.ts"
    f.write_bytes(data)
    # VOD-clock offsets, when we know when the stream started (the VOD starts with it)
    vod_t = (t - stream_start) if stream_start else None
    a = max(0.0, t - pre - w0)
    words, text = [], ""
    if transcribe:
        from ..audio import to_wav
        from ..transcribe import transcribe_window
        wav = to_wav(f, out / f"event_{int(t)}.wav")
        _, words = transcribe_window(wav, a, a + pre + post, size=whisper, pad=(0.0, 0.0))
    tf = scoring.text_features(words, a, a + pre + post)
    sig = {"react_z": min(6.0, 2.0 * z), "excess_db": round(z, 2), "live": True}
    total, breakdown, flags, conf = scoring.score(sig, tf, priority=acc["priority"],
                                                  payoff_at=pre)
    flags.append("live: chat signal not used (Twitch chat needs IRC/EventSub access)")
    start = vod_t - pre if vod_t is not None else a
    cid, _ = dbm.upsert_candidate(con, {
        "job_id": jid, "creator": acc["name"], "platform": "twitch",
        # the VOD id when known, so the later VOD pass merges with (not duplicates) this
        "vod_id": st_vod.get("id") or f"live:{acc['login']}:{int(stream_start or 0)}",
        "source_url": str(f), "start": round(start, 1), "end": round(start + pre + post, 1),
        "payoff": round(start + pre, 1), "category": scoring.category(tf, sig),
        "transcript": tf["text"],
        "signals": {**sig, **{k: v for k, v in tf.items() if k != "text"},
                    "wall_time": t, "vod_offset": vod_t, "file_offset": a},
        "flags": flags, "prescore": total, "confidence": conf, "breakdown": breakdown,
        "campaign": acc["campaigns"], "status": "awaiting_review"})
    log(f"  saved candidate {cid} ({fmt_ts(start)} on the VOD clock, pre-score {total})")
    return cid
