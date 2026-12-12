"""SQLite store for the stream-intelligence pipeline.

SQLite instead of Postgres/Redis on purpose: one file, no server, fine for a handful of
creators and one machine. The schema keeps the brief's entities so moving to Postgres later
is a straight port. Migrations are ordered SQL scripts tracked with PRAGMA user_version."""
import datetime as dt
import json
import os
import sqlite3
from pathlib import Path

DEFAULT_PATH = Path(os.environ.get("JOBO_INTEL_DB", Path.home() / ".autoclipper" / "intel.db"))

STATUSES = ("detected", "analyzing", "awaiting_review", "approved", "rejected", "editing",
            "ready_to_publish", "published", "failed")

MIGRATIONS = [
    # 1: core entities
    """
    CREATE TABLE creators (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,          -- display name, e.g. "Jason"
        priority INTEGER NOT NULL DEFAULT 2, -- 1 = check first
        campaigns TEXT NOT NULL DEFAULT '',  -- free text: which campaigns this feeds
        notes TEXT NOT NULL DEFAULT '',
        active INTEGER NOT NULL DEFAULT 1
    );
    CREATE TABLE creator_accounts (
        id INTEGER PRIMARY KEY,
        creator_id INTEGER NOT NULL REFERENCES creators(id),
        platform TEXT NOT NULL CHECK (platform IN ('twitch','kick','youtube')),
        login TEXT NOT NULL,                -- twitch login / kick slug / youtube channel id
        platform_user_id TEXT,
        capture_basis TEXT NOT NULL DEFAULT 'none',  -- why we may process media: campaign | permission | none
        UNIQUE (platform, login)
    );
    CREATE TABLE streams (
        id INTEGER PRIMARY KEY,
        account_id INTEGER NOT NULL REFERENCES creator_accounts(id),
        platform_stream_id TEXT,
        vod_id TEXT,
        title TEXT, category TEXT,
        started_at TEXT, ended_at TEXT,
        is_live INTEGER NOT NULL DEFAULT 0,
        peak_viewers INTEGER,
        last_seen TEXT NOT NULL,
        UNIQUE (account_id, started_at)
    );
    CREATE TABLE processing_jobs (
        id INTEGER PRIMARY KEY,
        kind TEXT NOT NULL,                 -- vod_scan | live_watch
        source TEXT NOT NULL,               -- VOD url / channel
        stream_id INTEGER REFERENCES streams(id),
        state TEXT NOT NULL DEFAULT 'queued',  -- queued | running | done | failed
        stage TEXT NOT NULL DEFAULT '',     -- last finished stage (resume point)
        progress REAL NOT NULL DEFAULT 0,
        workdir TEXT,
        error TEXT,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
        UNIQUE (kind, source)
    );
    CREATE TABLE events (
        id INTEGER PRIMARY KEY,
        job_id INTEGER REFERENCES processing_jobs(id),
        t REAL NOT NULL,                    -- seconds into the VOD / live capture
        kind TEXT NOT NULL,                 -- loud | chat_spike | emote | keyword | laugh ...
        strength REAL NOT NULL,
        detail TEXT NOT NULL DEFAULT ''
    );
    CREATE TABLE clip_candidates (
        id INTEGER PRIMARY KEY,
        uid TEXT NOT NULL UNIQUE,           -- platform:vod:start, stable across re-runs
        job_id INTEGER REFERENCES processing_jobs(id),
        creator TEXT NOT NULL, platform TEXT NOT NULL,
        vod_id TEXT, source_url TEXT,
        start REAL NOT NULL, end REAL NOT NULL, payoff REAL,
        category TEXT NOT NULL DEFAULT '',  -- humor | hype | surprise | conflict | story ...
        transcript TEXT NOT NULL DEFAULT '',
        signals TEXT NOT NULL DEFAULT '{}', -- JSON of detection signals
        flags TEXT NOT NULL DEFAULT '[]',   -- JSON list of review flags / penalties
        prescore REAL NOT NULL DEFAULT 0,   -- heuristic 0-100 (rubric), before Claude
        confidence REAL NOT NULL DEFAULT 0, -- 0-1, how sure the heuristic is
        hook TEXT NOT NULL DEFAULT '',
        title TEXT NOT NULL DEFAULT '',
        reason TEXT NOT NULL DEFAULT '',
        campaign TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'detected',
        frames TEXT NOT NULL DEFAULT '[]',  -- JSON list of frame image paths
        evidence_path TEXT,
        clip_file TEXT,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL
    );
    CREATE INDEX cand_status ON clip_candidates(status);
    CREATE TABLE candidate_scores (
        id INTEGER PRIMARY KEY,
        candidate_id INTEGER NOT NULL REFERENCES clip_candidates(id),
        scorer TEXT NOT NULL,               -- heuristic | claude:<model> | mason
        total REAL NOT NULL,
        breakdown TEXT NOT NULL DEFAULT '{}',
        confidence REAL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE review_actions (
        id INTEGER PRIMARY KEY,
        candidate_id INTEGER NOT NULL REFERENCES clip_candidates(id),
        action TEXT NOT NULL,               -- approve | reject | rate | note
        rating REAL, reason TEXT NOT NULL DEFAULT '',
        reviewer TEXT NOT NULL DEFAULT 'mason',
        created_at TEXT NOT NULL
    );
    CREATE TABLE published_clips (
        id INTEGER PRIMARY KEY,
        candidate_id INTEGER REFERENCES clip_candidates(id),
        platform TEXT NOT NULL,             -- tiktok | instagram | youtube
        account TEXT, url TEXT, posted_at TEXT,
        campaign TEXT,
        views INTEGER, likes INTEGER, avg_watch_s REAL, ret_3s REAL,
        revenue_usd REAL, edit_minutes REAL,
        pulled_at TEXT
    );
    CREATE TABLE model_runs (
        id INTEGER PRIMARY KEY,
        candidate_id INTEGER REFERENCES clip_candidates(id),
        model TEXT NOT NULL, input_tokens INTEGER, output_tokens INTEGER,
        cost_usd REAL, ok INTEGER NOT NULL, error TEXT,
        created_at TEXT NOT NULL
    );
    CREATE TABLE cost_records (
        id INTEGER PRIMARY KEY,
        job_id INTEGER REFERENCES processing_jobs(id),
        item TEXT NOT NULL,                 -- cpu_seconds | media_seconds | claude_usd ...
        amount REAL NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
]


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def connect(path=None) -> sqlite3.Connection:
    path = Path(path or DEFAULT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    migrate(con)
    return con


def migrate(con):
    v = con.execute("PRAGMA user_version").fetchone()[0]
    for k, sql in enumerate(MIGRATIONS[v:], start=v + 1):
        con.executescript(sql)
        con.execute(f"PRAGMA user_version = {k}")
    con.commit()


# --- creators / watchlist ---------------------------------------------------------------

def upsert_creator(con, name, priority=2, campaigns="", notes="", accounts=()):
    con.execute("""INSERT INTO creators(name, priority, campaigns, notes) VALUES (?,?,?,?)
                   ON CONFLICT(name) DO UPDATE SET priority=excluded.priority,
                   campaigns=excluded.campaigns, notes=excluded.notes""",
                (name, priority, campaigns, notes))
    cid = con.execute("SELECT id FROM creators WHERE name=?", (name,)).fetchone()[0]
    for acc in accounts:
        con.execute("""INSERT INTO creator_accounts(creator_id, platform, login, capture_basis)
                       VALUES (?,?,?,?) ON CONFLICT(platform, login) DO UPDATE SET
                       creator_id=excluded.creator_id, capture_basis=excluded.capture_basis""",
                    (cid, acc["platform"], acc["login"].lower(), acc.get("capture_basis", "none")))
    con.commit()
    return cid


def watchlist(con, platform=None):
    q = """SELECT c.name, c.priority, c.campaigns, a.id AS account_id, a.platform, a.login,
                  a.platform_user_id, a.capture_basis
           FROM creators c JOIN creator_accounts a ON a.creator_id = c.id
           WHERE c.active = 1""" + (" AND a.platform = ?" if platform else "") + \
        " ORDER BY c.priority, c.name"
    return con.execute(q, (platform,) if platform else ()).fetchall()


def record_stream(con, account_id, *, started_at, is_live, title="", category="",
                  platform_stream_id=None, vod_id=None, viewers=None, ended_at=None):
    con.execute("""INSERT INTO streams(account_id, platform_stream_id, vod_id, title, category,
                       started_at, ended_at, is_live, peak_viewers, last_seen)
                   VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(account_id, started_at) DO UPDATE SET
                       is_live=excluded.is_live, title=excluded.title,
                       category=excluded.category,
                       vod_id=COALESCE(excluded.vod_id, streams.vod_id),
                       platform_stream_id=COALESCE(excluded.platform_stream_id, streams.platform_stream_id),
                       ended_at=COALESCE(excluded.ended_at, streams.ended_at),
                       peak_viewers=MAX(COALESCE(streams.peak_viewers,0), COALESCE(excluded.peak_viewers,0)),
                       last_seen=excluded.last_seen""",
                (account_id, platform_stream_id, vod_id, title, category, started_at, ended_at,
                 int(bool(is_live)), viewers, now()))
    # any older stream of this account still marked live has ended
    if is_live:
        con.execute("""UPDATE streams SET is_live=0, ended_at=COALESCE(ended_at, ?)
                       WHERE account_id=? AND is_live=1 AND started_at<>?""",
                    (now(), account_id, started_at))
    con.commit()


def mark_offline(con, account_id):
    con.execute("UPDATE streams SET is_live=0, ended_at=COALESCE(ended_at, ?) "
                "WHERE account_id=? AND is_live=1", (now(), account_id))
    con.commit()


# --- jobs ---------------------------------------------------------------------------------

def get_or_create_job(con, kind, source, workdir=None):
    row = con.execute("SELECT * FROM processing_jobs WHERE kind=? AND source=?",
                      (kind, source)).fetchone()
    if row:
        return row
    con.execute("""INSERT INTO processing_jobs(kind, source, workdir, created_at, updated_at)
                   VALUES (?,?,?,?,?)""", (kind, source, str(workdir) if workdir else None,
                                            now(), now()))
    con.commit()
    return con.execute("SELECT * FROM processing_jobs WHERE kind=? AND source=?",
                       (kind, source)).fetchone()


def update_job(con, job_id, **kw):
    kw["updated_at"] = now()
    cols = ", ".join(f"{k}=?" for k in kw)
    con.execute(f"UPDATE processing_jobs SET {cols} WHERE id=?", (*kw.values(), job_id))
    con.commit()


def add_cost(con, job_id, item, amount):
    con.execute("INSERT INTO cost_records(job_id, item, amount, created_at) VALUES (?,?,?,?)",
                (job_id, item, float(amount), now()))
    con.commit()


# --- candidates -----------------------------------------------------------------------------

def candidate_uid(platform, vod_id, start):
    return f"{platform}:{vod_id or 'live'}:{int(round(start))}"


def find_overlap(con, platform, vod_id, start, end, min_overlap=0.4):
    """An existing candidate on the same VOD that overlaps [start, end] by min_overlap of
    the shorter window (so re-runs and live+VOD passes don't make duplicates)."""
    for r in con.execute("SELECT * FROM clip_candidates WHERE platform=? AND vod_id IS ?",
                         (platform, vod_id)):
        ov = min(end, r["end"]) - max(start, r["start"])
        if ov > 0 and ov >= min_overlap * min(end - start, r["end"] - r["start"]):
            return r
    return None


def upsert_candidate(con, c: dict):
    """Insert a candidate, or refresh the detection fields of the overlapping one. Never
    touches review status or Claude's fields on an existing row. Returns (id, created)."""
    old = find_overlap(con, c["platform"], c.get("vod_id"), c["start"], c["end"])
    js = {k: json.dumps(c.get(k, d)) for k, d in (("signals", {}), ("flags", []), ("frames", []))}
    if old:
        same_job = c.get("job_id") is not None and c.get("job_id") == old["job_id"]
        if same_job or c.get("prescore", 0) >= old["prescore"]:  # re-score or better pass
            con.execute("""UPDATE clip_candidates SET start=?, end=?, payoff=?, transcript=?,
                           signals=?, flags=?, prescore=?, confidence=?, category=?,
                           updated_at=? WHERE id=?""",
                        (c["start"], c["end"], c.get("payoff"), c.get("transcript", ""),
                         js["signals"], js["flags"], c.get("prescore", 0),
                         c.get("confidence", 0), c.get("category", ""), now(), old["id"]))
            con.execute("""INSERT INTO candidate_scores(candidate_id, scorer, total, breakdown,
                           confidence, created_at) VALUES (?,?,?,?,?,?)""",
                        (old["id"], "heuristic", c.get("prescore", 0),
                         json.dumps(c.get("breakdown", {})), c.get("confidence", 0), now()))
            con.commit()
        return old["id"], False
    uid = candidate_uid(c["platform"], c.get("vod_id"), c["start"])
    con.execute("""INSERT INTO clip_candidates(uid, job_id, creator, platform, vod_id, source_url,
                       start, end, payoff, category, transcript, signals, flags, prescore,
                       confidence, hook, title, reason, campaign, status, frames,
                       created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (uid, c.get("job_id"), c["creator"], c["platform"], c.get("vod_id"),
                 c.get("source_url"), c["start"], c["end"], c.get("payoff"),
                 c.get("category", ""), c.get("transcript", ""), js["signals"], js["flags"],
                 c.get("prescore", 0), c.get("confidence", 0), c.get("hook", ""),
                 c.get("title", ""), c.get("reason", ""), c.get("campaign", ""),
                 c.get("status", "detected"), js["frames"], now(), now()))
    cid = con.execute("SELECT last_insert_rowid()").fetchone()[0]
    con.execute("""INSERT INTO candidate_scores(candidate_id, scorer, total, breakdown,
                   confidence, created_at) VALUES (?,?,?,?,?,?)""",
                (cid, "heuristic", c.get("prescore", 0), json.dumps(c.get("breakdown", {})),
                 c.get("confidence", 0), now()))
    con.commit()
    return cid, True


def set_status(con, cand_id, status):
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}; one of {', '.join(STATUSES)}")
    con.execute("UPDATE clip_candidates SET status=?, updated_at=? WHERE id=?",
                (status, now(), cand_id))
    con.commit()


def review(con, cand_id, action, rating=None, reason="", reviewer="mason"):
    con.execute("""INSERT INTO review_actions(candidate_id, action, rating, reason, reviewer,
                   created_at) VALUES (?,?,?,?,?,?)""",
                (cand_id, action, rating, reason, reviewer, now()))
    if action in ("approve", "reject"):
        set_status(con, cand_id, "approved" if action == "approve" else "rejected")
    if rating is not None:
        con.execute("""INSERT INTO candidate_scores(candidate_id, scorer, total, confidence,
                       created_at) VALUES (?,?,?,?,?)""",
                    (cand_id, reviewer, float(rating) * 10, 1.0, now()))
    con.commit()


def candidates(con, status=None, limit=200):
    q = "SELECT * FROM clip_candidates" + (" WHERE status=?" if status else "") + \
        " ORDER BY prescore DESC LIMIT ?"
    return con.execute(q, ((status, limit) if status else (limit,))).fetchall()
