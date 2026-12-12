"""Static HTML/Markdown views: review queue, dashboard, daily report. Static files on
purpose: no server to secure or keep running; open them locally or attach them in chat."""
import datetime as dt
import html
import json
import os
from pathlib import Path

from ..util import fmt_ts
from . import db as dbm
from . import scoring

CSS = """body{font:14px/1.45 system-ui,sans-serif;margin:24px;max-width:1100px;color:#1d1d1f}
h1{font-size:22px}h2{font-size:17px;margin-top:28px}table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid #e3e3e3;padding:6px 8px;text-align:left;vertical-align:top}
.c{border:1px solid #ddd;border-radius:10px;padding:12px 14px;margin:12px 0}
.s{font-weight:600;font-size:18px}.flag{color:#a4441c}.muted{color:#777}
img{height:150px;margin-right:6px;border-radius:6px}code{background:#f4f4f4;padding:1px 4px}
.live{color:#c00;font-weight:600}"""


def _e(x):
    return html.escape(str(x if x is not None else ""))


def _rel(path, base):
    try:
        return os.path.relpath(path, base)
    except ValueError:
        return path


def review_page(con, out: Path, limit=40):
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = dbm.candidates(con, "awaiting_review", limit)
    cards = []
    for c in rows:
        flags = json.loads(c["flags"])
        sig = json.loads(c["signals"])
        verdict = con.execute("""SELECT breakdown, total FROM candidate_scores WHERE
                                 candidate_id=? AND scorer LIKE 'claude%' ORDER BY id DESC
                                 LIMIT 1""", (c["id"],)).fetchone()
        v = json.loads(verdict["breakdown"]) if verdict else None
        imgs = "".join(f'<img src="{_e(_rel(f, out.parent))}">' for f in json.loads(c["frames"]))
        cards.append(f"""<div class="c"><div class="s">#{c['id']} {_e(c['creator'])} ·
 {fmt_ts(c['start'])}-{fmt_ts(c['end'])} · pre-score {c['prescore']:.0f}
 <span class="muted">(confidence {c['confidence']:.2f}, {_e(c['category'])})</span></div>
 {f"<p><b>{_e(v['title'])}</b> — hook: “{_e(v['hook'])}” · Claude {v['viral_potential']}/10 ({v['decision']})<br>{_e(v['what_happened'])}</p>" if v else ""}
 <p>“{_e(c['transcript'][:600]) or '<i>no speech</i>'}”</p>
 {''.join(f'<div class="flag">⚑ {_e(f)}</div>' for f in flags)}
 <p class="muted">audio z {sig.get('audio', 0):.1f} · chat z {sig.get('chat', 0):.1f} ·
 speech {sig.get('speech_share', 0):.0%} · {_e(c['campaign'])}</p>
 <p>{imgs}</p>
 <p><a href="{_e(c['source_url'])}">watch</a> ·
 <code>python -m autoclipper intel approve {c['id']} --rating 8</code> ·
 <code>python -m autoclipper intel reject {c['id']} --reason "..."</code></p></div>""")
    out.write_text(f"""<!doctype html><meta charset="utf-8"><title>Review queue</title>
<style>{CSS}</style><h1>Review queue ({len(rows)})</h1>
<p class="muted">Best pre-score first. Pre-score is a heuristic, not a prediction; flags are
your own rules. Generated {dt.datetime.now():%Y-%m-%d %H:%M}.</p>{''.join(cards) or '<p>Nothing waiting.</p>'}""")
    return out


def dashboard(con, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    wl = con.execute("""SELECT c.name, c.priority, a.platform, a.login, a.capture_basis,
        (SELECT is_live FROM streams s WHERE s.account_id=a.id ORDER BY last_seen DESC LIMIT 1) live,
        (SELECT title FROM streams s WHERE s.account_id=a.id ORDER BY last_seen DESC LIMIT 1) title,
        (SELECT category FROM streams s WHERE s.account_id=a.id ORDER BY last_seen DESC LIMIT 1) cat,
        (SELECT last_seen FROM streams s WHERE s.account_id=a.id ORDER BY last_seen DESC LIMIT 1) seen
        FROM creators c JOIN creator_accounts a ON a.creator_id=c.id WHERE c.active=1
        ORDER BY c.priority, c.name""").fetchall()
    jobs = con.execute("SELECT * FROM processing_jobs ORDER BY updated_at DESC LIMIT 15").fetchall()
    counts = dict(con.execute("SELECT status, COUNT(*) FROM clip_candidates GROUP BY status").fetchall())
    costs = con.execute("SELECT item, ROUND(SUM(amount),1) FROM cost_records GROUP BY item").fetchall()
    usd = con.execute("SELECT COALESCE(SUM(cost_usd),0) FROM model_runs").fetchone()[0]
    recent = con.execute("""SELECT id, creator, start, prescore, status, category FROM
                            clip_candidates ORDER BY created_at DESC LIMIT 12""").fetchall()
    tr = lambda cells: "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    wl_rows = "".join(tr([_e(r["name"]), r["priority"], _e(f"{r['platform']}/{r['login']}"),
                          '<span class="live">LIVE</span>' if r["live"] else "offline" if r["seen"] else "unknown",
                          _e((r["cat"] or "") + " · " + (r["title"] or "")[:60]), _e(r["capture_basis"]),
                          _e((r["seen"] or "")[:16])]) for r in wl)
    job_rows = "".join(tr([j["id"], j["kind"], _e(j["source"][-48:]), j["state"], j["stage"],
                           f"{j['progress']:.0%}", f'<span class="flag">{_e(j["error"] or "")}</span>']) for j in jobs)
    rec = "".join(tr([c["id"], _e(c["creator"]), fmt_ts(c["start"]), f"{c['prescore']:.0f}",
                      c["category"], c["status"]]) for c in recent)
    out.write_text(f"""<!doctype html><meta charset="utf-8"><title>jobo intel</title><style>{CSS}</style>
<h1>Stream intelligence</h1><p class="muted">Updated {dt.datetime.now():%Y-%m-%d %H:%M}</p>
<h2>Watchlist</h2><table><tr><th>Creator</th><th>Prio</th><th>Account</th><th>Status</th><th>Now</th><th>Capture basis</th><th>Checked (UTC)</th></tr>{wl_rows}</table>
<h2>Candidates</h2><p>{' · '.join(f'{k}: {v}' for k, v in sorted(counts.items())) or 'none yet'}</p>
<table><tr><th>#</th><th>Creator</th><th>At</th><th>Pre-score</th><th>Kind</th><th>Status</th></tr>{rec}</table>
<h2>Jobs</h2><table><tr><th>#</th><th>Kind</th><th>Source</th><th>State</th><th>Stage</th><th>Progress</th><th>Error</th></tr>{job_rows}</table>
<h2>Costs</h2><p>{' · '.join(f'{_e(i)}: {a}' for i, a in costs)} · Claude API: ${usd:.2f}</p>""")
    return out


def report(con, out: Path, perf_csv=None, campaigns_md=None):
    """Daily operations report (Markdown). Says plainly when a section has no data source."""
    out.parent.mkdir(parents=True, exist_ok=True)
    live = con.execute("""SELECT c.name, s.title, s.category, s.peak_viewers FROM streams s
        JOIN creator_accounts a ON a.id=s.account_id JOIN creators c ON c.id=a.creator_id
        WHERE s.is_live=1 ORDER BY c.priority""").fetchall()
    since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)).isoformat()
    ended = con.execute("""SELECT c.name, s.title, s.started_at, s.vod_id FROM streams s
        JOIN creator_accounts a ON a.id=s.account_id JOIN creators c ON c.id=a.creator_id
        WHERE s.is_live=0 AND s.last_seen>=? ORDER BY c.priority""", (since,)).fetchall()
    waiting = dbm.candidates(con, "awaiting_review", 10)
    approved = dbm.candidates(con, "approved", 10)
    ready = dbm.candidates(con, "ready_to_publish", 10)
    pairs = con.execute("""SELECT c.prescore, s.total/10.0 FROM clip_candidates c JOIN
        candidate_scores s ON s.candidate_id=c.id WHERE s.scorer='mason'""").fetchall()
    cal = scoring.calibration([tuple(p) for p in pairs])
    L = [f"# Daily clip ops report, {dt.date.today():%b %d, %Y}", ""]
    L += ["## 1-2. Campaigns", f"Campaign scanning runs hourly in its own thread; see "
          f"{campaigns_md or 'research/content-rewards-baseline.md'}. Not duplicated here.", ""]
    L += ["## 3-4. Creators live now"] + ([f"- **{r['name']}**: {r['category'] or ''} · "
          f"{r['title'] or ''} ({r['peak_viewers'] or '?'} viewers)" for r in live] or ["- none of the watchlist"])
    L += ["", "### Streams that ended in the last day"] + ([f"- {r['name']}: {r['title'] or ''} "
          f"(VOD {r['vod_id'] or 'unknown'})" for r in ended] or ["- none recorded"])
    L += ["", "## 5. New potential moments (awaiting review)"]
    L += [f"- #{c['id']} {c['creator']} {fmt_ts(c['start'])} · {c['prescore']:.0f} · "
          f"{c['category']} · “{c['transcript'][:90]}”" for c in waiting] or ["- none"]
    L += ["", "## 6-7. Editing / ready to publish",
          f"- approved, not yet edited: {len(approved)}", f"- ready to publish: {len(ready)}"]
    L += ["", "## 8-9. Recent performance"]
    if perf_csv and Path(perf_csv).exists():
        import csv
        rows = list(csv.DictReader(open(perf_csv)))[-6:]
        L += [f"- {r['clip']}: TikTok {r['tt_views']} views, IG {r['ig_views']}, "
              f"YT {r['yt_views']} ({r['note']})" for r in rows]
        L += ["- (from research/performance.csv; refresh with the Windsor.ai pull)"]
    else:
        L += ["- no performance file found"]
    L += ["", "## 10. Revenue", "- Not tracked anywhere yet: Content Rewards payouts have no "
          "connector. Log them with `intel publish ... --revenue`."]
    L += ["", "## 11. Scoring health",
          f"- Pre-score vs your ratings: {cal['spearman'] if cal['spearman'] is not None else 'n/a'} "
          f"(Spearman, n={cal['n']}). {cal.get('note', '')}"]
    out.write_text("\n".join(L) + "\n")
    return out
