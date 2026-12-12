"""python -m autoclipper intel <command>

  init                     create the database and load the watchlist
  status [--vods]          who on the watchlist is live (and their recent VODs)
  scan SOURCE [-n 12]      VOD pass: SOURCE is a VOD url or "streamer [game] date"
  live LOGIN [--minutes]   live pass with a rolling buffer (capture-basis creators only)
  evidence [IDS|--top N]   frames + packet.md for Claude / you to judge
  verdict ID FILE.json     store Claude's structured verdict (validated)
  analyze --api [--top N]  ask the Claude API for verdicts (costs money; off by default)
  review                   write the review queue page
  approve ID [--rating R] [--note ..] / reject ID --reason ..
  publish ID --platform tiktok --url .. [--views ..] [--revenue ..]
  dashboard / report       status page / daily ops report
  calibrate                does the pre-score agree with your ratings?
"""
import argparse
import json
import sys
from pathlib import Path

from ..util import fmt_ts
from . import db as dbm

HERE = Path(__file__).resolve().parent
OUT = Path.home() / ".autoclipper" / "intel"


def _con(a):
    return dbm.connect(a.db)


def cmd_init(a):
    con = _con(a)
    data = json.loads(Path(a.watchlist or HERE / "watchlist.json").read_text())
    for c in data["creators"]:
        dbm.upsert_creator(con, c["name"], c.get("priority", 2), c.get("campaigns", ""),
                           c.get("notes", ""), c.get("accounts", []))
    print(f"database {a.db or dbm.DEFAULT_PATH}: {len(data['creators'])} creators on the watchlist")


def cmd_status(a):
    from .platforms import ADAPTERS, NotConfigured, twitch
    con = _con(a)
    tw = dbm.watchlist(con, "twitch")
    api, kind = twitch()
    print(f"Twitch via {'official Helix API' if kind == 'helix' else 'public pages (no API credentials set)'}")
    live = api.live([r["login"] for r in tw])
    for r in tw:
        s = live.get(r["login"])
        if s:
            dbm.record_stream(con, r["account_id"], started_at=s["started_at"] or "?", is_live=True,
                              title=s["title"], category=s["category"],
                              platform_stream_id=s.get("stream_id"), viewers=s.get("viewers"))
            print(f"  LIVE  {r['name']:<14} {s['category'] or '':<18} {s['viewers'] or '?':>7} viewers  {s['title'][:60]}")
        else:
            dbm.mark_offline(con, r["account_id"])
            print(f"  off   {r['name']}")
        if a.vods:
            uid = r["platform_user_id"] or (s or {}).get("user_id")
            if kind == "helix" and not uid:
                uid = api.users([r["login"]]).get(r["login"], {}).get("id")
                if uid:
                    con.execute("UPDATE creator_accounts SET platform_user_id=? WHERE id=?",
                                (uid, r["account_id"]))
                    con.commit()
            vods = api.recent_vods(uid if kind == "helix" else r["login"], 3) if (uid or kind != "helix") else []
            for v in vods:
                if v.get("started_at"):
                    dbm.record_stream(con, r["account_id"], started_at=v["started_at"],
                                      is_live=False, title=v["title"], vod_id=v["vod_id"])
                print(f"        VOD {v['vod_id']} {str(v.get('started_at'))[:16]} {v['title'][:50]}")
    for plat, cls in ADAPTERS.items():
        accs = dbm.watchlist(con, plat)
        if not accs:
            continue
        try:
            got = cls().live([r["login"] for r in accs])
            for r in accs:
                print(f"  {'LIVE' if r['login'] in got else 'off '}  {r['name']} ({plat})")
        except NotConfigured as e:
            print(f"  {plat}: skipped ({e})")


def cmd_scan(a):
    from .vodscan import scan
    rng = None
    if a.range:
        from ..cli import parse_range
        rng = parse_range(a.range)
    con = _con(a)
    ids = scan(a.source, con=con, count=a.n, rng=rng, whisper=a.whisper, chat=not a.no_chat)
    _print_cands(con, ids[: a.n])
    if a.evidence:
        from . import evidence
        for cid in ids[: a.evidence]:
            print("evidence:", evidence.build(con, cid, OUT / "evidence"))


def cmd_live(a):
    from .live import watch
    con = _con(a)
    ids = watch(a.login, con=con, minutes=a.minutes, buffer_s=a.buffer, pre=a.pre,
                post=a.post, pct=a.pct, quality=a.quality, transcribe=not a.no_transcribe,
                replay=a.replay, replay_from=a.replay_from)
    _print_cands(con, ids)


def _print_cands(con, ids):
    for cid in ids:
        c = con.execute("SELECT * FROM clip_candidates WHERE id=?", (cid,)).fetchone()
        print(f"  #{c['id']:<4} {fmt_ts(c['start'])}-{fmt_ts(c['end'])}  {c['prescore']:5.1f}  "
              f"{c['category']:<9} “{c['transcript'][:70]}”")


def _ids(a, con):
    if a.ids:
        return [int(x) for x in a.ids]
    return [r["id"] for r in dbm.candidates(con, "awaiting_review", a.top)]


def cmd_evidence(a):
    from . import evidence
    con = _con(a)
    for cid in _ids(a, con):
        print(evidence.build(con, cid, OUT / "evidence", with_frames=not a.no_frames))


def cmd_verdict(a):
    from . import evidence
    con = _con(a)
    v = evidence.save_verdict(con, a.id, json.loads(Path(a.file).read_text()), scorer=a.scorer)
    print(f"#{a.id}: {v['decision']} · {v['viral_potential']}/10 · {v['title']}")


def cmd_analyze(a):
    if not a.api:
        sys.exit("analyze calls the paid Claude API; rerun with --api to confirm. Without it, "
                 "read the evidence packets in a Claude Code session and use `intel verdict`.")
    from . import evidence
    con = _con(a)
    spent = 0.0
    for cid in _ids(a, con):
        if spent >= a.max_usd:
            print(f"stopping: spend cap ${a.max_usd:.2f} reached")
            break
        row = con.execute("SELECT evidence_path FROM clip_candidates WHERE id=?", (cid,)).fetchone()
        if not row["evidence_path"]:
            evidence.build(con, cid, OUT / "evidence")
        v, cost = evidence.analyze_api(con, cid, model=a.model)
        spent += cost
        print(f"#{cid}: {v['decision']} {v['viral_potential']}/10 {v['title']} (${cost:.3f})")


def cmd_review(a):
    from .views import review_page
    print(review_page(_con(a), Path(a.out or OUT / "review.html")))


def cmd_approve(a):
    con = _con(a)
    dbm.review(con, a.id, "approve", a.rating, a.note or "")
    print(f"#{a.id} approved")


def cmd_reject(a):
    con = _con(a)
    dbm.review(con, a.id, "reject", a.rating, a.reason)
    print(f"#{a.id} rejected: {a.reason}")


def cmd_publish(a):
    con = _con(a)
    con.execute("""INSERT INTO published_clips(candidate_id, platform, account, url, posted_at,
                   campaign, views, likes, revenue_usd, edit_minutes, pulled_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (a.id, a.platform, a.account, a.url, a.posted or dbm.now(), a.campaign,
                 a.views, a.likes, a.revenue, a.edit_minutes, dbm.now() if a.views else None))
    con.commit()
    dbm.set_status(con, a.id, "published")
    print(f"#{a.id} marked published on {a.platform}")


def cmd_dashboard(a):
    from .views import dashboard
    print(dashboard(_con(a), Path(a.out or OUT / "dashboard.html")))


def cmd_report(a):
    from .views import report
    print(report(_con(a), Path(a.out or OUT / "report.md"), a.perf, a.campaigns))


def cmd_calibrate(a):
    from . import scoring
    con = _con(a)
    pairs = con.execute("""SELECT c.prescore, s.total/10.0 FROM clip_candidates c JOIN
        candidate_scores s ON s.candidate_id=c.id WHERE s.scorer='mason'""").fetchall()
    print("reviews in the queue:", scoring.calibration([tuple(p) for p in pairs]))
    # past ratings (ratings.csv) matched to candidates on the same VOD within 30 s
    from .. import ratings
    from ..cli import to_sec
    matched, missed = [], []
    for r in ratings.load():
        try:
            t = to_sec(r["start"])
        except Exception:
            continue
        c = con.execute("""SELECT id, prescore, start FROM clip_candidates WHERE vod_id=?
                           AND start-30 <= ? AND ? <= end+30 ORDER BY ABS(start-?) LIMIT 1""",
                        (r["vod"], t, t, t)).fetchone()
        score = ratings._score(r["my_score"])
        if c:
            matched.append((c["prescore"], score))
            print(f"  {r['streamer']} {r['start']}: you {score:g}, pre-score {c['prescore']:.0f} (#{c['id']})")
        elif con.execute("SELECT 1 FROM clip_candidates WHERE vod_id=?", (r["vod"],)).fetchone():
            missed.append(f"{r['streamer']} {r['start']} (you {score:g})")
    if matched or missed:
        print("past ratings vs pre-score:", scoring.calibration(matched))
        for m in missed:
            print("  not found by the scan:", m)
    rows = con.execute("""SELECT r.reason, COUNT(*) n FROM review_actions r WHERE
        r.action='reject' GROUP BY r.reason ORDER BY n DESC LIMIT 10""").fetchall()
    for r in rows:
        print(f"  rejected x{r['n']}: {r['reason']}")


def main(argv):
    p = argparse.ArgumentParser(prog="python -m autoclipper intel", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", help=f"database file (default {dbm.DEFAULT_PATH}, or $JOBO_INTEL_DB)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init"); s.add_argument("--watchlist"); s.set_defaults(f=cmd_init)
    s = sub.add_parser("status"); s.add_argument("--vods", action="store_true"); s.set_defaults(f=cmd_status)
    s = sub.add_parser("scan"); s.add_argument("source"); s.add_argument("-n", type=int, default=12)
    s.add_argument("--range"); s.add_argument("--whisper", default="small")
    s.add_argument("--no-chat", action="store_true")
    s.add_argument("--evidence", type=int, default=0, help="build evidence packets for the top N")
    s.set_defaults(f=cmd_scan)
    s = sub.add_parser("live"); s.add_argument("login"); s.add_argument("--minutes", type=float, default=30)
    s.add_argument("--buffer", type=float, default=150); s.add_argument("--pre", type=float, default=40)
    s.add_argument("--post", type=float, default=20); s.add_argument("--pct", type=float, default=95.0, help="loudness percentile that counts as a spike")
    s.add_argument("--quality", default="480p"); s.add_argument("--no-transcribe", action="store_true")
    s.add_argument("--replay", help="VOD url to feed through the live path (testing)")
    s.add_argument("--replay-from", type=float, default=0.0)
    s.set_defaults(f=cmd_live)
    for name, fn in (("evidence", cmd_evidence), ("analyze", cmd_analyze)):
        s = sub.add_parser(name); s.add_argument("ids", nargs="*"); s.add_argument("--top", type=int, default=5)
        s.add_argument("--no-frames", action="store_true"); s.set_defaults(f=fn)
        if name == "analyze":
            s.add_argument("--api", action="store_true"); s.add_argument("--model", default="claude-opus-5-5")
            s.add_argument("--max-usd", type=float, default=1.0)
    s = sub.add_parser("verdict"); s.add_argument("id", type=int); s.add_argument("file")
    s.add_argument("--scorer", default="claude:session"); s.set_defaults(f=cmd_verdict)
    for name, fn in (("review", cmd_review), ("dashboard", cmd_dashboard)):
        s = sub.add_parser(name); s.add_argument("--out"); s.set_defaults(f=fn)
    s = sub.add_parser("report"); s.add_argument("--out"); s.add_argument("--perf")
    s.add_argument("--campaigns"); s.set_defaults(f=cmd_report)
    s = sub.add_parser("approve"); s.add_argument("id", type=int); s.add_argument("--rating", type=float)
    s.add_argument("--note"); s.set_defaults(f=cmd_approve)
    s = sub.add_parser("reject"); s.add_argument("id", type=int); s.add_argument("--reason", required=True)
    s.add_argument("--rating", type=float); s.set_defaults(f=cmd_reject)
    s = sub.add_parser("publish"); s.add_argument("id", type=int); s.add_argument("--platform", required=True,
                                                                                    choices=["tiktok", "instagram", "youtube"])
    s.add_argument("--url"); s.add_argument("--account"); s.add_argument("--posted"); s.add_argument("--campaign")
    s.add_argument("--views", type=int); s.add_argument("--likes", type=int)
    s.add_argument("--revenue", type=float); s.add_argument("--edit-minutes", type=float)
    s.set_defaults(f=cmd_publish)
    s = sub.add_parser("calibrate"); s.set_defaults(f=cmd_calibrate)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main(sys.argv[1:])
