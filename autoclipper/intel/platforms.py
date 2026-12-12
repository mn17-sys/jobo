"""Level-1 discovery: is a creator live, and what did they stream recently?

Twitch: the official Helix API when TWITCH_CLIENT_ID + TWITCH_CLIENT_SECRET are set (app
access token, client-credentials flow; Get Streams takes up to 100 logins per call).
Without them it falls back to yt-dlp's public-page metadata, which is NOT an official API
(it is what jobo already uses for VODs); the status output says which one answered.

Kick and YouTube adapters call only documented endpoints and need credentials
(KICK_CLIENT_ID/KICK_CLIENT_SECRET, YOUTUBE_API_KEY). They are written from the docs and
untested here: neither api.kick.com nor a YouTube key is available in this environment."""
import datetime as dt
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "jobo-intel/0.1"}


class NotConfigured(RuntimeError):
    pass


def _http(url, data=None, headers=None, tries=3):
    body = urllib.parse.urlencode(data).encode() if isinstance(data, dict) else data
    for i in range(tries):
        req = urllib.request.Request(url, data=body, headers={**UA, **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429 and i < tries - 1:  # rate limited: wait for the reset
                reset = e.headers.get("Ratelimit-Reset")
                time.sleep(max(1.0, float(reset) - time.time()) if reset else 2.0 * (i + 1))
                continue
            if e.code >= 500 and i < tries - 1:
                time.sleep(2.0 * (i + 1))
                continue
            raise
        except urllib.error.URLError:
            if i == tries - 1:
                raise
            time.sleep(2.0 * (i + 1))


# --- Twitch -----------------------------------------------------------------------------------

class TwitchHelix:
    """Official Twitch API (https://dev.twitch.tv/docs/api/reference/), app access token."""
    TOKEN_URL = "https://id.twitch.tv/oauth2/token"
    API = "https://api.twitch.tv/helix"

    def __init__(self, client_id=None, client_secret=None):
        self.client_id = client_id or os.environ.get("TWITCH_CLIENT_ID")
        self.client_secret = client_secret or os.environ.get("TWITCH_CLIENT_SECRET")
        if not (self.client_id and self.client_secret):
            raise NotConfigured("set TWITCH_CLIENT_ID and TWITCH_CLIENT_SECRET (a free app at "
                                "dev.twitch.tv/console) to use the official Twitch API")
        self._token, self._exp = None, 0.0

    def token(self):
        if not self._token or time.time() > self._exp - 60:
            r = _http(self.TOKEN_URL, {"client_id": self.client_id,
                                       "client_secret": self.client_secret,
                                       "grant_type": "client_credentials"})
            self._token, self._exp = r["access_token"], time.time() + r.get("expires_in", 3600)
        return self._token

    def get(self, path, params):
        q = urllib.parse.urlencode(params, doseq=True)
        return _http(f"{self.API}/{path}?{q}", headers={
            "Client-Id": self.client_id, "Authorization": f"Bearer {self.token()}"})

    def live(self, logins):
        """{login: stream dict} for those of `logins` live now (Get Streams, 100 per call)."""
        out = {}
        logins = list(logins)
        for k in range(0, len(logins), 100):
            for s in self.get("streams", {"user_login": logins[k:k + 100], "first": 100})["data"]:
                out[s["user_login"].lower()] = {
                    "live": True, "title": s["title"], "category": s["game_name"],
                    "started_at": s["started_at"], "viewers": s["viewer_count"],
                    "stream_id": s["id"], "user_id": s["user_id"]}
        return out

    def users(self, logins):
        return {u["login"]: u for u in self.get("users", {"login": list(logins)})["data"]}

    def recent_vods(self, user_id, n=5):
        r = self.get("videos", {"user_id": user_id, "type": "archive", "first": n})
        return [{"vod_id": v["id"], "title": v["title"], "started_at": v["created_at"],
                 "duration": v["duration"], "stream_id": v.get("stream_id"),
                 "url": v["url"]} for v in r["data"]]

    def clips_between(self, broadcaster_id, start_iso, end_iso, first=100):
        """Existing viewer clips in a time range (to tell whether a moment is already clipped)."""
        r = self.get("clips", {"broadcaster_id": broadcaster_id, "started_at": start_iso,
                               "ended_at": end_iso, "first": first})
        return r["data"]


class TwitchPublic:
    """Fallback without API credentials: yt-dlp reads the public channel page. Not an
    official API; slower (one request per channel) and may break when Twitch changes."""

    def live(self, logins):
        out = {}
        for login in logins:
            res = subprocess.run([sys.executable, "-m", "yt_dlp", "--no-warnings", "-J",
                                  "--ignore-no-formats-error", f"https://www.twitch.tv/{login}"],
                                 capture_output=True, text=True, timeout=60)
            if res.returncode != 0 or not res.stdout.strip():
                continue  # yt-dlp errors with "not currently live" when offline
            info = json.loads(res.stdout)
            if not info.get("is_live"):
                continue
            ts = info.get("timestamp")
            out[login] = {
                "live": True, "title": info.get("description") or info.get("title") or "",
                "category": "", "viewers": info.get("concurrent_view_count"),
                "started_at": dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat()
                if ts else None, "stream_id": str(info.get("id") or "")}
        return out

    def recent_vods(self, login, n=5):
        res = subprocess.run([sys.executable, "-m", "yt_dlp", "--no-warnings", "--flat-playlist",
                              "-I", f"1:{n}", "-J",
                              f"https://www.twitch.tv/{login}/videos?filter=archives&sort=time"],
                             capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            return []
        out = []
        for e in json.loads(res.stdout).get("entries") or []:
            vid = str(e.get("id", "")).lstrip("v")
            ts = e.get("timestamp")
            out.append({"vod_id": vid, "title": e.get("title") or "",
                        "started_at": dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat()
                        if ts else None, "duration": e.get("duration"),
                        "url": f"https://www.twitch.tv/videos/{vid}"})
        return out


def twitch():
    """(client, 'helix' | 'public')."""
    try:
        return TwitchHelix(), "helix"
    except NotConfigured:
        return TwitchPublic(), "public"


# --- Kick (https://docs.kick.com/) ---------------------------------------------------------------

class Kick:
    TOKEN_URL = "https://id.kick.com/oauth/token"
    API = "https://api.kick.com/public/v1"

    def __init__(self):
        self.cid = os.environ.get("KICK_CLIENT_ID")
        self.secret = os.environ.get("KICK_CLIENT_SECRET")
        if not (self.cid and self.secret):
            raise NotConfigured("set KICK_CLIENT_ID and KICK_CLIENT_SECRET (app at kick.com "
                                "developer settings) to watch Kick")
        self._token = None

    def _get(self, path, params):
        if not self._token:
            self._token = _http(self.TOKEN_URL, {"grant_type": "client_credentials",
                                                 "client_id": self.cid,
                                                 "client_secret": self.secret})["access_token"]
        q = urllib.parse.urlencode(params, doseq=True)
        return _http(f"{self.API}/{path}?{q}", headers={"Authorization": f"Bearer {self._token}"})

    def live(self, slugs):
        chans = self._get("channels", {"slug": list(slugs)}).get("data", [])
        ids = {str(c["broadcaster_user_id"]): c["slug"] for c in chans}
        if not ids:
            return {}
        out = {}
        for s in self._get("livestreams", {"broadcaster_user_id": list(ids)}).get("data", []):
            slug = ids.get(str(s.get("broadcaster_user_id")))
            if slug:
                out[slug] = {"live": True, "title": s.get("stream_title", ""),
                             "category": (s.get("category") or {}).get("name", ""),
                             "viewers": s.get("viewer_count"), "started_at": s.get("started_at"),
                             "stream_id": str(s.get("broadcaster_user_id"))}
        return out

    def recent_vods(self, slug, n=5):
        return []  # the public Kick API documents no VOD listing (checked 12/12/26)


# --- YouTube (https://developers.google.com/youtube/v3) ------------------------------------------

class YouTube:
    """Live detection without search.list (which has a small separate daily bucket): read the
    channel's uploads playlist (1 unit) and videos.list liveStreamingDetails (1 unit)."""
    API = "https://www.googleapis.com/youtube/v3"

    def __init__(self):
        self.key = os.environ.get("YOUTUBE_API_KEY")
        if not self.key:
            raise NotConfigured("set YOUTUBE_API_KEY (Google Cloud console, YouTube Data API "
                                "v3) to watch YouTube channels")

    def _get(self, path, params):
        q = urllib.parse.urlencode({**params, "key": self.key})
        return _http(f"{self.API}/{path}?{q}")

    def live(self, channel_ids):
        out = {}
        for ch in channel_ids:
            uploads = "UU" + ch[2:] if ch.startswith("UC") else None
            if not uploads:
                continue
            items = self._get("playlistItems", {"part": "contentDetails", "playlistId": uploads,
                                                "maxResults": 5}).get("items", [])
            vids = [i["contentDetails"]["videoId"] for i in items]
            if not vids:
                continue
            for v in self._get("videos", {"part": "snippet,liveStreamingDetails",
                                          "id": ",".join(vids)}).get("items", []):
                sn, ld = v["snippet"], v.get("liveStreamingDetails") or {}
                if sn.get("liveBroadcastContent") == "live":
                    out[ch] = {"live": True, "title": sn["title"], "category": "",
                               "viewers": int(ld.get("concurrentViewers", 0) or 0),
                               "started_at": ld.get("actualStartTime"), "stream_id": v["id"]}
                    break
        return out

    def recent_vods(self, channel_id, n=5):
        return []  # completed broadcasts show up as normal uploads; not wired yet


ADAPTERS = {"kick": Kick, "youtube": YouTube}
