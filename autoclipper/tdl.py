"""Twitch chat replay via TwitchDownloaderCLI (https://github.com/lay295/TwitchDownloader).
Finds the CLI (PATH, $TWITCHDOWNLOADER, ~/.autoclipper/bin) or installs it there."""
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BIN_DIR = Path.home() / ".autoclipper" / "bin"
PINNED = "1.56.6"
REPO = "https://github.com/lay295/TwitchDownloader"


def _exe_name():
    return "TwitchDownloaderCLI.exe" if os.name == "nt" else "TwitchDownloaderCLI"


def find_cli():
    for cand in (os.environ.get("TWITCHDOWNLOADER"), shutil.which(_exe_name()),
                 shutil.which("TwitchDownloaderCLI"), str(BIN_DIR / _exe_name()),
                 "/home/user/tools/tdl/TwitchDownloaderCLI"):
        if cand and Path(cand).is_file():
            return cand
    return None


def _latest_version():
    try:
        out = subprocess.run(["git", "ls-remote", "--tags", REPO], capture_output=True,
                             text=True, timeout=30).stdout
        tags = re.findall(r"refs/tags/(\d+\.\d+(?:\.\d+)?)$", out, re.M)
        if tags:
            return max(tags, key=lambda v: tuple(int(x) for x in v.split(".")))
    except Exception:
        pass
    return PINNED


def install(log=print):
    system = {"Linux": "Linux", "Darwin": "MacOS", "Windows": "Windows"}.get(platform.system())
    arch = "Arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    if not system:
        raise RuntimeError(f"unsupported OS {platform.system()}")
    ver = _latest_version()
    url = f"{REPO}/releases/download/{ver}/TwitchDownloaderCLI-{ver}-{system}-{arch}.zip"
    log(f"installing TwitchDownloaderCLI {ver}...")
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp) / "tdl.zip"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "autoclipper"}),
                                    timeout=180) as r:
            z.write_bytes(r.read())
        with zipfile.ZipFile(z) as zf:
            member = next(n for n in zf.namelist() if Path(n).name == _exe_name())
            target = BIN_DIR / _exe_name()
            target.write_bytes(zf.read(member))
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(target)


def vod_id(url: str) -> str | None:
    m = re.search(r"twitch\.tv/videos/(\d+)", url)
    return m.group(1) if m else None


def download_chat(url: str, ranges, workdir: Path, log=print) -> list[dict]:
    """[{t, msg}] for the given VOD ranges ([(start, end)] seconds, or [(None, None)])."""
    vid = vod_id(url)
    if not vid:
        raise ValueError(f"not a Twitch VOD url: {url}")
    cli = find_cli() or install(log)
    msgs = []
    for k, (a, b) in enumerate(ranges):
        out = workdir / f"chat_{k}.json"
        cmd = [cli, "chatdownload", "--id", vid, "-o", str(out), "--collision", "Overwrite",
               "--banner", "false"]
        if a is not None:
            cmd += ["-b", str(int(a))]
        if b is not None:
            cmd += ["-e", str(int(b))]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not out.exists():
            # older builds don't know --banner
            cmd = [c for c in cmd if c not in ("--banner", "false")]
            res = subprocess.run(cmd, capture_output=True, text=True)
        if not out.exists():
            raise RuntimeError(f"chat download failed: {(res.stderr or res.stdout)[-500:]}")
        data = json.loads(out.read_text(encoding="utf-8"))
        for c in data.get("comments", []):
            m = c.get("message") or {}
            body = m.get("body")
            if body is None:
                body = "".join(f.get("text", "") for f in m.get("fragments") or [])
            msgs.append({"t": float(c.get("content_offset_seconds", 0)), "msg": body or ""})
    msgs.sort(key=lambda m: m["t"])
    return msgs
