# autoclipper

Finds funny and hype moments in stream VODs and cuts them into vertical 9:16 shorts for
TikTok, Reels and Shorts, ready to post to clipping campaigns.

## How it finds moments

| Signal | What it catches | Source |
|---|---|---|
| **Audio loudness spikes** | yelling, screaming, big laughs, alerts | audio track (only the audio is downloaded for analysis) |
| **Chat message-rate bursts** | anything chat reacts to | Twitch VOD / YouTube live chat replay |
| **Reaction emotes** | KEKW, LUL, OMEGALUL, 💀 → *funny*; POG, CLIP IT, LETS GO → *hype* | chat |
| **W spam** | chat flooding `W`, `WWWW`, `W STREAMER`, `massive W` | chat, weighted extra, labeled `[W]` |
| *(optional)* **Claude review** | checks setup and payoff, tightens the cut, writes a title | Whisper transcript + top chat lines |

Each signal is scored against its own local baseline (rolling median), so a 50k-viewer
chat and a 30-viewer chat both work. Chat is shifted about 6s earlier because people type
after the moment happens. A clip takes about 20s of setup before the peak and runs until the
excitement dies down (60s max).

Only the clip sections are downloaded for rendering (`yt-dlp --download-sections`), so you
never pull a whole 8-hour VOD.

## Setup

Requires Python 3.10+ and ffmpeg.

```bash
pip install -r requirements.txt
```

For `--ai`: `ant auth login` or set `ANTHROPIC_API_KEY`.

## Usage

```bash
python -m autoclipper https://www.twitch.tv/videos/123456789               # 8 vertical clips → ./clips
python -m autoclipper URL --analyze-only                                   # timestamps only
python -m autoclipper URL --only-w                                         # only W-spam moments
python -m autoclipper URL --w-weight 3                                     # favor W spam more
python -m autoclipper URL --ai --captions --top 5                          # AI-ranked, titled, captioned
python -m autoclipper ./vod.mp4 --chat-file chat.json --no-vertical        # local file
python -m autoclipper URL --layout crop                                    # center crop instead of blur bg
```

`clips/highlights.json` lists every chosen moment with timestamps, scores, signal values,
transcript and AI title/reason.

Captions color the streamer on facecam white and every other voice light blue
(`--primary-color`, `--secondary-color`, `--no-speakers`). To fix a word, edit `CLIP.subs.txt` next to
the clip and run `python -m autoclipper.subs burn CLIP.mp4`: about a minute, nothing is transcribed again.

Tuning: `--threshold` (lower gives more clips), `--pre` / `--post` / `--max-len`,
`--min-gap`, `--chat-delay`, `--whisper small` for faster captions.

## Twitch chat

Twitch chat now downloads automatically: the bot installs TwitchDownloaderCLI into
`~/.autoclipper/bin` on first use. To download it yourself instead, use
[TwitchDownloaderCLI](https://github.com/lay295/TwitchDownloader) and pass it in:

```bash
TwitchDownloaderCLI chatdownload --id 2951279204 -o chat.json
python -m autoclipper https://www.twitch.tv/videos/2951279204 --chat-file chat.json
```

## Chat-only mode

`--chat-only` skips audio and video and ranks moments from chat alone. Use it when you can't
download the video. It writes `review.md`, which shows what chat said around each moment,
with timestamped watch links. Add `--range 1:30:00-3:00:00` to scan only part of a long stream.

## Notes

- Chat replay works for Twitch VODs, YouTube streams and public Kick VODs. Kick also works
  by name and date with a `kick:` prefix (`"kick:trainwreckstv 12/7/26"`); a category there
  picks between that day's broadcasts (Kick VODs have no chapters). Kick needs curl_cffi
  (`pip install "yt-dlp[default,curl-cffi]"`); sub-only Kick VODs are skipped. Other sites
  fall back to audio only (or pass `--chat-file` as a JSON list of `{"t": sec, "msg": "..."}`).
- Clip only streamers whose campaigns allow it, and follow each campaign's rules
  (length, captions, watermark, which VODs count).
