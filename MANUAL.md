# autoclipper manual

autoclipper finds the funny, hype and "W in chat" moments in a stream VOD and cuts them into
vertical shorts (1080×1920) for TikTok, Reels, Shorts and clipping campaigns.

---

## 1. One-time setup

### Windows
1. **Python 3.10 or newer:** install it from https://www.python.org/downloads/ and tick
   **"Add python.exe to PATH"** in the installer.
2. **ffmpeg:** open PowerShell and run:
   ```
   winget install Gyan.FFmpeg
   ```
   Then close PowerShell and open it again.
3. **Unzip** `autoclipper.zip` somewhere easy, for example `C:\autoclipper`.
4. **Install the Python packages:**
   ```
   cd C:\autoclipper
   python -m pip install -r requirements.txt
   ```
5. **(Twitch only) TwitchDownloaderCLI:** download the Windows CLI zip from
   https://github.com/lay295/TwitchDownloader/releases. Put `TwitchDownloaderCLI.exe` in
   `C:\autoclipper`.

### Mac
```
brew install python ffmpeg
cd ~/Downloads/autoclipper
python3 -m pip install -r requirements.txt
```
For Twitch, download the macOS TwitchDownloaderCLI from the releases page above and put it in
the folder. Then run `chmod +x TwitchDownloaderCLI`.

> On Mac, type `python3` wherever this manual says `python`, and `./TwitchDownloaderCLI`
> where it says `TwitchDownloaderCLI`.

**Check that it works:**
```
python -m autoclipper --help
```

---

## 2. Everyday use

Run every command from inside the autoclipper folder (`cd C:\autoclipper`).

### Twitch VOD (recommended flow)
The number at the end of the VOD link is the ID, e.g. `https://www.twitch.tv/videos/2951279204`.

**Step 1: download chat** (takes a few minutes for long streams):
```
TwitchDownloaderCLI chatdownload --id 2951279204 -o chat.json
```

**Step 2: preview the moments, without cutting anything yet:**
```
python -m autoclipper https://www.twitch.tv/videos/2951279204 --chat-file chat.json --analyze-only
```
You'll get a ranked list like:
```
 1. 2:14:05 - 2:14:41  [W    ] score 45.4
 2. 1:02:33 - 1:03:01  [funny] score 27.6
```
It also writes `clips/review.md`, which shows what chat said around each moment, with links
that open the VOD at that spot. Skim it, or paste it to Claude to rank the moments.

**Step 3: cut the clips:**
```
python -m autoclipper https://www.twitch.tv/videos/2951279204 --chat-file chat.json
```
The finished `.mp4` files land in the `clips` folder. Only the clip sections are downloaded,
never the whole stream.

### YouTube stream
YouTube chat replay downloads automatically:
```
python -m autoclipper "https://www.youtube.com/watch?v=VIDEO_ID" --analyze-only
python -m autoclipper "https://www.youtube.com/watch?v=VIDEO_ID"
```

### Kick, or a video file on your computer
There's no chat replay for these, so detection uses audio only (yelling, laughing, screaming):
```
python -m autoclipper "C:\Videos\my_vod.mp4"
python -m autoclipper https://kick.com/video/...
```

---

### By streamer, category and date (Twitch)
Skip the link and name the stream instead. Dates are when the stream started, US Eastern time.
```
python -m autoclipper "jasontheween fortnite 12/7/26"   # only the Fortnite part
python -m autoclipper "jasontheween 12/7/26"            # the whole stream
python -m autoclipper "jasontheween fortnite 12/7/26 5" # exactly 5 clips
```
Clips are 15–20 seconds long, and there is no cutoff: you always get the number you ask for
(default 8).
Category nicknames work too, for example `gta`, `jc`, `val`, `cod`, `mc`.

### Layout, captions and emotes (defaults)
- **Layout:** streamer facecam in the top third, gameplay in the bottom two-thirds, 1080×1920.
  The facecam is found automatically (the right-most cam if there are several) and remembered
  per streamer. Override with `--cam x,y,w,h` (fractions of the frame) or `--cam-side left`.
- **Captions:** word-by-word captions sit directly under the facecam. The streamer is in white.
  If a second person talks (duo partner, guest, someone on call), their words are in a soft
  light blue. The streamer's voice is remembered per streamer. Turn captions off with
  `--no-captions`, keep everything white with `--no-speakers`, or pick another color for the
  second voice with `--second-voice-color 9DB8D9` (hex RGB). When both talk at once, whoever
  spoke second gets a caption stacked directly below the first. Swear words are censored
  (F*CK, SH*T); use `--no-censor` to show them as said.
- **Names:** if a name comes out wrong (e.g. "Cajun" for Caedrel), add `--names Caedrel`.
  It's remembered for that streamer, so later runs spell it right without the flag.
- **Hype from chat spikes:** about 40% of the clips (2 of 5) are the biggest bursts in chat
  message rate, whatever chat typed. They're labeled `hype` and show how far above normal chat
  was, e.g. `chat 6.3x normal`. Change the share with `--spike-share 0.2`, or `0` to turn it off.
- **Emotes:** the streamer's top 3–4 clip-farming emotes are looked up on StreamElements
  (hearts, greetings and bot commands are skipped). Moments where chat spams them rank
  highest. Override with `--emotes LOL,GIGACHAD,KEKW`. Twitch chat downloads automatically.

## 3. Common recipes

| I want to... | Add this |
|---|---|
| Only get clips where chat spams **W** | `--only-w` |
| Weigh W spam even more | `--w-weight 3` |
| Get more or fewer clips | `--top 15` (default 8) |
| Only keep strong moments | `--threshold 5` (default: no cutoff) |
| Scan just part of a long stream | `--range 2:00:00-4:30:00` |
| Rank from chat alone, without downloading video | `--chat-only` |
| Turn off captions (on by default) | `--no-captions` |
| All captions white, even for a second voice | `--no-speakers` |
| Spell a duo partner's / friend's name right | `--names Caedrel,Sykkuno` |
| Have Claude rank clips and write titles | `--ai` (see section 5) |
| Keep the video wide (16:9) | `--no-vertical` |
| Crop to the middle instead of a blurred background | `--layout crop` |
| Put clips in a different folder | `-o my_clips` |
| Give clips more lead-up | `--pre 15` (seconds before the peak, default 12) |
| Make clips shorter or longer | `--min-len 10 --max-len 30` (default 15–20) |

Example: the best 5 W moments from hours 2–4:
```
python -m autoclipper https://www.twitch.tv/videos/2951279204 --chat-file chat.json --only-w --top 5 --range 2:00:00-4:00:00
```

---

## 4. What the labels mean

| Label | Why it was picked |
|---|---|
| `W` | Chat flooded W, WWWW, W STREAMER, massive W... |
| `funny` | Chat spammed KEKW, LUL, OMEGALUL, LMAO, 💀 |
| `hype` | Chat spammed POG, CLIP IT, LETS GO, OMG, 🔥 |
| `loud` | The streamer got loud (audio only, no chat reaction) |

The **score** shows how far above normal the moment was for that stream. Anything above 10 is
a strong spike. `clips/highlights.json` has all the details for every clip.

---

## 5. Optional extras

**Captions** (on by default) use Whisper speech-to-text, which runs on your computer. The first
run downloads Whisper large-v3-turbo (about 1.6 GB), plus a 26 MB voice model that tells the
streamer apart from a second speaker. Each speech stretch is transcribed twice, in context and
on its own, so quiet voices on a call, people talking over each other, and swearing don't get
dropped. It takes about a minute per clip on a typical CPU. `--whisper small` is about 5x
faster but misses words.

**AI ranking (`--ai`)** sends each candidate's transcript and chat to Claude. Claude scores it
out of 10, tightens the start and end, writes a title, and throws out duds. This needs an
Anthropic API key from https://console.anthropic.com. Set it first:
- Windows: `setx ANTHROPIC_API_KEY "sk-ant-..."` (then reopen PowerShell)
- Mac: `export ANTHROPIC_API_KEY="sk-ant-..."`

The bot pulls 3× as many candidates as `--top` and keeps the best ones. Each candidate costs a
few cents.

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognized | Reinstall Python with "Add to PATH" ticked, or use `py` instead of `python` |
| `ffmpeg not found` | Reopen your terminal after installing; check with `ffmpeg -version` |
| "chat unavailable" on Twitch | Use the TwitchDownloaderCLI step and `--chat-file` |
| Clips start too late or early | Change `--chat-delay` (default 6; bigger chats lag more, try 8–10) |
| Clip download errors | Update yt-dlp: `python -m pip install -U yt-dlp` |
| Sub-only or deleted VOD | Can't be downloaded; use your own local copy |

---

## 7. Tips for clipping campaigns
- Check each campaign's rules for max length, captions, watermarks and which streams count.
- Always watch a clip before posting. The bot finds the moments; you're the editor.
- `--analyze-only` plus `review.md` is the fastest way to triage an 8-hour stream.
