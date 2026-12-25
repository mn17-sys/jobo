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
  The facecam is found automatically in every clip, so layout changes (lobby, dashboard) are
  followed. If several cams are on screen (squad streams), the streamer's own cam is the biggest
  one. Override with `--cam x,y,w,h` (fractions of the frame) or `--cam-side left`/`right`.
- **Cut exact moments yourself:** `python -m autoclipper.cut frames VOD sheet.jpg 1:02:03 1:05:00` shows the
  picture at those times; `python -m autoclipper.cut clip VOD out.mp4 cam:0.0,0.6,0.25,0.35:0.5 1:02:03-1:02:20`
  cuts it (several ranges are joined). Layouts: `--help`.
- **Transcribe a whole stream fast:** `python -m autoclipper.cut audio VOD a.wav`, then
  `python -m autoclipper.stt a.wav stream.txt` (about 4 minutes per hour of stream on 4 cores).
- **Check finished clips:** `python -m autoclipper.qc FOLDER` prints PASS, WARN or FAIL with the reason for each.
- **Captions for a finished clip (best quality):** `python -m autoclipper.subs draft CLIP.mp4
  --streamer theburntpeanut` writes `CLIP.subs.txt`: every line with its time, words and speaker
  (W white = streamer, B light blue, Y yellow), and a `?` on lines to check. Fix those, then
  `python -m autoclipper.subs burn CLIP.mp4 --hook "..."`. For a VTuber give `--cam` a box around the avatar.
- **Captions:** add `--captions` for word-by-word captions just under the facecam. The
  streamer on facecam is captioned in **white** and every other voice (Discord, duo
  partners) in **light blue**. The bot learns the streamer's voice from their own VOD.
  Change the colours with `--primary-color` / `--secondary-color` (a name or `#RRGGBB`), or
  turn this off with `--no-speakers`. Names in the stream title are used to spell names
  right; add more with `--vocab "Lacy, Ron, Clix"`.
- **Fix a caption word:** a `--captions` run saves each clip's text as `CLIP.subs.txt` next to the clip,
  and a copy without captions in `no_captions/`. Change the word, time or speaker letter in the text file, then
  `python -m autoclipper.subs burn CLIP.mp4`. That writes `CLIP_captions.mp4` in the same style (then
  `_captions_2`, ...) and never overwrites a clip. Don't rerun the whole command: that listens to everything again.
- **Redo one clip** (say, the wrong facecam) without searching the stream again: take its `start` and `end` from
  `highlights.json` and use `autoclipper.cut clip` above with the right `cam:x,y,w,h` (`--fps 60` for a 60 fps stream).
- **One run at a time:** two at once share the processor, so neither batch is ready sooner.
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
| Burn in TikTok-style captions | `--captions` |
| Keep swear words uncensored in captions | `--no-censor` (default: f*ck, sh*t...) |
| Spell names right in captions | `--names "Caedrel, Lacy"` (remembered per streamer) |
| Rank only on the combined score (no chat-spike picks) | `--spike-share 0` (default 0.4: 40% of clips go to the biggest chat-rate spikes, labeled `hype`, chat Nx normal) |
| Have Claude rank clips and write titles | `--ai` (see section 5) |
| Keep the video wide (16:9) | `--no-vertical` |
| Crop to the middle instead of a blurred background | `--layout crop` |
| Put clips in a different folder | `-o my_clips` |
| Give clips more lead-up | `--pre 12` (max seconds before the payoff, default 8; the clip still starts on the first line after that) |
| Old start/end cuts (fixed lead-up and hold) | `--loose-edges` |
| Make clips shorter or longer | `--min-len 10 --max-len 30` (default 15–20) |

Example: the best 5 W moments from hours 2–4, with captions:
```
python -m autoclipper https://www.twitch.tv/videos/2951279204 --chat-file chat.json --only-w --top 5 --range 2:00:00-4:00:00 --captions
```

---

## 3b. After a run: review, rate, post

Every run leaves these next to the clips:

- **review.html**: open it in a browser. One card per clip with thumbnails, times, score,
  why it was picked, a player, and a red warning if a check failed: no face in the facecam
  panel (wrong person or box), a frozen first frame, or a silent first second.
- **post.txt**: title options, hook-text ideas and hashtags for each clip. Hashtags are the
  game plus the streamer's campaign tags (set in `autoclipper/post.py`).
- **clips.csv**: what jobo knew about each clip (used when you rate them).

**Hook text** (big text in the middle for the first 2 seconds):
```
python -m autoclipper hook "clips/jasontheween_12-6-26/01_2-27-14_ww.mp4" "They actually did it"
```
This writes `..._hook.mp4` next to the clip. `--secs 3` keeps it up longer.

**Rate a batch** so jobo learns what you like (scores in clip order, 1-10):
```
python -m autoclipper rate "clips/jasontheween_12-6-26" 8 4 7.5 8 7
```
Leave the scores out and it asks one by one. Ratings go into `ratings.csv`. On the next run
jobo ranks kinds of moments you rate higher (say LOL over W spam) a bit higher, and a moment
you already rated on the same stream gets your actual score. You still get exactly the number
of clips you asked for.

**What jobo skips on its own now**
- Chat going "W 50" / "W SILKY" after gifted subs, bits or donations is not counted as hype
  (`--keep-gift-hype` turns this off).
- Clips frozen on a menu, dashboard or BRB screen for much of their length rank lower
  (`--no-look` turns this off).
- Clips are timed around the payoff: about 10 s of setup, at least 6 s after it, and longer
  while the reaction keeps going (up to 20 s).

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

**Captions (`--captions`)** use Whisper speech-to-text, which runs on your computer. The first
run downloads the large-v3 model (about 3 GB), the most accurate one. Use `--whisper small`
for speed. Speaker colours need `sherpa-onnx` (in requirements.txt); its 26 MB voice model
downloads on first use.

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
| `trun track id unknown, no tfhd` | Fixed: jobo now fetches the fMP4 init segment some Twitch VODs need |
| Sub-only or deleted VOD | Can't be downloaded; use your own local copy |

---

## 7. Tips for clipping campaigns
- Check each campaign's rules for max length, captions, watermarks and which streams count.
- Always watch a clip before posting. The bot finds the moments; you're the editor.
- `--analyze-only` plus `review.md` is the fastest way to triage an 8-hour stream.
- How cuts are timed (learned from Jason's Thor's hammer clip, which did best after starting
  3 s later): each clip starts on the first real line or play, not in the dead air before
  it, and ends ~3.5 s after the last big reaction so it sits (`--hold 4` for longer). Clips
  stay 15-20 s. `--loose-edges` brings back the old cuts.
