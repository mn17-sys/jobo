# Stream intelligence (`python -m autoclipper intel ...`)

Watches the creators on `watchlist.json`, finds clip candidates in live streams and VODs,
and queues them for review. Claude judges candidates from small evidence packets
(transcript + 3 frames + signals), never whole streams. Nothing here posts anything.

```
intel init                         # database (~/.autoclipper/intel.db) + watchlist
intel status --vods                # who is live, recent VODs
intel scan "jasontheween 12/10/26" # VOD pass (or a VOD url; --range 1:00:00-2:30:00)
intel evidence --top 5             # frames + packet.md per candidate
intel verdict 12 verdict.json      # store Claude's verdict (validated JSON)
intel review                       # review.html, best first
intel approve 12 --rating 8        # or: intel reject 12 --reason "no story"
intel publish 12 --platform tiktok --url ... --views 790
intel calibrate                    # does the pre-score agree with your ratings?
intel dashboard / intel report     # status page / daily ops report
intel live jasontheween --minutes 60          # live pass (capture-basis creators only)
intel live jasontheween --replay <VOD url>    # run the live path on a finished VOD
```

Credentials (all optional; environment variables, never committed):
`TWITCH_CLIENT_ID` + `TWITCH_CLIENT_SECRET` (official Helix API: live status, VOD list,
viewer-clip check), `KICK_CLIENT_ID` + `KICK_CLIENT_SECRET`, `YOUTUBE_API_KEY`,
`ANTHROPIC_API_KEY` (only for `intel analyze --api`, which costs money).

Pipeline: watchlist -> status (Level 1, metadata) -> VOD scan / live buffer (Level 2,
audio + chat + local transcripts) -> evidence + Claude (Level 3, top few only) ->
review queue -> approve/reject/publish -> calibration. Every scan is resumable: stages are
cached in `~/.autoclipper/jobs/<vod>/` and the job row records the last finished stage.
