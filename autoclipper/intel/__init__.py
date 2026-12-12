"""Stream intelligence: watch creators, find clip candidates in live streams and VODs,
queue them for human review, and learn from what gets approved and what performs.

jobo (the rest of this package) finds and cuts moments; this layer adds the watchlist,
live/VOD discovery, a candidate database, a review queue and the feedback loop. Claude is
the judgement layer: it reads evidence packets (transcript + frames + signals) for the
few candidates worth it, never the whole stream. Nothing here posts anything anywhere."""
