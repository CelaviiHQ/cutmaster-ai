# Plan report: Ep02 (run abcdef012345)

> **NOT VERIFIED.** Some of this plan was not checked or does not match; see Not verified and Needs a human below.

_The source timeline is not modified; the cut lands on a new timeline._

- Lifts: **4**, about **11.9 s** removed
- Largest lifts: 0:30.0 (8.0s silence), 0:10.0 (2.5s restart), 1:00.0 (1.0s pause), 0:04.0 (0.4s filler)
- Director picks: 1
- Source timeline unchanged by the build: yes

## What changes

| Time | Length | Kind | Confidence | Why |
| --- | --- | --- | --- | --- |
| 0:04.0 to 0:04.4 | 0.40 s | filler | high | filler: um |
| 0:10.0 to 0:12.5 | 2.50 s | restart | medium | restart: we are going |
| 0:30.0 to 0:38.0 | 8.00 s | silence | medium | dead space 8.0 s |
| 1:00.0 to 1:01.0 | 1.00 s | pause | low | long pause after a comma |
| 1:10.0 to 1:10.3 | 0.30 s | pause | high | cut moved into the gap |

## Deliberately left alone

- **false start at 55.2 s**: inside a quoted line
- **false_start at 0:50.0 (0.60s)**: single-word repeat

## Not verified

- **silence gate calibration**: no audio was extracted
- **handles of segment 3 (B002)**: the source clip's length (Frames) could not be read
- **that the placements survive a save**: durability not checked: untitled project

## Needs a human

- **marginal gate for silence at 0:30.0**: gate separated by 9 dB, under the 12 dB floor
- **low-confidence false_start at 0:50.0 (0.60s, flag)**: single-word repeat
- **low-confidence pause at 1:00.0 (1.00s, remove)**: long pause after a comma
- **handles of segment 0 (A001)**: 0 frames of head, 500 of tail; under the picture floor (head)
- **execution accounting**: PLACED COUNT DISAGREES WITH THE PLAN: video 1 planned 9, placed 8
- **execution warning**: source timeline changed since analysis

## What this report does not judge

- Fluency is not performance: take fluency measures how smoothly words come out, not how well they are delivered.
- Relevance was not re-scored: what the Director chose to keep is its editorial call; this report does not re-judge what belongs in the cut.
- Not analysed is not clean: every item under Not verified was not checked, and says why.
