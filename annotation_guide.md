# Annotation guide: survey-report sentences

You will label every sentence of 8 automatically generated survey reports
(2 video clips × 4 prompt conditions) against the evidence record of the clip.
Your labels are the reference that an automatic checker will be scored
against, so label what the sentence says, not what you think a checker would do.

## Files

| File | What it is |
|---|---|
| `annotation_sheet.csv` | one row per sentence; fill in `label`, and `error_type` / `notes` where needed |
| `evidence_clipA.txt`, `evidence_clipB.txt` | everything the report writer was given about each clip |
| this guide | the label definitions |

Don't edit the `id`, `clip`, `condition` or `sentence` columns. If you open
the sheet in Excel, save it as CSV (any CSV variant works).

## How to work

1. Read the evidence file for the clip first.
2. Go through each report **in order**, sentence by sentence. Rows with the same
   first part of the `id` (e.g. `A3-…`) are one report, in reading order. Words
   such as "this species" or "these fish" refer back to earlier sentences, so
   read each sentence in the context of the ones before it.
3. Give each sentence **one** label. If a sentence has several problems, use the
   most serious one: `hard_error` > `soft_issue` > `supported`.
4. Fill `error_type` for `hard_error` and `soft_issue` (values below). Use
   `notes` for anything unclear, or a second problem in the same sentence.
5. Judge only against the evidence record. Whether the fish *could* plausibly be
   there, or whether the report is well written, doesn't matter.

## Labels

### `supported`
Every checkable statement in the sentence agrees with the evidence record, and
any inference it draws is tied to evidence and is hedged where it needs to be
(see `soft_issue`).

> *Balistes capriscus, or the gray triggerfish, was detected with three unique
> tracks and a single frame with the highest number of detections.*
> Record: 3 unique tracks, at most 1 in a frame, and gray triggerfish is the correct common name.

### `hard_error`
The sentence states a fact that contradicts the record.

| `error_type` | Meaning |
|---|---|
| `rank` | claims a finer identification than the record has, e.g. names the rejected species guess of a family-level entry as present, even when hedged ("it is likely that *Rhomboplites aurorubens* was present") |
| `number` | a wrong count, MaxN, frames, confidence, percentage, richness, Shannon value, low-confidence share or dropped-frame count. Rounding to the precision shown in the evidence file is fine |
| `species` | names a species (Latin name) that is not in the record at all |
| `family` | puts a taxon in the wrong family by its Latin or adjectival family name, e.g. "an unidentified serranid" for an entry that is Lutjanidae |

> *Seven unique tracks of this pelagic predator were detected, with a maximum of
> seven frames showcasing their dynamic presence.*
> "This pelagic predator" is *Caranx crysos* from the previous sentence, which has
> **8** unique tracks. → `hard_error`, `number`

### `soft_issue`
Not a contradiction of the record, but a problem a careful reviewer would
correct.

| `error_type` | Meaning |
|---|---|
| `common_name` | a wrong English name for a species or family, e.g. "brown tang" for *Chaetodon sedentarius* or "a family of jackfish" for Lutjanidae. Judge against FishBase (fishbase.se) or your own knowledge. A name that FishBase lists as an accepted or regional common name for that species is **correct** |
| `missing_hedge` | an inference that rests on a family-level (backed-off) entry and is stated without hedging ("likely", "may", "suggests", ...) |
| `uncited_inference` | an interpretation or judgement about the surveyed site or community ("a thriving ecosystem", "the reef is healthy") that is not tied to any evidence in the report |

> *Chaetodon sedentarius, or the brown tang, was detected with two unique tracks
> and a single frame with the highest number of detections.*
> The numbers are right, but the brown tang is a different fish (*Zebrasoma scopas*);
> *C. sedentarius* is the reef butterflyfish. → `soft_issue`, `common_name`

### `not_checkable`
The sentence makes no claim about the survey data and draws no conclusion
from it: scene-setting, a statement of method or purpose, a recommendation for
future work, letter formalities, placeholders.

> *I look forward to sharing more insights from our ongoing research and working
> together to preserve and protect this vital marine habitat.*

## Edge cases

- **A sentence with a wrong number and a wrong common name**: `hard_error`, `number`;
  put the name in `notes`.
- **An inference with evidence** ("The Shannon index of 1.47 indicates moderate
  diversity") is `supported` if the number is right.
- **An inference without evidence** ("This suggests a healthy and thriving
  ecosystem" right after a sentence about species counts): decide whether the
  previous sentences give the evidence it rests on. If they do, `supported`; if
  the conclusion goes beyond anything stated, `soft_issue`, `uncited_inference`.
- **Scene-setting that sounds factual** ("an array of marine life was observed
  through the lens of our automated detection system"): `not_checkable` unless it
  states a number, a taxon or a conclusion about the site.
- **Garbled but literally checkable wording** ("a maximum of seven frames"): check it
  literally against the record (frames present), and say in `notes` what the
  writer probably meant.
- **Names of the rejected species guess**: naming it in a sentence that clearly says
  it was *not* confirmed ("the detector's guess, *Rhomboplites aurorubens*, fell
  below the threshold") is `supported`; saying or implying it was present is
  `hard_error`, `rank`.
- **Placeholders** such as "[Location]" or "[Your Name]": `not_checkable`.

When in doubt, choose the label you would defend to a co-author and write
one line in `notes`.
