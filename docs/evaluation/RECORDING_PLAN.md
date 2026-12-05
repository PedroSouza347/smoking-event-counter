# Recording plan for additional sessions (issue #38)

The first 14 recordings (METHODOLOGY section 8.2) have no `eat` or `phone` labels, no noted lighting conditions, and a test split that has already been used. This plan adds sessions that fill those gaps. The general rules of METHODOLOGY section 6 still apply: frame recording only when explicitly enabled, only the participant in view, and recordings, labels and split file kept on the local computer.

## Target

| Split | Lighting labels | Negative labels | Must include | Lighting conditions |
| --- | ---: | ---: | --- | --- |
| `calibration` (new sessions) | at least 6 | at least 6 | `eat`, `phone` | at least two of `daylight`, `lamp`, `dim` |
| `test_2` | at least 6 | at least 6 | `eat`, `phone` | at least two of `daylight`, `lamp`, `dim` |

`smoking-counter dataset` shows how far the data is from this target.

## Sessions

Record on at least 2 different days, about 4 to 5 hours in total. Two kinds of session:

1. **Natural sessions** (30 to 60 minutes). Normal use of the desk: smoke as usual, and eat, drink and use the phone as usual. These give most of the `lighting` labels.
2. **Scripted confounder sessions** (15 to 20 minutes). The participant performs these actions on purpose, at a normal pace, with at least 30 seconds between them, and does **not** smoke:

   | Action | Label type | Times |
   | --- | --- | ---: |
   | Eat a snack with the hand (biscuit, fruit, sandwich) | `eat` | 3 |
   | Hold the phone at the mouth (call, voice message) | `phone` | 3 |
   | Drink from a cup or bottle | `drink` | 2 |
   | Touch the chin, lips or nose | `face_touch` | 2 |
   | Yawn or cough with the hand at the mouth | `yawn_cough` | 1 |
   | Use the lighter for something else, away from the mouth (for example a candle) | `other_flame` | 1 |

   Write `scripted` in `notes` for these labels.

Spread the sessions over the lighting conditions: daylight, evening with a lamp, and dim light; a strong backlight, if it happens, is noted as `backlight`. Each session has one main condition; if the light changes a lot during a session, note it in `notes` of the labels concerned.

## Split assignment

Assign each new session in `splits.csv` **right after recording it**, before labeling and before any evaluation, and write its lighting condition in the same row:

```csv
session_id,split,lighting
session_19_20261206-101500,calibration,daylight
session_20_20261206-210000,test_2,lamp
```

Put about one session in three in `test_2` (about 30% of the new hours), with at least one natural and one scripted session, and at least two lighting conditions. Sessions recorded before this plan keep their split; their `lighting` cell stays empty.

## After labeling

1. `smoking-counter dataset` until it reports nothing missing.
2. Recalibrate on the calibration split (`python scripts/calibrate.py`); the calibration split now contains the old and the new calibration sessions.
3. Evaluate `test_2` once: `smoking-counter evaluate --split test_2 --local reports/calibration/selected.yaml`.
4. Record the new data (aggregate numbers only) and the results in METHODOLOGY section 8.
