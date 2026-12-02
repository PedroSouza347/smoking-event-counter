# Methodology

> Status: outline. To be completed in issue #17.

## 1. Study Scope
Personal behavioral-measurement study. A single, consenting participant is observed while sitting at a computer. The measured quantity is the number of lighting events over time. This is not a medical device and does not provide diagnosis or treatment.

## 2. Event Definition
A lighting event is a short sequence within a configurable time window in which (a) a hand comes close to the mouth region and (b) a small, bright, high-saturation, flame-colored blob appears near the hand or mouth.

## 3. Pipeline
Phone camera stream, capture, software motion gate, MediaPipe landmarks, features and flame detection, event state machine, SQLite storage, analytics.

## 4. Features
Hand-to-mouth distance normalized by face size. Flame blob presence, area and brightness inside a hand/mouth region of interest.

## 5. Event State Machine
States, transitions, time window, debouncing and cooldown. Guarantee that one lighting action yields exactly one event.

## 6. Evaluation Protocol

The goal is to measure how well the counter detects lighting events, and how often it counts something that is not one, on recordings of the participant's normal use. The recordings are replayed offline through the same pipeline (#14), so thresholds can be calibrated on one part of the data (#15) and checked once on a held-out part.

### 6.1 Recording sessions

Recordings use the opt-in frame recording from #11. Put this in `configs/local.yaml` only for the recording sessions, and remove it afterwards:

```yaml
privacy:
  privacy_mode: false
  record_frames: true
```

Then record with the normal command, for example `smoking-counter run`. Each run writes one video, `recordings/session_<id>_<YYYYmmdd-HHMMSS>.mp4`, at the capture resolution and frame rate (640x480, 15 FPS). Its file name without `.mp4` is the **session id** used in the label file. Check the file size after the first session to plan disk space; several hundred megabytes per hour are to be expected.

| Requirement | Minimum |
| --- | --- |
| Total recorded time | **5 hours** |
| Session length | 30 to 60 minutes (shorter sessions are fine for scripted actions) |
| Lighting actions (`lighting`) | **20** |
| Negative hand-to-mouth actions (all negative types together) | **20**, with at least 3 of each of `drink`, `eat`, `phone` and `face_touch` |
| Different days | at least 3 |

**Conditions to vary across sessions**, so the data covers normal use:

- Lighting: daylight, evening with a desk or ceiling lamp, dim light. Note a strong backlight (window behind the participant) as a separate condition.
- Camera distance: the normal position (face about 80 to 100 px wide in the image, see [PHONE_CAMERA_SETUP.md](PHONE_CAMERA_SETUP.md)) and a farther one (face about 60 px wide).
- Clothing and background: at least two different backgrounds or shirt colors, including one orange or red object in view.
- Lighter: the usual flint lighter. Matches, if used, are labeled `lighting` as well.

**Natural and scripted actions.** Most lighting actions should be natural (smoking as usual). To reach the minimum numbers faster, scripted sessions are allowed: the participant performs the actions on purpose, at a normal pace, with pauses of at least 30 seconds between them. Mark scripted actions in `notes`.

**Negative actions** are hand-to-mouth or flame-like actions that must **not** be counted: drinking from a cup or bottle, eating, holding the phone near the mouth, touching the face or chin, yawning or coughing with the hand at the mouth, and other light sources or flames that are not lighting a cigarette (for example a lit screen or a candle).

### 6.2 Labeling format

Labels are written in a CSV file, by reviewing each video locally in a video player that shows the playback position. Templates: [`evaluation/labels_template.csv`](evaluation/labels_template.csv) and [`evaluation/splits_template.csv`](evaluation/splits_template.csv). Keep the real files next to the videos, in `recordings/labels.csv` and `recordings/splits.csv` (git-ignored).

| Column | Content |
| --- | --- |
| `session_id` | Video file name without `.mp4`, e.g. `session_12_20261203-201500` |
| `event_start` | Video position where the action starts, `H:MM:SS`, `MM:SS` or seconds (decimals allowed) |
| `event_end` | Video position where it ends (not before `event_start`) |
| `type` | `lighting`, or a negative type: `drink`, `eat`, `phone`, `face_touch`, `yawn_cough`, `other_hand_to_mouth`, `other_flame` |
| `notes` | Free text: `natural` or `scripted`, conditions, anything unusual. Must not identify other people. |

Labeling rules:

- **One `lighting` label per cigarette.** It starts when the hand with the lighter reaches the face and ends when the flame goes out for the last time. Several flame attempts for the same cigarette are one label.
- A negative label covers the time the hand (or the object) is at the mouth.
- Label every lighting action in the video. Label negative actions when they are clear; unlabeled time counts as "nothing happening".
- If an action is not clearly visible (out of frame, fully covered), still label it and write `not visible` in `notes`. It stays in the data: a missed event is a real miss.

The label and split files are validated by `smoking_counter.evaluation.load_labels` and `load_splits`, which report the file and line of any error.

### 6.3 Matching rule

A predicted event at video time *t* matches a `lighting` label when

    event_start - 2 s  <=  t  <=  event_end + 5 s

The 2 s before the start allow for labeling imprecision; the 5 s after the end allow for the confirmation delay of the state machine. Matching is one-to-one, in time order: each label matches at most one prediction, and each prediction at most one label.

- **True positive (TP):** a prediction matched to a `lighting` label.
- **False negative (FN):** a `lighting` label without a matched prediction.
- **False positive (FP):** any other prediction, including a second prediction for an already matched label. FPs inside a negative label are also counted per negative type, to see which actions cause them.

Metrics are defined in section 7 and computed by `smoking-counter evaluate` (#14). False positives per hour use the total recorded duration.

### 6.4 Calibration and test split

The split is by **session**, never inside a session, because frames of the same session are strongly correlated.

1. Assign each session to `calibration` or `test` in `splits.csv` **before** running any evaluation, and do not change it afterwards.
2. Put about 30% of the recorded hours in `test`, with at least 6 `lighting` and 6 negative labels, and at least one session of each lighting condition.
3. Use only the calibration sessions to choose thresholds (#15).
4. Evaluate the chosen configuration on the test sessions **once**, and report that result. If the configuration is changed after looking at test results, the test result is no longer unbiased and this must be stated.

`smoking-counter evaluate` enforces step 4: it evaluates the calibration split by default, and after the first `--split test` run it writes `.test_split_evaluated.json` next to `splits.csv` and refuses another test run unless `--allow-retest` is given. A report from such a re-run carries a note that it is not an unbiased estimate.

### 6.5 Storage and deletion of recordings

- Recordings exist only when frame recording is explicitly enabled; see [PRIVACY.md](PRIVACY.md).
- Videos, `labels.csv` and `splits.csv` stay in `recordings/`, which is git-ignored. They are never committed, uploaded or attached to issues. Reports contain only aggregated numbers.
- Only the participant may appear in the recordings. If another person enters the frame, stop the recording and delete that video, or delete the part before labeling.
- After calibration and the final test (#15) are documented, delete the videos. Keep `labels.csv` and `splits.csv` only if they contain no personal notes.

## 7. Metrics

`smoking-counter evaluate` replays each recording through the same pipeline as the live `run` command (`smoking_counter.pipeline`), with frames timestamped by their position in the video. Each confirmed event is a prediction at the video time of the frame that confirmed it. Predictions are matched to labels with the rule of section 6.3, and then:

| Metric | Definition | Undefined when |
| --- | --- | --- |
| Precision | TP / (TP + FP) | there is no prediction |
| Recall | TP / (TP + FN) | there is no `lighting` label |
| F1 | 2 TP / (2 TP + FP + FN), the harmonic mean of precision and recall | there is no prediction and no label |
| False positives per hour | FP / recorded hours | nothing was recorded |

- The recorded hours are the total duration of the evaluated videos (frame count / frame rate), not the time between the first and last event. A session with no events still adds its hours.
- Totals add up TP, FP, FN and hours over sessions before computing the ratios (micro-average).
- False positives are also counted by cause: the type of the negative label they fall in, `lighting_duplicate` for a second prediction for the same lighting action, or `unlabeled`.
- Undefined values are written as `null` in JSON and `-` in Markdown, never as 0.

Matching and metrics are pure functions (`smoking_counter.evaluation.match_session`, `Metrics`) tested against hand-computed values.

## 8. Threshold Calibration
Procedure and results. See issue #15.

## 9. Limitations
Camera placement, lighting, occlusion, non-flame light sources, electronic lighters, single-participant data.

## 10. Reproducibility
Configuration files, software versions and commands used to produce the reported results.
