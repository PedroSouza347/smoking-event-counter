# Methodology

This document describes what the counter measures, how it works, how it is evaluated and what its limits are. It describes the implemented behavior; the code and the default configuration (`configs/default.yaml`) are the reference, and a test (`tests/test_docs.py`) checks that the parameter table in section 3.2 matches the defaults.

## 1. Study Scope

- **Purpose.** A personal behavioral-measurement study: one consenting participant (the user) wants an objective, time-stamped count of how often they light a cigarette while sitting at their computer, without logging it by hand.
- **Measured quantity.** The number of lighting events over time, and the hours during which the camera was observing, so that counts can be compared as events per observed hour, per day or per hour of day.
- **Setting.** The participant sits at a desk facing a smartphone camera placed about 50 to 100 cm away (see [PHONE_CAMERA_SETUP.md](PHONE_CAMERA_SETUP.md)). Only that person should be in view.
- **Outside the scope.** Smoking away from the desk, cigarettes lit outside the camera view, and how much of each cigarette is smoked. A lighting event is a proxy for "a cigarette was started", not a measure of consumption or exposure.
- **Not a medical device.** The tool does not diagnose, treat or prevent any condition, and its counts are estimates that contain errors (section 9). It makes no judgment about the behavior it measures.

## 2. Event Definition

A **lighting event** is one action of lighting a cigarette at the desk: the hand holding a lighter comes to the mouth and a flame appears there. Operationally, an event is counted when, within a short time window:

1. a hand is near the mouth (a fingertip or the palm center within `events.max_hand_distance` face widths of the mouth center), and
2. a small, bright, flame-colored blob is seen near the mouth or a hand near the face, on at least `events.min_flame_frames` frames of one flame (short gaps allowed).

Several flame attempts for the same cigarette (the lighter goes out and is struck again) are **one** event: after an event, nothing is counted for `events.cooldown_s` seconds. This is also the labeling rule (section 6.2).

## 3. Pipeline

### 3.1 Stages

Each frame goes through the stages below, in memory. The same code (`smoking_counter.pipeline.Pipeline`) is used by the live `run` command and by the offline `evaluate` command.

1. **Capture** (`capture.py`). The phone streams MJPEG or RTSP over the local Wi-Fi (DroidCam or IP Webcam). A reader thread keeps only the newest frame, so latency does not build up, and output is limited to `capture.target_fps` (15) at 640x480. A stalled or broken stream is reopened every `capture.reconnect_interval_s`. A video file can be used instead; its frames are timestamped by their position in the video.
2. **Motion gate** (`motion_gate.py`). The frame is reduced to 160 px wide, converted to gray and blurred, and compared with a background model (MOG2 by default). If at least `motion_gate.motion_threshold` (1%) of the pixels changed, the gate opens, and it stays open for `motion_gate.hold_s` after the motion stops. Landmark detection runs only when the gate is open **or** a hand was near the face within the last `hold_s` seconds (`InferenceScheduler`): a hand held still at the mouth, the key moment of a lighting action, changes almost no pixels.
3. **Landmarks** (`landmarks.py`). MediaPipe Hand Landmarker (21 points per hand, up to 2 hands) and Face Landmarker (478 points), in VIDEO mode, on the CPU. Only a few face points are used: the lip centers and mouth corners (mouth center) and the cheek edges 234 and 454 (face width).
4. **Features** (`features.py`): hand-to-mouth distance, section 4.1.
5. **Flame detection** (`flame.py`): section 4.2.
6. **Event state machine** (`event_fsm.py`): section 5.
7. **Storage** (`storage.py`). Each event is written to a local SQLite database with its UTC and local time, confidence and a few numbers (see [PRIVACY.md](PRIVACY.md), section 2). Each run is a session with its start, end and a heartbeat every 30 s, so the observed hours are known even after a crash.
8. **Analytics** (`analytics.py`). Counts per day or hour of day, observed hours and events per observed hour, CSV and charts (`smoking-counter analyze`).

Measured cost on the development computer (CPU only, live phone stream, 640x480): motion gate about 1 ms, hand and face landmarks 19 to 26 ms, flame detection 0.5 to 1.4 ms per frame; the pipeline kept 15 FPS. With the gate, CPU use with a static scene was 71% lower than with landmark detection on every frame (12% versus 42%).

### 3.2 Default parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `capture.target_fps` | 15 | Frames processed per second |
| `motion_gate.method` | mog2 | Background model |
| `motion_gate.motion_threshold` | 0.01 | Fraction of changed pixels that opens the gate |
| `motion_gate.hold_s` | 1.0 | Seconds the gate (and inference near the face) stays on |
| `features.hand_to_mouth_threshold` | 0.6 | "Hand at mouth" distance, face widths (log and overlay only) |
| `features.smoothing_window` | 3 | Frames in the median of the distance |
| `features.face_memory_s` | 0.5 | Seconds a hidden face is remembered |
| `flame.min_blob_area` | 4 | Smallest flame blob, pixels |
| `flame.max_blob_area` | 1500 | Largest flame blob, pixels |
| `flame.core_value` | 245 | Brightness (V) of the white flame core |
| `flame.min_peak_value` | 240 | Brightest pixel of a blob must reach this V |
| `flame.min_color_fraction` | 0.2 | Share of flame-colored pixels in a blob |
| `flame.min_fill_ratio` | 0.3 | Blob area / bounding box area |
| `flame.roi_face_widths` | 1.0 | Half size of the search square around the mouth, face widths |
| `events.max_hand_distance` | 1.0 | Hand-to-mouth distance that counts for an event, face widths |
| `events.event_window_s` | 3.0 | Seconds between hand near the mouth and flame |
| `events.min_flame_frames` | 2 | Flame frames needed (debouncing) |
| `events.max_flame_gap_s` | 0.5 | Longest gap inside one flame, seconds |
| `events.cooldown_s` | 30.0 | Seconds after an event during which nothing is counted |

The flame color range (`flame.hsv_ranges`) is H 0 to 30, S at least 150 and V at least 220. These are the calibrated values (section 8.2): calibration changed `flame.hsv_ranges` (before: H 0 to 35, S at least 120, V at least 200), `events.min_flame_frames` (before: 3) and `events.cooldown_s` (before: 60 s).

## 4. Features

### 4.1 Hand-to-mouth distance

For each hand, the reference points are the five fingertips and the palm center (mean of the wrist and the four finger bases). The distance is

    d = min over hands and reference points of |point - mouth center| / face width

so it does not depend on how far the participant sits from the camera. `d = 0` means a point is on the mouth; `d = 1` means one face width away.

- **Smoothing.** The median of the last 3 valid values, dropping values older than 1 s, so one bad landmark frame does not change the result.
- **Face memory.** A hand at the mouth can hide the face. If the face is missing but a hand is visible, the last face is reused for up to 0.5 s.
- **Hysteresis (log and overlay only).** "Hand at mouth" starts at `d <= 0.6` and ends above `0.6 x 1.25`. This drives the `approach #N` log and the overlay, not the event rule.

The event rule uses the smoothed distance with the looser `events.max_hand_distance` (1.0): the hand that holds the lighter sits below the cigarette tip, and live trials measured 0.13 to 0.73 face widths while lighting.

### 4.2 Flame blob

A lit lighter appears on camera as a small blob with an overexposed, almost white core and a yellow-orange rim.

1. **Search region.** The smallest box that contains a square of plus or minus `flame.roi_face_widths` face widths around the mouth and the box of each hand within 1.5 face widths of the mouth (with a margin of 0.5 face widths). Without a face, the boxes around the visible hands are used. Lamps, screens and orange objects outside this region are ignored.
2. **Candidate pixels.** In HSV, a pixel is a candidate if it is flame-colored (H 0 to 30, S at least 150, V at least 220 by default) or very bright (V at least 245, the white core).
3. **Blob filters.** Connected groups of candidates are kept if their area is 4 to 1500 px, their brightest pixel reaches V 240, at least 20% of their pixels are flame-colored (rejects white glare on glasses, teeth or walls) and they fill at least 30% of their bounding box (rejects thin lines and edges).
4. **Confidence.** The mean of three scores in [0, 1]: brightness (peak V from 240 to 255), color (color fraction, 1 at 0.6 or more) and compactness (fill ratio, 1 at 0.6 or more). The blob with the highest confidence is used.

## 5. Event State Machine

The state machine (`LightingEventFSM`) turns the per-frame distance and flame values into events. It has no clock of its own: it uses only the frame timestamps, so the same frames always give the same events.

| State | Meaning |
| --- | --- |
| `IDLE` | No recent hand near the mouth and no flame |
| `HAND_NEAR` | The hand was near the mouth within the event window, no flame yet |
| `CANDIDATE` | A flame is in progress but not confirmed (too short, or no hand near the mouth in the window) |
| `COOLDOWN` | An event was just counted; all signals are ignored |

Rules:

- **Flame run.** Flame frames with gaps of at most `max_flame_gap_s` (0.5 s) form one run; a longer gap starts a new run. A run that ended with fewer than `min_flame_frames` (2) frames is dropped, so a single-frame spike never counts.
- **Co-occurrence.** An event is confirmed on the first frame where the run has at least `min_flame_frames` frames and the hand was within `max_hand_distance` of the mouth within `event_window_s` (3 s) before, during or after the run (the hand may come back to the mouth just after the first flame).
- **Cooldown.** After an event, nothing is counted for `cooldown_s` (30 s). Relighting the same cigarette within 30 s therefore gives one event; two cigarettes lit less than 30 s apart give one event too (section 9).
- **Event confidence.** The mean of the best flame confidence of the run, the run length (1 at twice the minimum frames) and the hand closeness (`1 - distance / max_hand_distance`).

Each event also stores its duration, flame frames, best flame confidence, flame area and smallest hand distance, for later analysis.

**Development trials.** During development the pipeline was tried live with the phone camera, in short scripted trials that are **not** the evaluation of section 6: 10 lighter flames at the mouth gave 10 flame detections and 10 events, one per flame; 10 drinking and hand-to-mouth actions without a flame gave 0 events; 5 minutes of normal use without lighting gave no flame; three lightings at 10 s, 30 s and 85 s gave 2 events (the relight at 30 s fell in the cooldown, then 60 s). These trials only show that the mechanism works in the development setting; the measured accuracy comes from sections 6 to 8.

## 6. Evaluation Protocol

The goal is to measure how well the counter detects lighting events, and how often it counts something that is not one, on recordings of the participant's normal use. The recordings are replayed offline through the same pipeline (#14), so thresholds can be calibrated on one part of the data (#15) and checked once on a held-out part.

### 6.1 Recording sessions

Recordings use the opt-in frame recording from #11. Put this in `configs/local.yaml` only for the recording sessions, and remove it afterwards:

```yaml
privacy:
  privacy_mode: false
  record_frames: true
```

Then record with the normal command, for example `smoking-counter run`. Each run writes one video, `recordings/session_<id>_<YYYYmmdd-HHMMSS>.mp4`, at the capture resolution and frame rate (640x480, 15 FPS). Its file name without `.mp4` is the **session id** used in the label file. Next to it, `<session id>.times.csv` holds the real capture time of every frame, because the phone can deliver fewer than 15 frames per second and the video then plays faster than real time. Keep the two files together. Check the file size after the first session to plan disk space; several hundred megabytes per hour are to be expected.

| Requirement | Minimum |
| --- | --- |
| Total recorded time | **5 hours** |
| Session length | 30 to 60 minutes (shorter sessions are fine for scripted actions) |
| Lighting actions (`lighting`) | **20** |
| Negative hand-to-mouth actions (all negative types together) | **20**, with at least 3 of each of `drink`, `eat`, `phone` and `face_touch` |
| Different days | at least 3 |

**Conditions to vary across sessions**, so the data covers normal use:

- Lighting: daylight, evening with a desk or ceiling lamp, dim light. Note a strong backlight (window behind the participant) as a separate condition. Write the condition of each session in the `lighting` column of `splits.csv` (section 6.2).
- Camera distance: the normal position (face about 80 to 100 px wide in the image, see [PHONE_CAMERA_SETUP.md](PHONE_CAMERA_SETUP.md)) and a farther one (face about 60 px wide).
- Clothing and background: at least two different backgrounds or shirt colors, including one orange or red object in view.
- Lighter: the usual flint lighter. Matches, if used, are labeled `lighting` as well.

**Natural and scripted actions.** Most lighting actions should be natural (smoking as usual). To reach the minimum numbers faster, scripted sessions are allowed: the participant performs the actions on purpose, at a normal pace, with pauses of at least 30 seconds between them. Mark scripted actions in `notes`.

A plan for the additional sessions of issue #38, with scripts for the confounding actions, is in [`evaluation/RECORDING_PLAN.md`](evaluation/RECORDING_PLAN.md).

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

The split file assigns each session to a split (section 6.4) and records its lighting:

| Column | Content |
| --- | --- |
| `session_id` | As in the label file |
| `split` | `calibration`, `test` or `test_2` |
| `lighting` | Optional column: `daylight`, `lamp`, `dim` or `backlight`, the main condition of the session. Empty when it was not noted. |

The label and split files are validated by `smoking_counter.evaluation.load_labels` and `load_splits`, which report the file and line of any error.

**Video position and real time.** Labels and predictions are video positions, as a player shows them. When a recording has a frame times file, the pipeline runs on the real capture times, so its time windows, the cooldown and the observed hours are those of the live run. The match window below is applied to video positions. Recordings made before this file existed use the frame rate instead: where frames were missing, their observed time is too short and their FP per hour too high.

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
5. Once the `test` split has been evaluated, new held-out sessions go to a second test split, `test_2`, with the same rules. Sessions already assigned keep their split: the used `test` sessions are not moved into calibration, and its reported results stay as they are.

`smoking-counter evaluate` enforces step 4 for each test split: it evaluates the calibration split by default, and after the first `--split test` run it writes `.test_split_evaluated.json` next to `splits.csv` and refuses another test run unless `--allow-retest` is given (for `test_2`, the file is `.test_2_split_evaluated.json`). A report from such a re-run carries a note that it is not an unbiased estimate. When the split file gives lighting conditions, the report adds totals per condition.

`smoking-counter dataset` prints, per split, the number of sessions, recording days and hours, the labels per type and the sessions per lighting condition, and lists what is still missing against steps 2 and 5 and section 6.1: at least 6 `lighting` and 6 negative labels per split, and at least one `eat` and one `phone` label in each. A test split that has already been evaluated cannot change and is not checked. It prints counts only and runs no detection, so it can be used before any evaluation.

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

### 8.1 Procedure

Thresholds are chosen on the **calibration split only** with a grid search, `scripts/calibrate.py` (code in `smoking_counter.calibration`):

```bash
python scripts/calibrate.py                                   # grid: configs/calibration_grid.yaml, cap 0.5 FP/h
python scripts/calibrate.py --grid my_grid.yaml --fp-cap 0.5
```

1. **Searched values.** `configs/calibration_grid.yaml` lists the values tried for flame color (HSV ranges), blob area limits, `events.max_hand_distance`, `events.event_window_s`, `events.min_flame_frames` and `events.cooldown_s`; every combination is a trial (1,458 with the default grid). Each list contains the current default. `features.hand_to_mouth_threshold` is not searched: it only drives the "approach" log and the debug overlay; the hand distance that decides an event is `events.max_hand_distance`.
2. **Two stages.** Each calibration recording is read once: motion gate, landmarks and hand-to-mouth distance run with the base configuration, and the flame detector runs for every flame setting of the grid. Only per-frame numbers are kept (cached in `reports/calibration/cache/`, git-ignored). Each trial then replays these numbers through the event state machine, which takes seconds. A test checks that the replay gives exactly the events of a full pipeline run for every setting.
3. **Selection.** The trial with the highest F1 among those with at most 0.5 false positives per hour; ties go to fewer false positives per hour, then higher recall, then fewer changes from the current configuration (so the current values stay when the data cannot tell settings apart), then the earlier grid entry. If no trial meets the cap, the same order is applied to all trials (highest F1, then fewest false positives per hour, and so on) and the report says the cap was not met. Until the first calibration (section 8.2) the fallback was the trial with the fewest false positives per hour; it was changed because on the real data that trial missed one lighting in three to save two false positives in four hours.
4. **Outputs** in `reports/calibration/` (git-ignored, aggregated numbers only): `calibration.md` (summary and top trials), `trials.csv` (every trial) and `selected.yaml` (the chosen values as an override file).
5. **Final test, once** (section 6.4), with the base configuration plus the chosen values:

   ```bash
   smoking-counter evaluate --split test --local reports/calibration/selected.yaml
   ```

6. **Adopt the values.** Copy the chosen values into `configs/default.yaml` and record the results below.

The target is F1 >= 0.85 and at most 0.5 false positives per hour on the test split. If it is not reached, the shortfall is reported here with an analysis of the errors (false positives by labeled action, missed lightings and their notes).

### 8.2 Results

**Data.** 14 recordings on 3 days (2 to 4 December 2026), 5.74 hours, 640x480 at 15 FPS, one participant at one desk. Labels: 51 `lighting` and 61 negative actions (41 `face_touch`, 11 `drink`, 9 `other_flame`), all natural. Split by session (section 6.4): calibration 11 sessions, 4.06 h, 37 lightings and 49 negatives; test 3 sessions (2 days), 1.68 h, 14 lightings and 12 negatives. Deviations from section 6.1: there are no `eat` or `phone` labels, and the lighting conditions were not noted per session.

**Calibration split** (1,458 trials, code at commit `49fdf95`):

| Setting | TP | FP | FN | Precision | Recall | F1 | FP/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous defaults | 29 | 14 | 8 | 0.674 | 0.784 | 0.725 | 3.45 |
| Fewest FP/h (previous fallback) | 24 | 4 | 13 | 0.857 | 0.649 | 0.738 | 0.99 |
| **Chosen: highest F1** | **29** | **6** | **8** | **0.829** | **0.784** | **0.806** | **1.48** |

No trial met the cap of 0.5 FP/h (the fewest was 4 false positives, 0.99 FP/h). The previous fallback rule picked the setting with the fewest false positives, which missed 13 of 37 lightings. The participant chose the highest-F1 setting instead, before any test result was seen, and the fallback rule was changed to match (section 8.1). 27 trials tie on F1 and FP/h; the tie-break kept the most previous defaults. The chosen values, now in `configs/default.yaml`: flame color H 0 to 30, S at least 150, V at least 220; `events.min_flame_frames` 2; `events.cooldown_s` 30 s; all other values unchanged. The shorter cooldown matters because the calibration data has lightings 19 s, 24 s and 55 s apart.

**Test split.** The chosen configuration (configuration hash `03f1322fa5442ad1`) was evaluated with `smoking-counter evaluate --split test --local <chosen values>`:

| Run | Labels | TP | FP | FN | Precision | Recall | F1 | FP/h |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, first and only blind run | as first labeled | 11 | 7 | 3 | 0.611 | 0.786 | 0.688 | 4.17 |
| 2, re-run (`--allow-retest`) | lighting start times revised | 14 | 4 | 0 | 0.778 | 1.000 | 0.875 | 2.38 |

**Label revision.** Run 1 showed that every label was exactly 3.0 s long: the labeling tool placed the start 3 s before the key press when no start was marked, and the key was often pressed late. In one test session, each of the 3 missed lightings had a predicted event 6 to 8 s before the labeled start, just outside the 2 s tolerance, and these predictions were counted as false positives. The participant then re-timed **all** 51 lighting labels (both splits) in the video, without seeing the predictions: the start is when the hand with the lighter reaches the face. The median start moved 2.0 s later; the 3 test labels above moved 7 to 13 s earlier. Re-running the calibration on the revised labels gave the same metrics and the same chosen setting, so the revision did not change the configuration. Run 2 counts the same predictions as run 1 against the revised labels. It is not an unbiased estimate: the revision was made after run 1 was seen. Both runs are reported.

**Against the target** (F1 >= 0.85, at most 0.5 FP/h): run 2 reaches the F1 target (0.875); the false-positive rate (2.38 FP/h, about one extra count every 25 minutes of observation) is above the cap. Of the 4 false positives, 1 is in an `other_flame` label (a flame that was not a lighting) and 3 are outside every label. The cap was not met on the calibration split either; section 8.3 analyzes why.

Commands (labels and recordings in `recordings/`, git-ignored):

```bash
python scripts/calibrate.py
smoking-counter evaluate --split test --local reports/calibration/selected.yaml                  # run 1 (blind)
smoking-counter evaluate --split test --allow-retest --local reports/calibration/selected.yaml   # run 2
```

### 8.3 False-positive analysis

This analysis (issue #37) looked for a way to reach the cap of 0.5 FP/h with the current signals. It used the **calibration split only**; the test split was not opened. Only numbers were extracted from the recordings (per-frame hand, face and flame measurements), and they stay on the participant's computer.

**Breakdown.** The chosen setting of section 8.2 has 6 false positives and 8 missed lightings on the calibration split. Of the 6 false positives, 1 is in an `other_flame` label and 5 are outside every label. Of the 8 missed lightings, 5 have no flame detected (hidden by the hand or too dim), 2 are blocked by an earlier false trigger of the same lighting (5 s and 13 s before the labeled start, followed by the 30 s cooldown), and 1 is the second of two lightings 28 s apart, inside the cooldown.

**Blind check of unlabeled moments.** To learn whether the 5 unlabeled false positives were detector errors or missing labels, the participant reviewed 13 moments in the video, 40 s each, in random order: the 5 false positives mixed with 8 decoys (6 moments with the hand near the face and 2 with a flame, all far from any predicted event). The participant did not know which moments were which, and labeled what they saw with the labeling tool (`--conferir` mode); the key was kept in a separate file and compared afterwards. Result:

- 2 false positives were the same cigarette lit twice, 45 s apart; neither was labeled. They were added as **one** `lighting` label (the second lighting is a relight of the same cigarette).
- 1 was the early trigger 5 s before a labeled lighting (the participant saw only that lighting).
- 2 showed no lighting: one early trigger 13 s before a labeled lighting, and one with no labeled action near it.
- No decoy showed a lighting. 11 unlabeled `face_touch` actions were seen in the decoys; they were not added to the labels, so the negative labels are known to be incomplete.

**Corrected labels.** After the correction there are 52 `lighting` labels (38 in the calibration split). The calibration (1,458 trials, code at commit `4960070`) was re-run on them and chose the same values as before:

| Labels | TP | FP | FN | Precision | Recall | F1 | FP/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| As in section 8.2 | 29 | 6 | 8 | 0.829 | 0.784 | 0.806 | 1.48 |
| **Corrected** | **30** | **5** | **8** | **0.857** | **0.789** | **0.822** | **1.23** |

The 5 remaining false positives: 1 relight of the same cigarette counted a second time (a known limit of the cooldown, section 9), 1 `other_flame`, 2 early triggers before a real lighting, and 1 with nothing seen. The cap allows 2 false positives in 4.06 hours.

**What was tried and did not help** (calibration split, corrected labels unless noted):

- **Flame persistence and shape.** The false positives have 4 to 16 flame frames, the same range as real lightings; flame area, fill and color fraction overlap too.
- **Flame near the mouth**, not only near the hand. Requiring the flame within 1.2 face widths of the mouth removed 1 false positive (on the labels of section 8.2: 1.48 to 1.23 FP/h) and no true positive. It was not adopted: it rests on a single case.
- **Timestamping an event at the last flame of a burst** (merging flame bursts up to 2 to 8 s apart), to move early triggers onto the real lighting. Equal results at 2 to 3 s, worse at 5 to 8 s.
- **Longer cooldown** (45 s, 60 s). The same 5 false positives, and fewer true positives.

**Conclusion.** The remaining false positives look like real lightings to every current signal: a flame, as long and as close to the mouth, with the hand at the face. Reaching 0.5 FP/h needs a signal that confirms a cigarette is being lit, for example the cigarette between the lips and the flame, or exhaled smoke after it (issue #39). The detection code and the default configuration are unchanged by this analysis.

## 9. Limitations

- **Single participant, single setting.** Thresholds are tuned and evaluated on recordings of one person at one desk. Results do not transfer to other people, cameras or rooms without new data.
- **Camera view.** Lighting outside the view, with the back to the camera, or with the face turned far away is missed. Below about 60 px of face width, landmarks and the flame become unreliable.
- **Occlusion.** A flame fully hidden by the hand is not seen. A hand covering the face for more than 0.5 s loses the face, and with it the distance.
- **Lighting.** A strong backlight (window behind the participant) darkens the face and can hide the landmarks; very dim light raises sensor noise. Camera auto-exposure changes how bright the flame looks.
- **Lighter type.** Electronic (arc or plasma) lighters have no flame and are not detected. Matches are detected like a lighter flame.
- **Other flames and lights.** A candle, a lighter used for something else, or a bright orange reflection near the face while the hand is at the mouth can be counted. Nothing checks that a cigarette is present (section 8.3).
- **Cooldown.** Two cigarettes lit within `cooldown_s` (30 s) count as one; a relight of the same cigarette more than 30 s later counts twice.
- **Observation gaps.** Time when the program is not running, the phone is disconnected or the participant is away is not observed. Counts must be read together with the observed hours, never as a full-day total.
- **Labels.** Ground truth is labeled by the participant from video, with the timing errors and judgment calls that implies; the matching tolerance (section 6.3) absorbs small timing errors only. In this study the first labels were placed late (section 8.2), which turned correct detections into one missed lighting plus one false positive each. The negative labels are incomplete: a blind check of 13 moments found 1 unlabeled lighting and 11 unlabeled `face_touch` actions (section 8.3).
- **Small evaluation set.** The test split has 14 lighting actions: one detection more or less changes recall by 7 percentage points. With 4 false positives in 1.68 hours, the false-positive rate is known only roughly.

## 10. Reproducibility

Everything needed to reproduce a reported number is recorded with it:

- **Code version.** The git commit of the repository, and the program version stored with every session (`app_version`).
- **Configuration.** `configs/default.yaml` plus any override file. Every stored session and event, and every evaluation report, carries a 16-character hash of the full configuration (`config_hash`); the calibration report also gives the hash of its base configuration.
- **Models.** `smoking-counter models download` fetches fixed versions of the MediaPipe models and verifies them with SHA-256 (`smoking_counter/models.py`); `smoking-counter models status` checks them.
- **Software.** Python 3.11 or 3.12 with the dependencies in `pyproject.toml` (OpenCV, MediaPipe, NumPy, pandas, matplotlib, PyYAML). CI runs the test suite on Linux and Windows with both Python versions.
- **Commands.** An evaluation is reproduced from the same recordings, labels and split with:

  ```bash
  smoking-counter evaluate --split calibration                                     # any time
  python scripts/calibrate.py                                                      # writes reports/calibration/
  smoking-counter evaluate --split test --local reports/calibration/selected.yaml  # once (section 6.4)
  ```

  The offline run reads every frame of the files in order and has no randomness, so the same inputs give the same predictions. Section 8.2 lists the commands, commit and configuration hash used for the reported results.
- **Data.** Recordings and labels are personal data and are not published (see [PRIVACY.md](PRIVACY.md)). Only aggregated numbers are reported, so results can be checked against the method but not rerun by others.
