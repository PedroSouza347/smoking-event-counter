# smoking-event-counter

[![CI](https://github.com/PedroSouza347/smoking-event-counter/actions/workflows/ci.yml/badge.svg)](https://github.com/PedroSouza347/smoking-event-counter/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A personal behavioral-measurement study. The tool counts how many times a person lights a cigarette while sitting in front of a computer, using a smartphone as the camera and computer vision on the video stream.

> **Status:** the full pipeline works live (capture, motion gate, landmarks, flame detection, event counting, storage and analytics), with tools to evaluate and calibrate it on labeled recordings. The thresholds are calibrated on 5.7 hours of labeled recordings of one participant: on the held-out test split the counter found 14 of 14 lightings with 2.4 false positives per hour ([METHODOLOGY.md](docs/METHODOLOGY.md), section 8.2, with the limits of that result). That rate is above the target of 0.5 per hour, and the current signals cannot bring it lower (section 8.3). See the [roadmap](#roadmap).

## Goal

Produce an objective, time-stamped record of lighting events for one consenting participant (the user), so that consumption over days and hours can be measured and analyzed without manual logging.

## How It Works

A lighting event is a short sequence within a time window: a hand comes close to the mouth, and a small, bright, flame-colored blob appears near the hand or mouth. A software motion gate skips inference when the scene is static. A state machine with debouncing and a cooldown makes sure one lighting action is counted as exactly one event.

```mermaid
flowchart LR
    A["Phone camera<br/>DroidCam / IP Webcam"] -->|"MJPEG / RTSP over Wi-Fi"| B[capture]
    B --> C["motion gate<br/>MOG2 / frame diff"]
    C -->|motion| D["landmarks<br/>MediaPipe Hands + Face"]
    C -.->|"static: skip"| B
    D --> E["features<br/>hand-to-mouth distance"]
    D --> F["flame detection<br/>HSV blob near hand/mouth"]
    E --> G["event state machine<br/>window, debounce, cooldown"]
    F --> G
    G --> H[("SQLite<br/>events only")]
    H --> I["analytics<br/>counts, CSV, charts"]
```

| Module | Responsibility |
| --- | --- |
| `capture.py` | Read the phone stream, control FPS, reconnect on drops |
| `motion_gate.py` | Skip frames without motion |
| `landmarks.py` | MediaPipe hand and face landmarks |
| `features.py` | Hand-to-mouth proximity normalized by face size |
| `flame.py` | Flame/lighter blob heuristic in HSV |
| `event_fsm.py` | Turn per-frame signals into discrete events |
| `pipeline.py` | Run the stages above on each frame (shared by `run` and `evaluate`) |
| `storage.py` | Persist event records to SQLite |
| `analytics.py` | Daily/hourly counts, CSV export, charts |
| `overlay.py` | Optional debug window (display only) |
| `evaluation.py` | Label formats, matching and metrics on labeled recordings |
| `calibration.py` | Grid search of thresholds (`scripts/calibrate.py`) |
| `config.py` / `cli.py` | YAML configuration and command-line interface |

## Hardware Requirements

- A computer able to run Python 3.11+ and MediaPipe on CPU.
- A smartphone running a camera streaming app such as DroidCam or IP Webcam.
- Phone and computer on the same Wi-Fi network.
- No webcam and no physical motion sensor. Motion sensing is done in software.

See [docs/PHONE_CAMERA_SETUP.md](docs/PHONE_CAMERA_SETUP.md).

## Quick Start

```bash
git clone https://github.com/PedroSouza347/smoking-event-counter.git
cd smoking-event-counter
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"          # run after activating the virtual environment
```

On Linux, MediaPipe also needs the EGL/OpenGL system libraries (Debian/Ubuntu: `sudo apt-get install libegl1 libgles2 libgl1`).

Download the MediaPipe models (about 12 MB, from Google's official model storage; checked with SHA-256 and stored in the git-ignored `models/` folder):

```bash
smoking-counter models download
```

Put your phone's stream URL in `configs/local.yaml`. The file is git-ignored and merged on top of `configs/default.yaml` automatically:

```yaml
capture:
  stream_url: "http://<phone-ip>:4747/video"
```

Then:

```bash
smoking-counter run                    # reads the stream, counts lighting events and saves them; Ctrl+C to stop
smoking-counter run --seconds 60       # stop after 60 s
smoking-counter run --source clip.mp4  # use a local video file instead
smoking-counter run --debug            # also show a window with landmarks, flame region and state; q to stop
smoking-counter events                 # observed hours and saved lighting events
smoking-counter --help
```

### Analyzing the data

```bash
smoking-counter analyze                                   # events per day
smoking-counter analyze --by hour                         # events per hour of day
smoking-counter analyze --from 2026-03-01 --to 2026-03-31 # date range (inclusive)
smoking-counter analyze --export daily.csv --chart        # CSV + reports/events_by_day.png
```

Days and hours are in local time. Every day in the range is listed, including days with zero events. The CSV has one row per period:

| Column | Meaning |
| --- | --- |
| `date` (`--by day`) | Local date, `YYYY-MM-DD` |
| `hour` (`--by hour`) | Local hour of day, `0`–`23`, summed over all days in the range |
| `events` | Number of lighting events |
| `observed_hours` | Hours the camera was observing (from the run sessions) |
| `events_per_hour` | `events / observed_hours`; empty when nothing was observed |

Charts are PNG files with aggregated numbers only, written to `reports/` (git-ignored) unless a path is given: `--chart my_chart.png`.

The free DroidCam app serves one client at a time. Close the DroidCam Windows client before running `smoking-counter`.

### Evaluating on labeled recordings

With recordings, `labels.csv` and `splits.csv` in `recordings/` (see [docs/METHODOLOGY.md](docs/METHODOLOGY.md) section 6):

```bash
smoking-counter evaluate                       # calibration split (the default when splits.csv exists)
smoking-counter evaluate --split all           # every recording
smoking-counter evaluate --split test          # held-out test split: allowed once
smoking-counter evaluate --split test_2        # second held-out split (section 6.4): allowed once
smoking-counter dataset                        # sessions, hours, labels and lighting per split
smoking-counter evaluate --recordings D:/rec --labels D:/rec/labels.csv --output reports/eval
```

The full pipeline runs offline on every recording, as fast as the computer allows. Predicted events are matched to the `lighting` labels, and TP, FP, FN, precision, recall, F1 and false positives per hour are reported per session and in total. The reports go to `reports/evaluation/` (git-ignored): `evaluation_<split>_<time>.json`, `.md`, and `_predictions.csv` with the predicted event times.

Each test split (`test`, then `test_2` for later recordings) can be evaluated only once. A second run needs `--allow-retest`, and its report states that the result is no longer unbiased.

To choose thresholds on the calibration split, run `python scripts/calibrate.py`. It writes `reports/calibration/selected.yaml`, which is then used for the single test run: `smoking-counter evaluate --split test --local reports/calibration/selected.yaml`. See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) section 8.

## Privacy

Privacy by design is a core requirement:

- By default the system **never saves video or images**. It stores only session and event records: times, confidence scores and a few numbers per event.
- Saving raw frames requires an explicit opt-in (two settings in `configs/local.yaml`). It exists only to build an evaluation dataset. Frames go to `recordings/` and are never committed.
- `data/`, `recordings/` and `reports/` are git-ignored. Personal data files and recordings must never be pushed to GitHub.
- All data stays on the computer, and [docs/PRIVACY.md](docs/PRIVACY.md) gives the commands to delete all of it.

## Disclaimer

This is a personal behavioral-measurement tool. It is **not a medical device** and is not intended to diagnose, treat or prevent any condition. Counts are estimates and can contain errors.

## Roadmap

| Milestone | Scope |
| --- | --- |
| [M1 – Setup & Capture](https://github.com/PedroSouza347/smoking-event-counter/milestone/1) | Dev environment, CI, phone stream ingestion, config and CLI |
| [M2 – Detection Pipeline](https://github.com/PedroSouza347/smoking-event-counter/milestone/2) | Motion gate, landmarks, features, flame detection, event state machine |
| [M3 – Data & Analytics](https://github.com/PedroSouza347/smoking-event-counter/milestone/3) | SQLite storage with privacy mode, analytics CLI |
| [M4 – Evaluation & Documentation](https://github.com/PedroSouza347/smoking-event-counter/milestone/4) | Evaluation protocol, metrics, calibration, tests, documentation |

Methodology: [docs/METHODOLOGY.md](docs/METHODOLOGY.md). Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
