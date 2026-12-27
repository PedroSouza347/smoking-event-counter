# Privacy

This project follows privacy by design. The camera points at one person, the user, who runs the program on their own computer and consents to being observed. All data stays on that computer.

## 1. Default Behavior: No Images Stored

**By default no frame, image or video is ever written to disk.** With the default configuration (`privacy.privacy_mode: true`, `privacy.record_frames: false`):

- Frames from the phone are decoded, processed and discarded in memory. They are never saved, sent anywhere or kept after the next frame.
- Hand and face landmarks (point coordinates) are used for the current frame only and are not stored.
- The optional debug window (`smoking-counter run --debug`) only displays frames on screen; it writes nothing (a test checks that the overlay code never writes images).

Frames are written only in the opt-in recording mode of section 3.

## 2. What Is Stored

Only structured records, in a local SQLite database (`storage.database_path`, default `data/events.sqlite3`):

- **Sessions:** start and end time of each `smoking-counter run`, last heartbeat, number of frames, why it ended, the stream address without user name, password or query string, a hash of the configuration and the program version. Used to know how many hours were observed.
- **Events:** UTC and local timestamp, confidence score, the session, the configuration hash and a few numbers that describe the event (duration, flame frames, best flame confidence, flame area, smallest hand-to-mouth distance). No pixels and no landmark coordinates.

`smoking-counter events` lists what is stored. `smoking-counter run --no-store` saves nothing at all.

Other local files the user may create:

| Location | Created by | Content |
| --- | --- | --- |
| `configs/local.yaml` | the user | Personal settings such as the phone's stream address |
| `reports/events_by_*.png`, `--export` CSV files | `smoking-counter analyze` | Counts per day or hour and observed hours |
| `reports/evaluation/` | `smoking-counter evaluate` | Metrics per session, and `*_predictions.csv` with the video times of predicted events |
| `reports/calibration/` | `scripts/calibrate.py` | Metrics per trial, the chosen values, and a cache of per-frame numbers (time, hand-to-mouth distance, flame yes/no and confidence; no pixels or coordinates) |
| `recordings/` | opt-in recording (section 3) and the user | Videos, the capture time of each frame (`*.times.csv`), `labels.csv`, `splits.csv` and the test-split marker |
| `models/` | `smoking-counter models download` | MediaPipe model files (no personal data) |

## 3. Opt-in Frame Recording

Saving raw frames is allowed only to build the evaluation dataset ([METHODOLOGY.md](METHODOLOGY.md), section 6), and only when **both** settings are changed in `configs/local.yaml`:

```yaml
privacy:
  privacy_mode: false
  record_frames: true
```

- The configuration is rejected if `record_frames` is true while `privacy_mode` is true, and the recorder refuses to start unless both are set this way.
- While recording, `smoking-counter run` logs a warning with the file path and writes one MP4 file per session, and a CSV file with the capture time of each frame, to `storage.recordings_dir` (default `recordings/`).
- Remove these lines from `configs/local.yaml` as soon as the recording sessions are done, so normal runs store no frames again.

## 4. Repository Rules

- `data/`, `recordings/`, `reports/`, `models/`, `configs/local*.yaml`, databases and media files (`.mp4`, `.avi`, `.jpg`, `.png` and others) are git-ignored.
- Personal data files, recordings, labels and reports must never be committed, pushed to GitHub, uploaded or attached to issues.
- Issues and pull requests may contain aggregated numbers only (counts, rates, metrics).

## 5. Network

- The video stream travels only on the local network, from the phone to the computer. Use a trusted Wi-Fi network: the free streaming apps do not encrypt the stream.
- The program sends no data anywhere. Its only outbound connection is `smoking-counter models download`, which fetches the model files from Google's public MediaPipe model storage when the user runs that command.

## 6. Data Retention and Deletion

### 6.1 Retention

- **Events and sessions** are kept until the user deletes them; they are the result of the study.
- **Evaluation recordings** are kept only until the calibration and the final test (#15) are documented, then deleted together with the evaluation and calibration reports that refer to them (`reports/evaluation/`, `reports/calibration/`). `labels.csv` and `splits.csv` may be kept only if their notes contain nothing personal. The full rules are in [METHODOLOGY.md, section 6.5](METHODOLOGY.md#65-storage-and-deletion-of-recordings).
- **Charts and CSV exports** are kept as long as the user wants them.

### 6.2 Deleting data

First stop `smoking-counter run` (Ctrl+C or `q` in the debug window), so the database is not in use. Then run the commands from the repository folder.

Windows (PowerShell):

```powershell
# Events and sessions
Remove-Item data\events.sqlite3, data\events.sqlite3-wal, data\events.sqlite3-shm -ErrorAction SilentlyContinue
# Recordings, labels and the test-split marker (keeps the folder's .gitkeep)
Get-ChildItem recordings -Force -Exclude .gitkeep | Remove-Item -Recurse -Force
# Charts, exports, evaluation and calibration reports
Remove-Item reports -Recurse -Force -ErrorAction SilentlyContinue
# Personal settings (stream address)
Remove-Item configs\local.yaml -ErrorAction SilentlyContinue
```

Linux or macOS:

```bash
rm -f data/events.sqlite3 data/events.sqlite3-wal data/events.sqlite3-shm
find recordings -mindepth 1 ! -name .gitkeep -exec rm -rf {} +
rm -rf reports
rm -f configs/local.yaml
```

To delete only the recordings, run just the `recordings` line. CSV files exported to another path with `analyze --export` must be deleted from where they were saved.

To check that nothing personal is left, list the git-ignored files that still exist; only `models/` and tool caches such as `.venv/` should remain:

```bash
git status --ignored --short
```

## 7. Third Parties

Only the participant may be on camera. If another person enters the frame:

- during a normal run, nothing is stored about them (no frames are saved);
- during a recording session, stop the recording and delete that video, or delete the part with the other person before labeling.

Labels and notes must not identify other people.

## 8. Disclaimer

This is a personal behavioral-measurement tool. It is **not a medical device** and does not diagnose, treat or prevent any condition. Counts are estimates and can contain errors ([METHODOLOGY.md](METHODOLOGY.md), section 9).
