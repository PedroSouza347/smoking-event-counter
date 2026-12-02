# Privacy

> Status: outline. To be completed in issue #17.

This project follows privacy by design. The only person on camera is the user, who consents to the observation.

## 1. Default Behavior: No Images Stored
By default (`privacy.privacy_mode: true`) the system never writes video or images to disk. Frames are processed in memory and discarded.

## 2. What Is Stored
Only structured records, in a local SQLite database (`storage.database_path`, default `data/events.sqlite3`):

- **Sessions:** start and end time of each `smoking-counter run`, number of frames, the stream address without user name, password or query string, a hash of the configuration and the program version. Used to know how many hours were observed.
- **Events:** UTC and local timestamp, confidence score and a few numbers that describe the event (flame frames, flame area, hand-to-mouth distance, duration). No pixels.

`smoking-counter events` lists what is stored. `smoking-counter run --no-store` saves nothing.

## 3. Opt-in Frame Recording
Saving raw frames is allowed only for building an evaluation dataset, and only when **both** settings are changed in `configs/local.yaml`:

```yaml
privacy:
  privacy_mode: false
  record_frames: true
```

The configuration is rejected if `record_frames` is true while `privacy_mode` is true. When recording is on, `smoking-counter run` logs a warning and writes one MP4 file per session to `storage.recordings_dir` (default `recordings/`). Recordings are never committed.

## 4. Repository Rules
`data/` and `recordings/` are git-ignored, as are media files and databases. Personal data files and recordings must never be pushed to GitHub or attached to issues.

## 5. Network
The video stream stays on the local network between the phone and the computer. The software makes no outbound network requests.

## 6. Data Retention and Deletion
All data is local. To delete it, stop `smoking-counter run` and delete the files:

- Events and sessions: `data/events.sqlite3` and, if present, `data/events.sqlite3-wal` and `data/events.sqlite3-shm`.
- Recordings: the files in `recordings/`.

Evaluation recordings are kept only until the calibration and final test (#15) are documented, then deleted. The full rules for recording, labeling and deleting are in [METHODOLOGY.md, section 6.5](METHODOLOGY.md#65-storage-and-deletion-of-recordings).

## 7. Third Parties
No third party should appear on camera. If someone else enters the frame, recording should be stopped or the data discarded.

## 8. Disclaimer
This is a behavioral-measurement tool, not a medical device.
