# Privacy

> Status: outline. To be completed in issue #17.

This project follows privacy by design. The only person on camera is the user, who consents to the observation.

## 1. Default Behavior: No Images Stored
By default (`privacy.privacy_mode: true`) the system never writes video or images to disk. Frames are processed in memory and discarded.

## 2. What Is Stored
Only event records: timestamp, confidence score and feature values. They are stored in a local SQLite database under `data/`.

## 3. Opt-in Frame Recording
Saving raw frames is allowed only through an explicit opt-in flag, for building an evaluation dataset. Recordings are stored under `recordings/` and are never committed.

## 4. Repository Rules
`data/` and `recordings/` are git-ignored, as are media files and databases. Personal data files and recordings must never be pushed to GitHub or attached to issues.

## 5. Network
The video stream stays on the local network between the phone and the computer. The software makes no outbound network requests.

## 6. Data Retention and Deletion
How to delete the event database and recordings. Recommended retention period for evaluation recordings.

## 7. Third Parties
No third party should appear on camera. If someone else enters the frame, recording should be stopped or the data discarded.

## 8. Disclaimer
This is a behavioral-measurement tool, not a medical device.
