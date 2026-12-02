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
Self-recorded sessions with opt-in frame recording, labeling format, calibration/test split. See issue #13.

## 7. Metrics
Precision, recall, F1 score and false positives per hour of observation. See issue #14.

## 8. Threshold Calibration
Procedure and results. See issue #15.

## 9. Limitations
Camera placement, lighting, occlusion, non-flame light sources, electronic lighters, single-participant data.

## 10. Reproducibility
Configuration files, software versions and commands used to produce the reported results.
