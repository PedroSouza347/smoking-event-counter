# Phone Camera Setup

> Status: outline. To be completed in issue #4.

This guide explains how to use a smartphone as the camera for this project.
No webcam or physical sensor is required.

## 1. Requirements
Phone, computer and Wi-Fi network requirements. Both devices must be on the same local network.

## 2. Choosing an App
Comparison of DroidCam and IP Webcam (Android). Supported stream types (HTTP/MJPEG, RTSP), resolution and frame rate options.

## 3. DroidCam Setup
Installation, starting the server, finding the IP address and port, and the resulting stream URL (for example `http://<phone-ip>:4747/video`).

## 4. IP Webcam Setup
Installation, recommended video settings, starting the server and the resulting stream URL (for example `http://<phone-ip>:8080/video`).

## 5. Verifying the Stream
How to open the URL in a browser or with a short OpenCV snippet to confirm frames are received.

## 6. Camera Placement
Recommended position: in front of the user, at face height, with the face and both hands in view. Lighting recommendations and what to avoid (backlight, strong window light).

## 7. Power and Network Stability
Keeping the phone charging, disabling screen sleep and battery optimization, using a static IP or DHCP reservation.

## 8. Configuration
How to set `capture.stream_url` in `configs/default.yaml` or a local override file.

## 9. Troubleshooting
Common problems: wrong IP, firewall, high latency, low frame rate, stream drops.
