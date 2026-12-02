# Phone Camera Setup

This guide explains how to use a smartphone as the camera for this project.
No webcam or physical sensor is required: the phone streams video over Wi-Fi
and all motion sensing is done in software.

At the end you will have a stream URL such as `http://192.168.0.10:4747/video`
that opens in a browser and in `smoking-counter run`.

## 1. Requirements

- **Phone:** Android or iPhone with a working camera. An old phone is fine.
- **Computer:** Windows, Linux or macOS with Python 3.11 or 3.12 and this project installed (see the [README](../README.md#quick-start)).
- **Network:** phone and computer on the **same Wi-Fi network** (or the computer on cable to the same router). Guest networks and some office networks isolate devices from each other; they will not work.
- **Power:** a charger for the phone. Streaming drains the battery quickly.

## 2. Choosing an App

| | DroidCam | IP Webcam |
| --- | --- | --- |
| Platforms | Android and iPhone | Android only |
| Default port | `4747` | `8080` |
| Stream URL | `http://<phone-ip>:4747/video` | `http://<phone-ip>:8080/video` |
| Format | HTTP/MJPEG | HTTP/MJPEG (RTSP also available) |
| Clients at once | **One** (free version) | Several |
| Video settings on the phone | Few | Resolution, quality, FPS limit, focus, exposure |

Both work with this project. Recommendation:

- **DroidCam** if you have an iPhone or want the simplest setup. It is the app used to validate the capture module.
- **IP Webcam** if you use Android and want to control resolution, quality and FPS on the phone, or need more than one program to read the stream at the same time.

You do **not** need the DroidCam desktop client on the computer. This project reads the stream directly over the network.

## 3. DroidCam Setup

1. Install **DroidCam** from the Google Play Store or the Apple App Store and open it.
2. Allow camera access (microphone access is not needed by this project).
3. The main screen shows **WiFi IP** (for example `192.168.0.10`) and **DroidCam Port** (`4747`). Note both.
4. Keep the app open in the foreground. The phone is now serving video.
5. Your stream URL is:

   ```text
   http://<WiFi IP>:4747/video
   ```

   If `/video` does not open, try `http://<WiFi IP>:4747/mjpegfeed`.

**One client at a time.** The free DroidCam app serves only one client. If the DroidCam desktop client (for example `DroidCamApp.exe` on Windows) is connected, close it or press Stop before running `smoking-counter`. Opening `http://<WiFi IP>:4747/` in a browser shows a "DroidCam busy" page in that case.

## 4. IP Webcam Setup

1. Install **IP Webcam** from the Google Play Store and open it.
2. Recommended settings before starting (under *Video preferences*):
   - **Video resolution:** `640x480`. Higher resolutions use more Wi-Fi bandwidth and CPU without helping detection, since frames are resized to `capture.resolution` (640x480 by default).
   - **Quality:** around 50–70%.
   - **FPS limit:** 30. The project processes 15 FPS by default (`capture.target_fps`), so 30 leaves margin.
   - **Camera:** rear camera gives better image quality; front camera lets you see the preview while positioning the phone.
3. Scroll to the bottom and tap **Start server**.
4. The screen shows the address, for example `http://192.168.0.10:8080`.
5. Your stream URL is:

   ```text
   http://<phone-ip>:8080/video
   ```

## 5. Verifying the Stream

**In a browser.** Open the stream URL on the computer. You should see live video. If the page does not load, see [Troubleshooting](#9-troubleshooting). Close the browser tab afterwards: with DroidCam, the browser counts as the one allowed client.

**With the project.** Put the URL in `configs/local.yaml` (see [Configuration](#8-configuration)) and run:

```bash
smoking-counter run --seconds 30
```

Expected output, one line every 5 seconds:

```text
stats: fps=15.0 emitted=74 read=149 dropped=75 reconnects=0 connected=True
```

- `fps` close to `capture.target_fps` (15 by default) means the stream is fast enough.
- `read` higher than `emitted` is normal: the phone sends more frames than are processed, and only the latest frame is kept.
- `connected=True` means frames are arriving.

**With plain OpenCV** (useful if the project is not installed yet):

```bash
python -c "import cv2; c = cv2.VideoCapture('http://<phone-ip>:4747/video'); ok, f = c.read(); print('ok' if ok else 'no frame', None if f is None else f.shape)"
```

Expected: `ok (480, 640, 3)` or similar. No image is saved by any of these commands.

Reference result from a phone on home Wi-Fi with DroidCam: about 30 FPS from the phone, a steady 15 FPS processed, about 20 ms average frame age on the computer, and reconnection 1.6 s after Wi-Fi returned.

## 6. Camera Placement

- **Position:** in front of you, roughly at face height, about 50–70 cm away. A small tripod or phone stand behind the monitor works well.
- **Face size:** at 640x480 your face should be **at least about 60 px wide** in the image; 80–100 px is ideal. `smoking-counter run` prints the median face width as `face_w`. The face detector does not find faces narrower than about 55 px, so a face that is lost at that size is only found again when you come closer. With a typical phone camera this means sitting no farther than about 75 cm.
- **Framing:** your **face and both hands** must stay in view while you sit and move normally. Leave room above the shoulders: hands move up to the mouth.
- **Orientation:** landscape is usually best for a seated person.
- **Light:** light your face from the front or side. Avoid a window or bright lamp **behind you** (backlight): the face becomes dark and hand and face landmarks are missed.
- **Low light lowers the frame rate.** Phone cameras use longer exposures in the dark, so the stream may drop below 15 FPS. Add light if `fps` drops in `smoking-counter run`.
- **Background:** avoid lamps, screens or orange objects near your face in the frame. They can look like a flame to the flame detector.
- **Privacy:** only you should be in view. See [PRIVACY.md](PRIVACY.md).

## 7. Power and Network Stability

- Keep the phone **plugged in**.
- Keep the **screen on** while streaming, or check that the app keeps running with the screen off. Many phones pause the camera when the screen locks.
- Disable **battery optimization** for the camera app (Android: *Settings → Apps → [app] → Battery → Unrestricted*).
- Give the phone a **fixed IP**: reserve its address in your router's DHCP settings. Otherwise the IP may change after a restart and the configured URL stops working.
- Prefer the **5 GHz** band if both devices support it, and keep the phone reasonably close to the router.
- Wi-Fi drops are handled: the capture module reconnects automatically every `capture.reconnect_interval_s` (2 s by default). A stream is considered dropped after `capture.stall_timeout_s` (3 s by default) without frames.

## 8. Configuration

Create `configs/local.yaml` (git-ignored) with your stream URL. It is merged on top of `configs/default.yaml` automatically:

```yaml
capture:
  stream_url: "http://<phone-ip>:4747/video"
```

Other capture settings you may override in the same file:

```yaml
capture:
  stream_url: "http://<phone-ip>:8080/video"
  target_fps: 15            # frames processed per second
  resolution: [640, 480]    # frames are resized to this size
  reconnect_interval_s: 2.0
  stall_timeout_s: 3.0
```

Invalid values are rejected at start-up with a message naming the key, for example `capture.target_fps: must be > 0 (got -1.0)`.

Check the stream with `smoking-counter run --seconds 30`. It prints FPS, dropped frames and reconnects. No frames are saved.

## 9. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| "Cannot open stream", and the URL does not open in a browser either | Wrong IP or port, app not running, or devices on different networks | Check the IP shown in the app, keep the app in the foreground, and connect both devices to the same Wi-Fi |
| "Cannot open stream", but the browser shows "DroidCam busy" | Another client (DroidCam desktop client, a browser tab) holds the single DroidCam connection | Close the other client |
| It worked yesterday, not today | The phone got a new IP address | Update `configs/local.yaml` and reserve the IP in the router |
| Browser works, `smoking-counter` cannot connect | Firewall on the computer blocks Python | Allow Python on private networks in the firewall settings |
| `fps` well below 15 | Low light, weak Wi-Fi, or high phone resolution | Add light, move closer to the router, set the phone to 640x480 |
| `reconnects` keeps increasing | Phone screen locks, battery optimization, or unstable Wi-Fi | See [Power and Network Stability](#7-power-and-network-stability) |
| Video freezes on the phone after a while | Phone overheating | Remove the case, keep it out of direct sun, lower the resolution |
| `face` well below 100%, or `face_w` below 60px | Camera too far away | Move the camera closer (about 50–70 cm) so your face is at least 60 px wide |
| Guest or office network | Client isolation between devices | Use a home network or a phone hotspot with the computer connected to it |
