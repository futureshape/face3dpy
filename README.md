# face3dpy

Minimal Python app to capture a webcam, detect the primary face using MediaPipe Face Mesh
and render a 3D wireframe overlay (white lines on black). Supports headless mode via an
MJPEG streamer so it can run on a Raspberry Pi without X11, and a GUI preview mode for macOS
debugging.

Quick start

1. Create a virtualenv and install dependencies (on macOS you may prefer `opencv-python` instead of `-headless`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run in GUI/debug mode (shows window, press `v` to toggle video background, `q` to quit):

```bash
python -m face3dpy.cli --preview
```

3. Run headless MJPEG streamer (use on Raspberry Pi):

```bash
python -m face3dpy.cli --headless --port 8080
# then open http://<device-ip>:8080/ in a browser
```

Notes
- Default rendering is white wireframe on black background. Use the preview toggle to enable the underlying video.
- If running on RPi without a display, use `--headless` which starts an MJPEG stream (no X required).
- If you need hardware-accelerated camera on RPi, adapt `camera.py` to use the appropriate GStreamer or v4l2 pipeline.
