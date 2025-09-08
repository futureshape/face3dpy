"""Camera capture abstraction with fallback strategies for Raspberry Pi.

Attempts backends in order:
 1. Default OpenCV (auto)
 2. V4L2 API (CAP_V4L2)
 3. GStreamer pipeline (if device looks like /dev/videoX)

Provides diagnostic info when opening or reading fails.
"""
import os
import sys
import cv2

class Camera:
    def __init__(self, device=0, width=640, height=480):
        self.device = device
        self.width = width
        self.height = height
        self.cap = None
        self.backend_used = None
        self.open_attempts = []  # (backend, success, err)

    def _log(self, msg):
        print(f'[camera] {msg}', file=sys.stderr)

    def _try_open(self, source, api_pref=None, note=''):
        try:
            cap = cv2.VideoCapture(source, api_preference=api_pref) if api_pref is not None else cv2.VideoCapture(source)
            if not cap.isOpened():
                self.open_attempts.append((note or str(api_pref) or 'default', False, 'not opened'))
                return None
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.open_attempts.append((note or str(api_pref) or 'default', True, ''))
            return cap
        except Exception as e:
            self.open_attempts.append((note or str(api_pref) or 'default', False, repr(e)))
            return None

    def open(self):
        # 1. Default
        cap = self._try_open(self.device, note='default')
        if cap is None:
            # 2. V4L2 explicit
            cap = self._try_open(self.device, api_pref=cv2.CAP_V4L2, note='CAP_V4L2')
        # 3. GStreamer pipeline if device path like /dev/videoX
        if cap is None and isinstance(self.device, int):
            dev_path = f'/dev/video{self.device}'
        else:
            dev_path = str(self.device)
        if cap is None and os.path.exists(dev_path):
            gst = (
                f'v4l2src device={dev_path} ! video/x-raw, width={self.width}, height={self.height}, '
                'framerate=30/1 ! videoconvert ! appsink drop=1'
            )
            cap = self._try_open(gst, api_pref=cv2.CAP_GSTREAMER, note='GStreamer')

        self.cap = cap
        if self.cap is not None:
            self.backend_used = self.open_attempts[-1][0]
            self._log(f'Opened camera backend={self.backend_used} attempts={self.open_attempts}')
            return True
        else:
            self._log(f'Failed to open camera; attempts={self.open_attempts}')
            return False

    def read(self):
        if self.cap is None:
            raise RuntimeError('Camera not opened')
        ret, frame = self.cap.read()
        if not ret:
            # One-shot reconnect attempt logic (lightweight)
            self._log('Read failed; attempting single reopen')
            self.cap.release()
            self.cap = None
            if self.open():
                ret, frame = self.cap.read()
                if not ret:
                    self._log('Reopen succeeded but read still failed')
            else:
                self._log('Reopen failed')
        return ret, frame

    def close(self):
        if self.cap:
            self.cap.release()
            self.cap = None
            self._log('Camera released')
