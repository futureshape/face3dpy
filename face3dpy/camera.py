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

try:
    from picamera2 import Picamera2  # type: ignore
    _HAS_PICAM2 = True
except Exception:
    _HAS_PICAM2 = False

class Camera:
    def __init__(self, device=0, width=640, height=480, prefer_picam2=False):
        self.device = device
        self.width = width
        self.height = height
        self.cap = None
        self.backend_used = None
        self.open_attempts = []  # (backend, success, err)
        self.prefer_picam2 = prefer_picam2
        self._picam2 = None  # Picamera2 instance if used

    def _log(self, msg):
        print(f'[camera] {msg}', file=sys.stderr)

    def _try_open(self, source, api_pref=None, note=''):
        try:
            cap = cv2.VideoCapture(source, apiPreference=api_pref) if api_pref is not None else cv2.VideoCapture(source)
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
        # Try Picamera2 first if requested and available
        if self.prefer_picam2 and _HAS_PICAM2:
            if self._open_picam2():
                return True
            self._log('Preferred picamera2 failed, falling back to OpenCV backends')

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

        # 4. Fallback Picamera2 if available and nothing else opened
        if cap is None and _HAS_PICAM2:
            if self._open_picam2():
                return True

        self.cap = cap
        if self.cap is not None:
            self.backend_used = self.open_attempts[-1][0]
            self._log(f'Opened camera backend={self.backend_used} attempts={self.open_attempts}')
            return True
        else:
            self._log(f'Failed to open camera; attempts={self.open_attempts} picam2_available={_HAS_PICAM2}')
            return False

    def _open_picam2(self):
        try:
            self._picam2 = Picamera2()
            config = self._picam2.create_preview_configuration(main={'format': 'RGB888', 'size': (self.width, self.height)})
            self._picam2.configure(config)
            self._picam2.start()
            _ = self._picam2.capture_array()
            self.backend_used = 'picamera2'
            self._log('Opened camera backend=picamera2')
            return True
        except Exception as e:
            self._log(f'Picamera2 open failed: {e}')
            self._picam2 = None
            return False

    def read(self):
        if self._picam2 is not None:
            try:
                frame = self._picam2.capture_array()  # RGB
                if frame is not None and frame.ndim == 3 and frame.shape[2] == 3:
                    frame = frame[:, :, ::-1]  # RGB->BGR
                return frame is not None, frame
            except Exception as e:
                self._log(f'Picamera2 read failed: {e}')
                return False, None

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
        if self._picam2 is not None:
            try:
                self._picam2.stop()
            except Exception:
                pass
            self._picam2 = None
            self._log('Picamera2 stopped')
        if self.cap:
            self.cap.release()
            self.cap = None
            self._log('Camera released')
