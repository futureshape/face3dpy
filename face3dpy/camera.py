"""Camera capture abstraction."""
import cv2

class Camera:
    def __init__(self, device=0, width=640, height=480):
        self.device = device
        self.width = width
        self.height = height
        self.cap = None

    def open(self):
        self.cap = cv2.VideoCapture(self.device)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return self.cap.isOpened()

    def read(self):
        if self.cap is None:
            raise RuntimeError("Camera not opened")
        ret, frame = self.cap.read()
        return ret, frame

    def close(self):
        if self.cap:
            self.cap.release()
