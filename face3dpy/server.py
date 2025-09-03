"""MJPEG streamer for headless operation using Flask."""
from flask import Flask, Response
import cv2

app = Flask(__name__)


class MJPEGServer:
    def __init__(self, frame_getter):
        self.frame_getter = frame_getter

    def generate(self):
        while True:
            frame = self.frame_getter()
            if frame is None:
                continue
            ret, jpeg = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            chunk = jpeg.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + chunk + b'\r\n')

    def run(self, host='0.0.0.0', port=8080):
        @app.route('/')
        def index():
            return Response(self.generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

        app.run(host=host, port=port, threaded=True)
