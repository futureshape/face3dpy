"""Simple renderer: draws wireframe from MediaPipe face landmarks."""
import numpy as np
import cv2


def draw_wireframe(image, face_landmarks, connections=None, color=(255, 255, 255), thickness=1, show_video=True):
    """Draw a wireframe from MediaPipe landmarks on a black background or on top of the video.

    image: BGR image
    face_landmarks: single FaceLandmarks object
    """
    h, w = image.shape[:2]
    canvas = np.zeros_like(image)
    pts = []
    for lm in face_landmarks.landmark:
        x = int(lm.x * w)
        y = int(lm.y * h)
        z = lm.z
        pts.append((x, y, z))

    if connections is None:
        # default mesh tessellation provided by mediapipe
        try:
            from mediapipe.python.solutions.face_mesh_connections import FACEMESH_TESSELATION
            connections = FACEMESH_TESSELATION
        except Exception:
            connections = []

    for c in connections:
        if len(c) < 2:
            continue
        i, j = c
        if i >= len(pts) or j >= len(pts):
            continue
        x1, y1, _ = pts[i]
        x2, y2, _ = pts[j]
        cv2.line(canvas, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

    if show_video:
        out = cv2.addWeighted(image, 0.1, canvas, 0.9, 0)
    else:
        out = canvas
    return out
