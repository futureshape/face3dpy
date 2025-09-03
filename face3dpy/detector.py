"""Face detection using MediaPipe Face Mesh."""
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

class FaceMeshDetector:
    def __init__(self, static_image_mode=False, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5):
        self.fm = mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def process(self, image):
        return self.fm.process(image)

    def close(self):
        self.fm.close()
