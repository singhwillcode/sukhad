import cv2
import mediapipe as mp
import numpy as np

class FaceMeshDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        # Landmark indices for Left and Right eyes
        # (Based on standard MediaPipe mesh map)
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]

    def get_landmarks(self, frame):
        """
        Extracts face landmarks from the frame.
        Returns:
            mesh_points (np.array) or None if no face detected.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            # We only take the first face
            landmarks = results.multi_face_landmarks[0].landmark
            h, w = frame.shape[:2]
            mesh_points = np.array([np.multiply([p.x, p.y], [w, h]).astype(int) 
                                    for p in landmarks])
            return mesh_points
        
        return None
