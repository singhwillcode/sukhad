import numpy as np
from scipy.spatial import distance as dist

class FatigueDetector:
    def __init__(self):
        # MediaPipe Landmark Indices for Eyes
        # Left Eye: [362, 385, 387, 263, 373, 380] -> [p1, p2, p3, p4, p5, p6]
        # Right Eye: [33, 160, 158, 133, 153, 144]
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        
        # EAR Threshold
        self.EAR_THRESHOLD = 0.25

    def calculate_ear(self, eye_points):
        # eye_points has 6 coordinates
        # Vertical distances
        A = dist.euclidean(eye_points[1], eye_points[5])
        B = dist.euclidean(eye_points[2], eye_points[4])
        
        # Horizontal distance
        C = dist.euclidean(eye_points[0], eye_points[3])
        
        if C == 0:
            return 0.0
            
        ear = (A + B) / (2.0 * C)
        return ear

    def predict(self, landmarks):
        """
        Calculates average EAR for both eyes.
        Returns:
            avg_ear (float): The average Eye Aspect Ratio.
            is_drowsy (bool): True if ear < threshold.
        """
        if landmarks is None:
            return 0.0, False

        left_eye_pts = landmarks[self.LEFT_EYE]
        right_eye_pts = landmarks[self.RIGHT_EYE]
        
        left_ear = self.calculate_ear(left_eye_pts)
        right_ear = self.calculate_ear(right_eye_pts)
        
        avg_ear = (left_ear + right_ear) / 2.0
        is_drowsy = avg_ear < self.EAR_THRESHOLD
        
        return avg_ear, is_drowsy

if __name__ == "__main__":
    # Test with dummy data
    detector = FatigueDetector()
    print("Fatigue Detector (EAR) initialized.")
