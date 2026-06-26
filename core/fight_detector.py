import cv2
import numpy as np
from collections import deque

class FightDetector:
    def __init__(self, threshold=9):
        self.prev_gray      = None
        self.motion_history = deque(maxlen=5)
        self.threshold      = threshold

    def detect(self, frame, person_count):
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fight = False

        if self.prev_gray is not None and person_count >= 2:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray, gray, None,  # type: ignore
                0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])  # type: ignore
            score  = float(np.mean(mag))
            self.motion_history.append(score)

            if len(self.motion_history) == 5:
                avg = np.mean(self.motion_history)
                if avg > self.threshold:
                    fight = True

        self.prev_gray = gray
        return fight