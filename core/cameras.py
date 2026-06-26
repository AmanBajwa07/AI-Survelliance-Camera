import cv2

class CameraManager:
    def __init__(self, sources=[0]):
        self.caps = [cv2.VideoCapture(src) for src in sources]

    def read_frames(self):
        frames = []

        for cap in self.caps:
            ret, frame = cap.read()
            if ret:
                frames.append(frame)

        return frames

    def release(self):
        for cap in self.caps:
            cap.release()
  