import cv2
import logging

class VideoProcessor:
    """Handles video reading and frame extraction."""
    def __init__(self, video_path):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            logging.error(f"Cannot open video: {video_path}")
            raise ValueError(f"Cannot open video: {video_path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        logging.info(f"Opened video {video_path} with FPS: {self.fps}")

    def get_next_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def release(self):
        self.cap.release()
