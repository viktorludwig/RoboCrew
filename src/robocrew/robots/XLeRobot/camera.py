import time

import cv2
from robocrew.core.utils import basic_augmentation

class RobotCamera:
    def __init__(self, usb_port):
        self.usb_port = usb_port
        self.capture = cv2.VideoCapture(usb_port)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def release(self):
        self.capture.release()
        
    def reopen(self):
        self.capture.open(self.usb_port)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def capture_image(self, camera_fov=120, center_angle=0, navigation_mode="normal"):
        frame = None
        for attempt in range(5):
            if not self.capture.isOpened():
                self.reopen()
                time.sleep(0.2)
            self.capture.grab() # Clear the buffer
            ok, frame = self.capture.read()
            if ok and frame is not None:
                break
            if attempt == 1:
                self.release()
            time.sleep(0.1)
        if frame is None:
            raise RuntimeError(f"Failed to capture image from camera '{self.usb_port}'. Check the camera path and whether another process is using it.")
        frame = basic_augmentation(frame, h_fov=camera_fov, center_angle=center_angle, navigation_mode=navigation_mode)
        _, buffer = cv2.imencode('.jpg', frame)
        return buffer.tobytes()