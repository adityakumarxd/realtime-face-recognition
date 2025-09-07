import cv2
import numpy as np


class FaceRecognizer:
    def __init__(self):
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()

    def train(self, faces, labels):
        self.recognizer.train(faces, np.array(labels))

    def predict(self, face):
        label_id, confidence = self.recognizer.predict(face)
        return label_id, confidence
