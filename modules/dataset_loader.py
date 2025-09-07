import os
import cv2
from .face_detector import detect_faces

def load_images_and_labels(dataset_path):
    faces = []
    labels = []
    label_names = []
    for filename in os.listdir(dataset_path):
        if filename.lower().endswith(('.jpg', '.png')):
            img_path = os.path.join(dataset_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            detected_faces = detect_faces(img)
            if len(detected_faces) == 0:
                print(f"No face detected in {filename}, skipping")
                continue
            (x, y, w, h) = detected_faces[0]
            face_roi = img[y:y+h, x:x+w]
            faces.append(face_roi)
            label = os.path.splitext(filename)[0]
            if label not in label_names:
                label_names.append(label)
            labels.append(label_names.index(label))
    return faces, labels, label_names
