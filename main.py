import cv2
from modules.dataset_loader import load_images_and_labels
from modules.face_detector import detect_faces
from modules.face_recognizer import FaceRecognizer
from modules.utils import draw_label_box

dataset_path = './dataset'

def main():
    faces, labels, label_names = load_images_and_labels(dataset_path)

    if len(faces) == 0:
        print("No faces found in dataset.")
        return

    recognizer = FaceRecognizer()
    recognizer.train(faces, labels)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected_faces = detect_faces(gray_frame)

        for (x, y, w, h) in detected_faces:
            face_roi = gray_frame[y:y+h, x:x+w]

            label_id, confidence = recognizer.predict(face_roi)

            name = label_names[label_id] if confidence < 100 else "Unknown"
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            text = f"{name} ({100 - confidence:.1f}%)"

            draw_label_box(frame, text, (x, y, w, h), color)

        cv2.imshow('Face Recognition LBPH', frame)

        if cv2.waitKey(1) & 0xFF == 27: # Press Escape to quit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
