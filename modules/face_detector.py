import cv2

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def detect_faces(img_gray):
    faces = face_cascade.detectMultiScale(img_gray, 1.3, 5)
    return faces
