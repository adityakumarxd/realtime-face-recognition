import cv2


def draw_label_box(image, text, rect, color=(0, 255, 0)):
    x, y, w, h = rect
    cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)
    cv2.putText(image, text, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
