import cv2
import os
import config

_cascade = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        if not config.HAAR_CASCADE or not os.path.exists(config.HAAR_CASCADE):
            raise RuntimeError(
                f"Haar cascade file not found at {config.HAAR_CASCADE}. "
                f"It should be bundled at recognition/data/haarcascade_frontalface_default.xml — "
                f"make sure that file exists in your copy of the project."
            )
        cascade = cv2.CascadeClassifier(config.HAAR_CASCADE)
        if cascade.empty():
            raise RuntimeError(
                f"OpenCV could not load the Haar cascade at {config.HAAR_CASCADE} (file may be corrupt or truncated)."
            )
        _cascade = cascade
    return _cascade


def detect_faces(bgr_image):
    """
    Returns a list of (x, y, w, h) bounding boxes for faces found in the image.
    """
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    cascade = _get_cascade()
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=config.DETECT_SCALE_FACTOR,
        minNeighbors=config.DETECT_MIN_NEIGHBORS,
        minSize=config.DETECT_MIN_SIZE,
    )
    return list(faces)


def largest_face(bgr_image):
    """Convenience helper for registration: assume one student per frame,
    return the largest detected face box (or None)."""
    faces = detect_faces(bgr_image)
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])
