import cv2
import numpy as np
import config


def preprocess_face(bgr_image, box):
    """
    Crop a face out of a frame using its bounding box, then normalize:
    grayscale -> resize to a fixed size -> histogram-equalize.
    Returns a single-channel numpy array ready for encoding/matching.
    """
    x, y, w, h = box
    crop = bgr_image[y:y + h, x:x + w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, config.FACE_SIZE, interpolation=cv2.INTER_AREA)
    normalized = cv2.equalizeHist(resized)
    return normalized


def decode_base64_image(b64_string):
    """Decode a data-URL / base64 webcam frame (sent from the browser) into a BGR image.
    Raises ValueError with a clear message if the frame is missing, empty, or corrupt
    (e.g. captured before the webcam stream was actually ready) instead of letting a
    cryptic cv2/None error bubble up as a 500."""
    import base64
    if not b64_string:
        raise ValueError("No image data received from the browser.")
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    try:
        data = base64.b64decode(b64_string)
    except Exception:
        raise ValueError("Image data was not valid base64.")
    if not data:
        raise ValueError("Image data was empty.")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError("Could not decode the captured frame — the webcam may not have been ready yet.")
    return img
