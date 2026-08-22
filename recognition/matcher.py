import json
import os
import cv2
import numpy as np

import config
from recognition.encoder import preprocess_face
from recognition.detector import largest_face


def _new_recognizer():
    return cv2.face.LBPHFaceRecognizer_create()


def _load_label_map():
    if not os.path.exists(config.LABEL_MAP_PATH):
        return {}
    with open(config.LABEL_MAP_PATH, "r") as f:
        return json.load(f)  # {"<lbph_label>": "<student_id (db row id)>"}


def _save_label_map(mapping):
    os.makedirs(os.path.dirname(config.LABEL_MAP_PATH), exist_ok=True)
    with open(config.LABEL_MAP_PATH, "w") as f:
        json.dump(mapping, f)


def train_all(db_conn):
    """
    Rebuild the LBPH model from every saved face sample on disk for every
    student who has captured samples. Called after each new registration.
    Simple and robust for hackathon-scale rosters (retrains in ms-to-seconds).
    """
    students = db_conn.execute(
        "SELECT id, student_id FROM students"
    ).fetchall()

    faces, labels, label_map = [], [], {}
    next_label = 0

    for student in students:
        student_dir = os.path.join(config.FACES_DIR, student["student_id"])
        if not os.path.isdir(student_dir):
            continue
        samples = [f for f in os.listdir(student_dir) if f.lower().endswith((".jpg", ".png"))]
        if not samples:
            continue

        label = next_label
        next_label += 1
        label_map[str(label)] = student["id"]

        for sample_file in samples:
            img_path = os.path.join(student_dir, sample_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, config.FACE_SIZE, interpolation=cv2.INTER_AREA)
            faces.append(img)
            labels.append(label)

        db_conn.execute(
            "UPDATE students SET face_trained = 1, lbph_label = ? WHERE id = ?",
            (label, student["id"]),
        )

    db_conn.commit()

    if not faces:
        return False  # nothing to train yet

    recognizer = _new_recognizer()
    recognizer.train(faces, np.array(labels))
    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
    recognizer.save(config.MODEL_PATH)
    _save_label_map(label_map)
    return True


_recognizer_cache = None
_label_map_cache = None
_model_mtime = None


def _get_recognizer():
    """Load (and cache) the trained model, reloading if it changed on disk."""
    global _recognizer_cache, _label_map_cache, _model_mtime
    if not os.path.exists(config.MODEL_PATH):
        return None, None
    mtime = os.path.getmtime(config.MODEL_PATH)
    if _recognizer_cache is None or mtime != _model_mtime:
        rec = _new_recognizer()
        rec.read(config.MODEL_PATH)
        _recognizer_cache = rec
        _label_map_cache = _load_label_map()
        _model_mtime = mtime
    return _recognizer_cache, _label_map_cache


def identify(bgr_frame):
    """
    Full pipeline for one frame: detect the largest face, normalize it,
    compare against known students, apply the confidence threshold.

    Returns a dict:
      {"found": False}                                     -- no face in frame
      {"found": True, "known": False, "box": (...)}         -- face seen, not confidently matched
      {"found": True, "known": True, "student_db_id": int,
       "confidence_pct": float, "box": (...)}                -- confident match
    """
    box = largest_face(bgr_frame)
    if box is None:
        return {"found": False}

    recognizer, label_map = _get_recognizer()
    if recognizer is None:
        return {"found": True, "known": False, "box": box}

    face_img = preprocess_face(bgr_frame, box)
    label, distance = recognizer.predict(face_img)

    # LBPH: LOWER distance = better match. Convert to an intuitive 0-100% confidence
    # for the UI, while still gating acceptance on the raw distance threshold.
    confidence_pct = max(0.0, 100.0 - distance)

    if distance > config.LBPH_CONFIDENCE_THRESHOLD:
        return {"found": True, "known": False, "box": box, "confidence_pct": round(confidence_pct, 1)}

    student_db_id = label_map.get(str(label))
    if student_db_id is None:
        return {"found": True, "known": False, "box": box}

    return {
        "found": True,
        "known": True,
        "student_db_id": student_db_id,
        "confidence_pct": round(confidence_pct, 1),
        "box": box,
    }
