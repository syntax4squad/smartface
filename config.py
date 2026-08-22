import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---  ---
DB_PATH = os.path.join(BASE_DIR, "database", "attendance.db")
FACES_DIR = os.path.join(BASE_DIR, "students", "registered_faces")
MODEL_PATH = os.path.join(BASE_DIR, "models", "trainer.yml")
LABEL_MAP_PATH = os.path.join(BASE_DIR, "models", "label_map.json")
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")
HAAR_CASCADE_BUNDLED = os.path.join(BASE_DIR, "recognition", "data", "haarcascade_frontalface_default.xml")
try:
    HAAR_CASCADE_FALLBACK = os.path.join(__import__("cv2").data.haarcascades, "haarcascade_frontalface_default.xml")
except Exception:
    HAAR_CASCADE_FALLBACK = None
HAAR_CASCADE = HAAR_CASCADE_BUNDLED if os.path.exists(HAAR_CASCADE_BUNDLED) else HAAR_CASCADE_FALLBACK

FACE_SIZE = (200, 200)         
MIN_TRAINING_SAMPLES = 15        
LBPH_CONFIDENCE_THRESHOLD = 75   
DETECT_SCALE_FACTOR = 1.15
DETECT_MIN_NEIGHBORS = 6
DETECT_MIN_SIZE = (80, 80)

DEFAULT_LATE_AFTER_MINUTES = 10  
RECOGNITION_COOLDOWN_SECONDS = 3 

SECRET_KEY = "smartface-hackathon-dev-key-change-me"
DEFAULT_ADMIN_USERNAME = "admin"
DEFAULT_ADMIN_PASSWORD = "admin123"
DEFAULT_ADMIN_NAME = "Admin Teacher"
