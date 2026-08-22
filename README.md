# Smart Attendance

Face recognition based attendance system. Teacher logs in, starts a class session, students get scanned through the webcam and marked present automatically instead of doing roll call by hand.

Built with Flask + OpenCV. No external face recognition service, no dlib — just OpenCV's built in LBPH recognizer so it runs anywhere without a painful install.

## Stack

- Flask + SQLite for the backend
- OpenCV (Haar cascade for detection, LBPH for recognition)
- Plain HTML/CSS templates, webcam access through `getUserMedia` in the browser
- reportlab for PDF exports

Went with LBPH instead of the usual `face_recognition`/dlib combo mainly because dlib is a nightmare to build on some machines and this needed to just work. It's not as accurate as a proper embedding model but it's good enough for a classroom-sized roster and trains almost instantly.

## Folder layout

```
app.py                 routes, all the Flask stuff
config.py              thresholds, paths, default admin creds
database.py            schema + db helpers

recognition/
  detector.py           finds faces in a frame (haar cascade)
  encoder.py             crops/normalizes a face before matching
  matcher.py              trains + runs the LBPH model

attendance/
  manager.py             session start/end, marking attendance, absences
  validator.py            present vs late logic
  reports.py              csv/pdf export

templates/              all the pages
static/css/style.css    styling
students/registered_faces/   saved face samples, per student
models/                 trained model + label map (created after first training run)
database/               sqlite file goes here
exports/                generated reports land here
```

## Running it

**Linux / macOS**

```bash
git clone https://github.com/syntax4squad/smartface.git
cd smartface
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

**Windows**

```bash
git clone https://github.com/syntax4squad/smartface.git (Run on git console.)
cd smartface
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open `http://localhost:5000`. Use Chrome or Edge, webcam access needs localhost/https.

Login is `admin` / `admin123` by default — obviously change that in `config.py` before this touches anything real.

## How to use it

1. Go to **Classes**, add one (name, subject, start time, how many minutes late = late).
2. Go to **Students**, add a student, then hit **Capture face** — it grabs ~15 frames while you move your head around a bit, then trains the model.
3. **Take attendance** → pick the class → start session. Leave the webcam on, faces get recognized live and checked off. Same face won't get marked twice.
4. **End session** and anyone on the roster who never got recognized gets marked absent automatically.
5. **History** / **Reports** for filtering and exporting to CSV or PDF.

## Known limitations

- LBPH struggles a bit with bad lighting or if someone's face is at an angle — a deep learning model would do better but needs heavier dependencies.
- No liveness check right now, so in theory a photo held up to the camera could fool it. Would need a blink/movement check to fix, haven't gotten to it.
- Only one face processed per frame during registration (assumes one person in front of the camera at a time).
- Attendance stats/analytics (like flagging students with low attendance) aren't built yet, would just need a query over the `attendance` table grouped by student.
