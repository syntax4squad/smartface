import os
from functools import wraps
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, session, jsonify, send_file, flash
from werkzeug.security import check_password_hash, generate_password_hash

import config
import database
from recognition import matcher
from recognition.detector import detect_faces
from recognition.encoder import preprocess_face, decode_base64_image
from attendance import manager, reports

app = Flask(__name__)
app.secret_key = config.SECRET_KEY


@app.errorhandler(Exception)
def handle_any_error(e):
    """Any unhandled error on an /api/* route must come back as JSON, never an HTML
    error page — the frontend always calls response.json() on these and a stray HTML
    page breaks it with a confusing 'unexpected character' parse error. Non-API routes
    keep Flask's normal HTML error handling."""
    from werkzeug.exceptions import HTTPException
    if request.path.startswith("/api/"):
        message = str(e) if isinstance(e, ValueError) else f"Unexpected server error: {type(e).__name__}: {e}"
        app.logger.exception("Error handling %s", request.path)
        return jsonify({"ok": False, "status": "error", "message": message}), 200
    if isinstance(e, HTTPException):
        return e
    raise e


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"ok": False, "status": "error", "message": "Session expired — please log in again."}), 200
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def get_conn():
    return database.get_db()


@app.route("/", methods=["GET"])
def index():
    return redirect(url_for("dashboard") if "user_id" in session else url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        conn = get_conn()
        user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        conn.close()
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["name"] = user["name"]
            return redirect(url_for("dashboard"))
        flash("Invalid username or password.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    conn = get_conn()
    total_students = conn.execute("SELECT COUNT(*) c FROM students").fetchone()["c"]
    today = database.now_date()
    today_stats = conn.execute(
        "SELECT status, COUNT(*) c FROM attendance WHERE date = ? GROUP BY status", (today,)
    ).fetchall()
    stats = {"PRESENT": 0, "LATE": 0, "ABSENT": 0}
    for r in today_stats:
        stats[r["status"]] = r["c"]
    marked = sum(stats.values())
    rate = round(100 * (stats["PRESENT"] + stats["LATE"]) / marked, 1) if marked else 0

    recent = conn.execute(
        """SELECT s.name, c.class_name, c.subject, a.status, a.time, a.date
           FROM attendance a JOIN students s ON s.id = a.student_id
           JOIN classes c ON c.id = a.class_id
           ORDER BY a.id DESC LIMIT 8"""
    ).fetchall()
    classes = conn.execute("SELECT * FROM classes ORDER BY id DESC").fetchall()
    conn.close()

    return render_template(
        "dashboard.html", total_students=total_students, stats=stats, rate=rate,
        recent=recent, classes=classes, today=today,
    )


@app.route("/students", methods=["GET", "POST"])
@login_required
def students():
    conn = get_conn()
    if request.method == "POST":
        try:
            conn.execute(
                """INSERT INTO students (student_id, name, roll_number, class, section, email)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (request.form["student_id"], request.form["name"], request.form["roll_number"],
                 request.form["class"], request.form["section"], request.form["email"]),
            )
            conn.commit()
            flash(f"Student {request.form['name']} added. Now capture their face to enable recognition.")
        except Exception as e:
            flash(f"Could not add student: {e}")
    rows = conn.execute("SELECT * FROM students ORDER BY id DESC").fetchall()
    conn.close()
    return render_template("students.html", students=rows)


@app.route("/students/<int:db_id>/delete", methods=["POST"])
@login_required
def delete_student(db_id):
    conn = get_conn()
    row = conn.execute("SELECT student_id FROM students WHERE id = ?", (db_id,)).fetchone()
    conn.execute("DELETE FROM students WHERE id = ?", (db_id,))
    conn.commit()
    conn.close()
    if row:
        import shutil
        student_dir = os.path.join(config.FACES_DIR, row["student_id"])
        if os.path.isdir(student_dir):
            shutil.rmtree(student_dir)
    flash("Student and biometric data removed.")
    return redirect(url_for("students"))


@app.route("/register/<int:db_id>")
@login_required
def register_face(db_id):
    conn = get_conn()
    student = conn.execute("SELECT * FROM students WHERE id = ?", (db_id,)).fetchone()
    conn.close()
    if not student:
        flash("Student not found.")
        return redirect(url_for("students"))
    return render_template("register.html", student=student, needed=config.MIN_TRAINING_SAMPLES)


@app.route("/api/register_frame", methods=["POST"])
@login_required
def api_register_frame():
    """Receives one webcam frame from the browser, detects+saves a face sample."""
    data = request.get_json(silent=True) or {}
    if "student_id" not in data or "image" not in data:
        return jsonify({"ok": False, "message": "Malformed request from browser — no image received."})

    student_id = data["student_id"] 
    try:
        frame = decode_base64_image(data["image"])
    except ValueError as e:
        return jsonify({"ok": False, "message": str(e)})

    try:
        faces = detect_faces(frame)
    except Exception as e:
        return jsonify({"ok": False, "message": f"Face detection failed: {e}"})

    if len(faces) == 0:
        return jsonify({"ok": False, "message": "No face detected — center your face in view."})
    if len(faces) > 1:
        return jsonify({"ok": False, "message": "Multiple faces detected — only one person at a time."})

    box = max(faces, key=lambda f: f[2] * f[3])
    try:
        processed = preprocess_face(frame, box)
    except Exception as e:
        return jsonify({"ok": False, "message": f"Could not process the captured face: {e}"})

    student_dir = os.path.join(config.FACES_DIR, student_id)
    os.makedirs(student_dir, exist_ok=True)
    existing = len([f for f in os.listdir(student_dir) if f.endswith(".jpg")])

    import cv2
    sample_path = os.path.join(student_dir, f"{existing + 1}.jpg")
    try:
        ok = cv2.imwrite(sample_path, processed)
        if not ok:
            raise IOError(f"cv2.imwrite returned False for {sample_path}")
    except Exception as e:
        return jsonify({"ok": False, "message": f"Could not save the captured sample: {e}"})

    total = existing + 1
    return jsonify({"ok": True, "count": total, "needed": config.MIN_TRAINING_SAMPLES})


@app.route("/api/finish_registration", methods=["POST"])
@login_required
def api_finish_registration():
    conn = get_conn()
    trained = matcher.train_all(conn)
    conn.close()
    if not trained:
        return jsonify({"ok": False, "message": "No samples captured yet."})
    return jsonify({"ok": True, "message": "Face model trained successfully."})


@app.route("/classes", methods=["GET", "POST"])
@login_required
def classes():
    conn = get_conn()
    if request.method == "POST":
        conn.execute(
            """INSERT INTO classes (class_name, section, subject, teacher_id, start_time, late_after_minutes)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (request.form["class_name"], request.form["section"], request.form["subject"],
             session["user_id"], request.form["start_time"], int(request.form["late_after_minutes"])),
        )
        conn.commit()
        flash("Class created.")
    rows = conn.execute("SELECT * FROM classes ORDER BY id DESC").fetchall()
    conn.close()
    return render_template("classes.html", classes=rows)


@app.route("/attendance", methods=["GET"])
@login_required
def attendance_setup():
    conn = get_conn()
    classes_rows = conn.execute("SELECT * FROM classes ORDER BY class_name").fetchall()
    conn.close()
    return render_template("attendance.html", classes=classes_rows)


@app.route("/api/start_session", methods=["POST"])
@login_required
def api_start_session():
    class_id = int(request.form["class_id"])
    conn = get_conn()
    session_id = manager.start_session(conn, class_id)
    conn.close()
    return redirect(url_for("live_attendance", session_id=session_id))


@app.route("/attendance/live/<int:session_id>")
@login_required
def live_attendance(session_id):
    conn = get_conn()
    sess = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    cls = conn.execute("SELECT * FROM classes WHERE id = ?", (sess["class_id"],)).fetchone()
    roster_count = conn.execute(
        "SELECT COUNT(*) c FROM students WHERE class = ? AND (section = ? OR ? IS NULL)",
        (cls["class_name"], cls["section"], cls["section"]),
    ).fetchone()["c"]
    conn.close()
    return render_template("live.html", sess=sess, cls=cls, roster_count=roster_count)


@app.route("/api/recognize_frame", methods=["POST"])
@login_required
def api_recognize_frame():
    """Core recognition + attendance loop: one browser webcam frame in, one JSON result out."""
    data = request.get_json(silent=True) or {}
    if "session_id" not in data or "class_id" not in data or "image" not in data:
        return jsonify({"status": "error", "message": "Malformed request from browser — no image received."})

    session_id = data["session_id"]
    class_id = data["class_id"]
    try:
        frame = decode_base64_image(data["image"])
    except ValueError as e:
        return jsonify({"status": "error", "message": str(e)})

    try:
        result = matcher.identify(frame)
    except Exception as e:
        return jsonify({"status": "error", "message": f"Recognition failed: {e}"})
    if not result.get("found"):
        return jsonify({"status": "no_face"})
    if not result.get("known"):
        return jsonify({"status": "unknown", "confidence": result.get("confidence_pct", 0)})

    conn = get_conn()
    student = conn.execute("SELECT * FROM students WHERE id = ?", (result["student_db_id"],)).fetchone()
    outcome = manager.mark_attendance(conn, session_id, class_id, result["student_db_id"], result["confidence_pct"])
    conn.close()

    return jsonify({
        "status": "recognized",
        "already_marked": outcome == "ALREADY_MARKED",
        "attendance_status": None if outcome == "ALREADY_MARKED" else outcome,
        "name": student["name"],
        "roll_number": student["roll_number"],
        "confidence": result["confidence_pct"],
        "time": database.now_time(),
    })


@app.route("/api/session_status/<int:session_id>")
@login_required
def api_session_status(session_id):
    conn = get_conn()
    rows = conn.execute(
        """SELECT s.name, s.roll_number, a.status, a.time FROM attendance a
           JOIN students s ON s.id = a.student_id WHERE a.session_id = ? ORDER BY a.id DESC""",
        (session_id,),
    ).fetchall()
    summary = manager.session_summary(conn, session_id)
    conn.close()
    return jsonify({
        "marked": [dict(r) for r in rows],
        "summary": summary,
    })


@app.route("/api/end_session/<int:session_id>", methods=["POST"])
@login_required
def api_end_session(session_id):
    conn = get_conn()
    manager.end_session(conn, session_id)
    summary = manager.session_summary(conn, session_id)
    conn.close()
    return jsonify({"ok": True, "summary": summary})


@app.route("/attendance/summary/<int:session_id>")
@login_required
def session_summary_page(session_id):
    conn = get_conn()
    sess = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    cls = conn.execute("SELECT * FROM classes WHERE id = ?", (sess["class_id"],)).fetchone()
    rows = conn.execute(
        """SELECT s.name, s.roll_number, a.status, a.time, a.confidence FROM attendance a
           JOIN students s ON s.id = a.student_id WHERE a.session_id = ? ORDER BY s.name""",
        (session_id,),
    ).fetchall()
    summary = manager.session_summary(conn, session_id)
    conn.close()
    return render_template("summary.html", sess=sess, cls=cls, rows=rows, summary=summary)


@app.route("/history")
@login_required
def history():
    conn = get_conn()
    students_list = conn.execute("SELECT id, name, student_id FROM students ORDER BY name").fetchall()
    classes_list = conn.execute("SELECT id, class_name, subject FROM classes ORDER BY class_name").fetchall()

    student_id = request.args.get("student_id")
    class_id = request.args.get("class_id")
    start_date = request.args.get("start_date")
    end_date = request.args.get("end_date")

    query = """SELECT s.name, s.roll_number, c.class_name, c.subject, a.date, a.time, a.status
               FROM attendance a JOIN students s ON s.id = a.student_id
               JOIN classes c ON c.id = a.class_id WHERE 1=1"""
    params = []
    if student_id:
        query += " AND a.student_id = ?"; params.append(student_id)
    if class_id:
        query += " AND a.class_id = ?"; params.append(class_id)
    if start_date:
        query += " AND a.date >= ?"; params.append(start_date)
    if end_date:
        query += " AND a.date <= ?"; params.append(end_date)
    query += " ORDER BY a.date DESC, a.time DESC LIMIT 500"

    rows = conn.execute(query, params).fetchall()
    conn.close()

    total = len(rows)
    present = sum(1 for r in rows if r["status"] in ("PRESENT", "LATE"))
    pct = round(100 * present / total, 2) if total else 0

    return render_template(
        "history.html", rows=rows, students=students_list, classes=classes_list,
        total=total, present=present, pct=pct,
        filters={"student_id": student_id, "class_id": class_id, "start_date": start_date, "end_date": end_date},
    )


@app.route("/reports")
@login_required
def reports_page():
    conn = get_conn()
    classes_list = conn.execute("SELECT id, class_name, subject FROM classes ORDER BY class_name").fetchall()
    conn.close()
    return render_template("reports.html", classes=classes_list)


@app.route("/reports/export/<fmt>")
@login_required
def export_report(fmt):
    conn = get_conn()
    filters = dict(
        class_id=request.args.get("class_id") or None,
        start_date=request.args.get("start_date") or None,
        end_date=request.args.get("end_date") or None,
    )
    if fmt == "csv":
        path = reports.export_csv(conn, **filters)
    elif fmt == "pdf":
        path = reports.export_pdf(conn, **filters)
    else:
        conn.close()
        return "Unsupported format", 400
    conn.close()
    return send_file(path, as_attachment=True)


if __name__ == "__main__":
    database.init_db()
    os.makedirs(config.EXPORTS_DIR, exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5000)
