
import database
from attendance.validator import compute_status


def start_session(conn, class_id):
    date = database.now_date()
    time = database.now_time()
    cur = conn.execute(
        "INSERT INTO sessions (class_id, date, start_time, status) VALUES (?, ?, ?, 'active')",
        (class_id, date, time),
    )
    conn.commit()
    return cur.lastrowid


def already_marked(conn, session_id, student_db_id):
    row = conn.execute(
        "SELECT id FROM attendance WHERE session_id = ? AND student_id = ?",
        (session_id, student_db_id),
    ).fetchone()
    return row is not None


def mark_attendance(conn, session_id, class_id, student_db_id, confidence_pct):
    """
    Duplicate-safe: returns the status string if this is a new mark,
    or "ALREADY_MARKED" if the student was already recorded this session.
    """
    if already_marked(conn, session_id, student_db_id):
        return "ALREADY_MARKED"

    cls = conn.execute("SELECT start_time, late_after_minutes FROM classes WHERE id = ?", (class_id,)).fetchone()
    status = compute_status(cls["start_time"], cls["late_after_minutes"])

    conn.execute(
        """INSERT INTO attendance (student_id, class_id, session_id, date, time, status, confidence)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (student_db_id, class_id, session_id, database.now_date(), database.now_time(), status, confidence_pct),
    )
    conn.commit()
    return status


def end_session(conn, session_id):
    """Mark ABSENT for every student in the class who wasn't recognized this session."""
    session = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    class_id = session["class_id"]
    cls = conn.execute("SELECT * FROM classes WHERE id = ?", (class_id,)).fetchone()

    roster = conn.execute(
        "SELECT id FROM students WHERE class = ? AND (section = ? OR ? IS NULL)",
        (cls["class_name"], cls["section"], cls["section"]),
    ).fetchall()

    marked_ids = {
        r["student_id"]
        for r in conn.execute("SELECT student_id FROM attendance WHERE session_id = ?", (session_id,)).fetchall()
    }

    for student in roster:
        if student["id"] not in marked_ids:
            conn.execute(
                """INSERT OR IGNORE INTO attendance (student_id, class_id, session_id, date, time, status, confidence)
                   VALUES (?, ?, ?, ?, ?, 'ABSENT', NULL)""",
                (student["id"], class_id, session_id, session["date"], database.now_time()),
            )

    conn.execute("UPDATE sessions SET status = 'ended', end_time = ? WHERE id = ?", (database.now_time(), session_id))
    conn.commit()


def session_summary(conn, session_id):
    rows = conn.execute(
        """SELECT a.status, COUNT(*) c FROM attendance a WHERE a.session_id = ? GROUP BY a.status""",
        (session_id,),
    ).fetchall()
    summary = {"PRESENT": 0, "LATE": 0, "ABSENT": 0}
    for r in rows:
        summary[r["status"]] = r["c"]
    summary["total_marked"] = sum(summary.values())
    return summary
