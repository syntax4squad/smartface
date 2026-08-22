import csv
import os
from datetime import datetime

import config


def _rows_for_export(conn, class_id=None, student_id=None, start_date=None, end_date=None):
    query = """
        SELECT s.name, s.roll_number, s.student_id AS roll_id, c.class_name, c.section, c.subject,
               a.date, a.time, a.status, a.confidence
        FROM attendance a
        JOIN students s ON s.id = a.student_id
        JOIN classes c ON c.id = a.class_id
        WHERE 1=1
    """
    params = []
    if class_id:
        query += " AND a.class_id = ?"
        params.append(class_id)
    if student_id:
        query += " AND a.student_id = ?"
        params.append(student_id)
    if start_date:
        query += " AND a.date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND a.date <= ?"
        params.append(end_date)
    query += " ORDER BY a.date DESC, a.time DESC"
    return conn.execute(query, params).fetchall()


def export_csv(conn, filename=None, **filters):
    os.makedirs(config.EXPORTS_DIR, exist_ok=True)
    filename = filename or f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    path = os.path.join(config.EXPORTS_DIR, filename)

    rows = _rows_for_export(conn, **filters)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Student ID", "Name", "Roll No", "Class", "Section", "Subject", "Date", "Time", "Status", "Confidence"])
        for r in rows:
            writer.writerow([r["roll_id"], r["name"], r["roll_number"], r["class_name"], r["section"],
                              r["subject"], r["date"], r["time"], r["status"], r["confidence"]])
    return path


def export_pdf(conn, filename=None, **filters):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm

    os.makedirs(config.EXPORTS_DIR, exist_ok=True)
    filename = filename or f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    path = os.path.join(config.EXPORTS_DIR, filename)

    rows = _rows_for_export(conn, **filters)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(path, pagesize=landscape(A4))
    elements = [Paragraph("SmartFace Attendance Report", styles["Title"]), Spacer(1, 0.5 * cm)]

    data = [["Student ID", "Name", "Roll No", "Class", "Section", "Subject", "Date", "Time", "Status"]]
    present = late = absent = 0
    for r in rows:
        data.append([r["roll_id"], r["name"], r["roll_number"], r["class_name"], r["section"],
                     r["subject"], r["date"], r["time"], r["status"]])
        if r["status"] == "PRESENT":
            present += 1
        elif r["status"] == "LATE":
            late += 1
        elif r["status"] == "ABSENT":
            absent += 1

    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b232c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f4f7")]),
    ]))
    elements.append(table)
    elements.append(Spacer(1, 0.5 * cm))
    total = present + late + absent
    pct = round(100 * (present + late) / total, 1) if total else 0
    elements.append(Paragraph(f"Present: {present} &nbsp;&nbsp; Late: {late} &nbsp;&nbsp; Absent: {absent} &nbsp;&nbsp; Attendance: {pct}%", styles["Normal"]))

    doc.build(elements)
    return path
