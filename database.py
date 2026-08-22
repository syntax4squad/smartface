import sqlite3
import os
from datetime import datetime
from werkzeug.security import generate_password_hash

import config


def get_db():
    os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    name TEXT NOT NULL,
    role TEXT DEFAULT 'teacher',
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    roll_number TEXT,
    class TEXT,
    section TEXT,
    email TEXT,
    face_trained INTEGER DEFAULT 0,
    lbph_label INTEGER,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS classes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_name TEXT NOT NULL,
    section TEXT,
    subject TEXT NOT NULL,
    teacher_id INTEGER,
    start_time TEXT DEFAULT '09:00',
    late_after_minutes INTEGER DEFAULT 10,
    FOREIGN KEY (teacher_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    start_time TEXT,
    end_time TEXT,
    status TEXT DEFAULT 'active',   -- active | ended
    FOREIGN KEY (class_id) REFERENCES classes(id)
);

CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    class_id INTEGER NOT NULL,
    session_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    status TEXT NOT NULL,       -- PRESENT | LATE | ABSENT
    confidence REAL,
    FOREIGN KEY (student_id) REFERENCES students(id),
    FOREIGN KEY (class_id) REFERENCES classes(id),
    FOREIGN KEY (session_id) REFERENCES sessions(id),
    UNIQUE(student_id, session_id)
);
"""


def init_db():
    conn = get_db()
    conn.executescript(SCHEMA)
    # seed a default teacher account if none exist
    existing = conn.execute("SELECT COUNT(*) c FROM users").fetchone()["c"]
    if existing == 0:
        conn.execute(
            "INSERT INTO users (username, password_hash, name, role) VALUES (?, ?, ?, ?)",
            (
                config.DEFAULT_ADMIN_USERNAME,
                generate_password_hash(config.DEFAULT_ADMIN_PASSWORD),
                config.DEFAULT_ADMIN_NAME,
                "teacher",
            ),
        )
    conn.commit()
    conn.close()


def now_date():
    return datetime.now().strftime("%Y-%m-%d")


def now_time():
    return datetime.now().strftime("%H:%M:%S")
