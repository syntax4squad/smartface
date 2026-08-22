from datetime import datetime, timedelta


def compute_status(class_start_time_str, late_after_minutes, now_dt=None):
    """
    class_start_time_str: "HH:MM"
    Returns "PRESENT" or "LATE" based on the current time vs the cutoff.
    """
    now_dt = now_dt or datetime.now()
    h, m = map(int, class_start_time_str.split(":"))
    start_dt = now_dt.replace(hour=h, minute=m, second=0, microsecond=0)
    late_cutoff = start_dt + timedelta(minutes=late_after_minutes)

    if now_dt <= late_cutoff:
        return "PRESENT"
    return "LATE"


def is_confident_match(recognition_result):
    """A match may only produce attendance if it's a known, confident identification."""
    return bool(recognition_result.get("found") and recognition_result.get("known"))
