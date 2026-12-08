import sqlite3
import os
from datetime import datetime, timedelta

DB_PATH = "/home/capstonebooth/capstone_booth_app/smart_ppe_booth.db"
REPORTS_DIR = "/home/capstonebooth/capstone_booth_app/reports"

def init_db():
    """Initializes SQLite database and tables without overwriting existing data."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Inspections table with export tracking flag
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            status TEXT NOT NULL,
            confidence REAL NOT NULL,
            speed REAL NOT NULL,
            missing_items TEXT,
            exported INTEGER DEFAULT 0
        )
    ''')
    
    # Sanitizer Telemetry table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            water_pct REAL NOT NULL,
            flow_rate REAL NOT NULL
        )
    ''')

    # Export history log table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS export_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_type TEXT NOT NULL,
            period_key TEXT NOT NULL,
            filename TEXT NOT NULL,
            generated_at TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def log_inspection(timestamp, status, confidence, speed, missing_items):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    missing_str = ",".join(missing_items) if missing_items else ""
    cursor.execute('''
        INSERT INTO inspections (timestamp, status, confidence, speed, missing_items, exported)
        VALUES (?, ?, ?, ?, ?, 0)
    ''', (timestamp, status, confidence, speed, missing_str))
    conn.commit()
    conn.close()

def fetch_recent_inspections(limit=500):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('SELECT timestamp, status, confidence, speed, missing_items FROM inspections ORDER BY id DESC LIMIT ?', (limit,))
    rows = cursor.fetchall()
    conn.close()
    
    logs = []
    for r in rows:
        missing = r[4].split(",") if r[4] else []
        logs.append({
            'timestamp': r[0],
            'status': r[1],
            'confidence': r[2],
            'speed': r[3],
            'missing': missing
        })
    return logs[::-1]  # Return in chronological order

def record_export(report_type, period_key, filename):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO export_logs (report_type, period_key, filename, generated_at)
        VALUES (?, ?, ?, ?)
    ''', (report_type, period_key, filename, datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
    
    # Mark inspections matching this period as exported
    if report_type == 'Daily':
        cursor.execute('UPDATE inspections SET exported = 1 WHERE timestamp LIKE ?', (f"{period_key}%",))
    conn.commit()
    conn.close()

def enforce_35_day_retention_policy():
    """Deletes records older than 35 days ONLY if their reports have been exported."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cutoff_date = (datetime.now() - timedelta(days=35)).strftime('%Y-%m-%d')
    
    # Check if there are unexported records past the 35-day window
    cursor.execute('SELECT COUNT(*) FROM inspections WHERE timestamp < ? AND exported = 0', (cutoff_date,))
    unexported_count = cursor.fetchone()[0]
    
    if unexported_count > 0:
        print(f"Retention Notice: {unexported_count} records older than 35 days are pending export. Purge blocked.")
        conn.close()
        return False, unexported_count
    
    # Safe to purge old records that have been successfully exported
    cursor.execute('DELETE FROM inspections WHERE timestamp < ? AND exported = 1', (cutoff_date,))
    cursor.execute('DELETE FROM telemetry WHERE timestamp < ?', (cutoff_date,))
    conn.commit()
    conn.close()
    return True, 0