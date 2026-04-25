import sqlite3
import json
from pathlib import Path
from typing import Dict, Any, List
from cts.environment.models import AuditEntry

class TrialDatabase:
    def __init__(self, db_path: str = "artifacts/trial_data.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Patient Feedback Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS patient_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    week INTEGER,
                    patient_id INTEGER,
                    feedback TEXT,
                    strategy TEXT,
                    toxicity REAL,
                    response REAL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Audit Logs Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    week INTEGER,
                    rule_id TEXT,
                    severity TEXT,
                    message TEXT,
                    impact REAL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Training Metrics Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS training_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    step INTEGER,
                    mean_reward REAL,
                    goal_distribution TEXT, -- JSON string
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

    def log_feedback(self, week: int, patient_id: int, feedback: str, strategy: str, toxicity: float, response: float):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO patient_feedback (week, patient_id, feedback, strategy, toxicity, response) VALUES (?, ?, ?, ?, ?, ?)",
                (week, patient_id, feedback, strategy, toxicity, response)
            )

    def log_audit(self, entry: AuditEntry):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO audit_logs (week, rule_id, severity, message, impact) VALUES (?, ?, ?, ?, ?)",
                (entry.week, entry.rule_id, entry.severity, entry.message, entry.impact)
            )

    def log_training_metric(self, step: int, mean_reward: float, goal_dist: Dict[str, float]):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO training_metrics (step, mean_reward, goal_distribution) VALUES (?, ?, ?)",
                (step, mean_reward, json.dumps(goal_dist))
            )
