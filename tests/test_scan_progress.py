"""Tests that scan-stage updates and final run status are saved to SQLite.

These checks help identify regressions in the progress information shown for a scan.
"""

import gc
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.database import IntelDatabase


class ScanProgressTests(unittest.TestCase):
    def test_run_stage_and_final_status_are_persisted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db = IntelDatabase(db_path=Path(temp_dir) / "intel.db")
            run_id = db.start_run_log("INCREMENTAL_SCAN")

            self.assertEqual(db.get_run_status(run_id)["current_stage"], "Starting scan")

            db.update_run_stage(run_id, "Collecting competitor news")
            self.assertEqual(db.get_run_status(run_id)["current_stage"], "Collecting competitor news")

            db.finish_run_log(
                run_id=run_id,
                articles_fetched=4,
                events_inserted=2,
                duplicates_skipped=1,
                llm_calls_used=3,
                status="COMPLETED",
                notes="since_date=2026-11-25",
            )
            status = db.get_run_status(run_id)
            self.assertEqual(status["status"], "COMPLETED")
            self.assertEqual(status["current_stage"], "Completed")
            self.assertEqual(status["articles_fetched"], 4)
            self.assertEqual(status["events_inserted"], 2)
            self.assertEqual(status["duplicates_skipped"], 1)
            del db
            gc.collect()

    def test_existing_run_logs_get_progress_column(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "intel.db"
            conn = sqlite3.connect(db_path)
            conn.execute(
                """
                CREATE TABLE run_logs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_type TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    articles_fetched INTEGER NOT NULL DEFAULT 0,
                    events_inserted INTEGER NOT NULL DEFAULT 0,
                    duplicates_skipped INTEGER NOT NULL DEFAULT 0,
                    llm_calls_used INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'RUNNING',
                    notes TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.commit()
            conn.close()

            db = IntelDatabase(db_path=db_path)
            conn = db._connect(read_only=True)
            try:
                columns = {row["name"] for row in conn.execute("PRAGMA table_info(run_logs)")}
            finally:
                conn.close()
            self.assertIn("current_stage", columns)
            self.assertEqual(db.get_run_status(999), None)
            del db
            gc.collect()


if __name__ == "__main__":
    unittest.main()
