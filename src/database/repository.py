"""Repository layer for SafeGate AI SQLite persistence."""

from __future__ import annotations

import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any

from src.perception.plate_utils import fuzzy_match_plate, normalize_plate_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "safegate.db"


class GateRepository:
    """Thread-safe SQLite repository for residents, visitor passes, and gate access logs."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        """Connect to SQLite (thread-safe), enable WAL for disk DBs, and migrate schema."""
        self._lock = threading.RLock()
        if str(db_path) == ":memory:":
            self.db_path: str | Path = ":memory:"
            self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            self.db_path = Path(db_path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            with self._lock:
                self.conn.execute("PRAGMA journal_mode=WAL")
                self.conn.execute("PRAGMA synchronous=NORMAL")

        self.cursor = self.conn.cursor()
        self.create_tables()

    def _table_columns(self, table_name: str) -> set[str]:
        """Return existing column names for a SQLite table."""
        rows = self.conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        return {row[1] for row in rows}

    def _ensure_columns(
        self,
        table_name: str,
        migrations: dict[str, str],
    ) -> None:
        """Add missing columns safely via ALTER TABLE without disturbing existing rows."""
        existing = self._table_columns(table_name)
        for col_name, col_def in migrations.items():
            if col_name not in existing:
                self.conn.execute(
                    f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}"
                )

    def create_tables(self) -> None:
        """Create Residents, Visitors, and Access_Logs tables and apply safe column migrations."""
        with self._lock:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS Residents (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    plate_number TEXT UNIQUE NOT NULL,
                    apartment_num TEXT,
                    phone TEXT DEFAULT '',
                    vehicle_model TEXT DEFAULT '',
                    is_active INTEGER DEFAULT 1,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._ensure_columns(
                "Residents",
                {
                    "phone": "TEXT DEFAULT ''",
                    "vehicle_model": "TEXT DEFAULT ''",
                    "is_active": "INTEGER DEFAULT 1",
                    "created_at": "TEXT DEFAULT ''",
                },
            )

            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS Visitors (
                    id INTEGER PRIMARY KEY,
                    visitor_name TEXT NOT NULL,
                    plate_number TEXT NOT NULL,
                    host_apartment TEXT NOT NULL,
                    valid_until DATETIME NOT NULL,
                    is_revoked INTEGER DEFAULT 0,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS Access_Logs (
                    id INTEGER PRIMARY KEY,
                    plate_number TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    status TEXT NOT NULL,
                    action TEXT DEFAULT '',
                    strategy TEXT DEFAULT '',
                    confidence REAL DEFAULT 0.0,
                    latency_ms REAL DEFAULT 0.0,
                    notes TEXT DEFAULT ''
                )
                """
            )
            self._ensure_columns(
                "Access_Logs",
                {
                    "action": "TEXT DEFAULT ''",
                    "strategy": "TEXT DEFAULT ''",
                    "confidence": "REAL DEFAULT 0.0",
                    "latency_ms": "REAL DEFAULT 0.0",
                    "notes": "TEXT DEFAULT ''",
                },
            )

            self.conn.commit()

    def log_access(
        self,
        plate_number: str,
        status: str,
        *,
        action: str = "",
        strategy: str = "",
        confidence: float = 0.0,
        latency_ms: float = 0.0,
        notes: str = "",
    ) -> int:
        """Insert an access attempt record into Access_Logs and return its row id."""
        with self._lock:
            cur = self.conn.execute(
                """
                INSERT INTO Access_Logs (
                    plate_number, status, action, strategy, confidence, latency_ms, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plate_number,
                    status,
                    action,
                    strategy,
                    float(confidence),
                    float(latency_ms),
                    notes,
                ),
            )
            self.conn.commit()
            return int(cur.lastrowid or 0)

    def verify_resident(
        self,
        plate_number: str,
        max_fuzzy_distance: int = 0,
    ) -> dict[str, Any] | None:
        """Look up an active resident by exact plate match or optional Levenshtein fuzzy match."""
        normalized = normalize_plate_text(plate_number) or str(plate_number).strip()
        if not normalized:
            return None

        with self._lock:
            rows = self.conn.execute(
                """
                SELECT id, name, plate_number, apartment_num, vehicle_model
                FROM Residents
                WHERE COALESCE(is_active, 1) = 1
                ORDER BY id
                """
            ).fetchall()

        # 1. Exact match (comparing raw stored plate and its normalized form)
        for row in rows:
            res_id, name, stored_plate, apartment_num, vehicle_model = row
            stored_norm = normalize_plate_text(stored_plate) or stored_plate
            if stored_plate == normalized or stored_norm == normalized:
                return {
                    "id": res_id,
                    "name": name,
                    "plate_number": stored_plate,
                    "apartment_num": apartment_num or "",
                    "vehicle_model": vehicle_model or "",
                    "match_type": "exact",
                    "edit_distance": 0,
                }

        # 2. Optional bounded fuzzy match for OCR tolerance
        if max_fuzzy_distance > 0 and rows:
            candidates = [row[2] for row in rows]
            matched_plate, dist = fuzzy_match_plate(
                normalized,
                candidates,
                max_distance=max_fuzzy_distance,
            )
            if matched_plate is not None:
                for row in rows:
                    if row[2] == matched_plate:
                        res_id, name, stored_plate, apartment_num, vehicle_model = row
                        return {
                            "id": res_id,
                            "name": name,
                            "plate_number": stored_plate,
                            "apartment_num": apartment_num or "",
                            "vehicle_model": vehicle_model or "",
                            "match_type": "fuzzy",
                            "edit_distance": dist,
                        }

        return None

    def verify_visitor(self, plate_number: str) -> dict[str, Any] | None:
        """Return an active, non-expired, non-revoked visitor pass matching plate_number."""
        normalized = normalize_plate_text(plate_number) or str(plate_number).strip()
        if not normalized:
            return None

        with self._lock:
            rows = self.conn.execute(
                """
                SELECT id, visitor_name, plate_number, host_apartment, valid_until
                FROM Visitors
                WHERE COALESCE(is_revoked, 0) = 0
                  AND datetime(valid_until) >= datetime('now')
                ORDER BY id DESC
                """
            ).fetchall()

        for row in rows:
            vis_id, visitor_name, stored_plate, host_apartment, valid_until = row
            stored_norm = normalize_plate_text(stored_plate) or stored_plate
            if stored_plate == normalized or stored_norm == normalized:
                return {
                    "id": vis_id,
                    "visitor_name": visitor_name,
                    "plate_number": stored_plate,
                    "host_apartment": host_apartment,
                    "valid_until": valid_until,
                }
        return None

    def check_and_log_vehicle(
        self,
        plate_number: str,
        *,
        max_fuzzy_distance: int = 0,
    ) -> bool:
        """Check if a plate belongs to an active resident, log the attempt, and return access status."""
        normalized = normalize_plate_text(plate_number) or str(plate_number).strip()
        resident = self.verify_resident(
            normalized,
            max_fuzzy_distance=max_fuzzy_distance,
        )

        if resident is not None:
            if resident["match_type"] == "fuzzy":
                status = "Authorized Resident (Fuzzy Match)"
                notes = f"Matched {resident['plate_number']} (dist={resident['edit_distance']})"
            else:
                status = "Authorized Resident"
                notes = f"Resident: {resident['name']} ({resident['apartment_num']})"
            self.log_access(
                resident["plate_number"],
                status,
                action="OPEN",
                strategy="ResidentVerificationStrategy",
                notes=notes,
            )
            return True

        self.log_access(
            normalized,
            "Unknown/Visitor",
            action="DENY",
            strategy="ResidentVerificationStrategy",
        )
        return False

    def get_recent_logs(self, limit: int = 10) -> list[tuple[int, str, str, str]]:
        """Return the most recent access log entries ordered newest-first."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, plate_number, timestamp, status FROM Access_Logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return list(rows)

    def get_detailed_logs(
        self,
        limit: int = 200,
        status_filter: str | None = None,
        plate_search: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return detailed access logs with action, strategy, confidence, and latency."""
        query = (
            "SELECT id, plate_number, timestamp, status, action, strategy, "
            "confidence, latency_ms, notes FROM Access_Logs WHERE 1=1"
        )
        params: list[Any] = []

        if status_filter and status_filter != "All":
            query += " AND status = ?"
            params.append(status_filter)

        if plate_search and plate_search.strip():
            term = f"%{plate_search.strip()}%"
            norm_term = normalize_plate_text(plate_search)
            if norm_term:
                query += " AND (plate_number LIKE ? OR plate_number LIKE ? OR notes LIKE ?)"
                params.extend([term, f"%{norm_term}%", term])
            else:
                query += " AND (plate_number LIKE ? OR notes LIKE ?)"
                params.extend([term, term])

        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with self._lock:
            rows = self.conn.execute(query, params).fetchall()

        return [
            {
                "id": r[0],
                "plate_number": r[1],
                "timestamp": r[2],
                "status": r[3],
                "action": r[4] or ("OPEN" if "Authorized" in r[3] or "Emergency" in r[3] else "DENY"),
                "strategy": r[5] or "",
                "confidence": float(r[6] or 0.0),
                "latency_ms": float(r[7] or 0.0),
                "notes": r[8] or "",
            }
            for r in rows
        ]

    def list_residents(
        self,
        search: str = "",
        active_only: bool = False,
    ) -> list[dict[str, Any]]:
        """List residents with optional text search and active filter."""
        query = (
            "SELECT id, name, plate_number, apartment_num, phone, vehicle_model, "
            "COALESCE(is_active, 1), created_at FROM Residents WHERE 1=1"
        )
        params: list[Any] = []
        if active_only:
            query += " AND COALESCE(is_active, 1) = 1"
        if search and search.strip():
            term = f"%{search.strip()}%"
            norm_term = normalize_plate_text(search)
            if norm_term:
                query += (
                    " AND (name LIKE ? OR plate_number LIKE ? OR plate_number LIKE ? "
                    "OR apartment_num LIKE ?)"
                )
                params.extend([term, term, f"%{norm_term}%", term])
            else:
                query += " AND (name LIKE ? OR plate_number LIKE ? OR apartment_num LIKE ?)"
                params.extend([term, term, term])
        query += " ORDER BY id"

        with self._lock:
            rows = self.conn.execute(query, params).fetchall()

        return [
            {
                "id": r[0],
                "name": r[1],
                "plate_number": r[2],
                "apartment_num": r[3] or "",
                "phone": r[4] or "",
                "vehicle_model": r[5] or "",
                "is_active": bool(r[6]),
                "created_at": r[7] or "",
            }
            for r in rows
        ]

    def add_resident(
        self,
        name: str,
        plate_number: str,
        apartment_num: str,
        phone: str = "",
        vehicle_model: str = "",
    ) -> int:
        """Normalize an Egyptian plate and insert a new resident record."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Resident name cannot be empty.")

        normalized_plate = normalize_plate_text(plate_number)
        if not normalized_plate:
            raise ValueError("Plate number must contain valid Arabic letters or digits.")

        with self._lock:
            cur = self.conn.execute(
                """
                INSERT INTO Residents (name, plate_number, apartment_num, phone, vehicle_model, is_active)
                VALUES (?, ?, ?, ?, ?, 1)
                """,
                (
                    clean_name,
                    normalized_plate,
                    apartment_num.strip(),
                    phone.strip(),
                    vehicle_model.strip(),
                ),
            )
            self.conn.commit()
            return int(cur.lastrowid or 0)

    def register_resident_from_ocr(
        self,
        plate_number: str,
        *,
        vehicle_model: str = "",
        confidence: float = 0.0,
        source_note: str = "Auto-OCR",
    ) -> dict[str, Any]:
        """Auto-register a resident directly from OCR-extracted plate data with no manual input."""
        normalized_plate = normalize_plate_text(plate_number)
        if not normalized_plate:
            raise ValueError("OCR output does not contain a valid Egyptian plate.")

        with self._lock:
            existing_rows = self.conn.execute(
                "SELECT id, name, plate_number, is_active FROM Residents ORDER BY id"
            ).fetchall()
            for res_id, name, stored_plate, is_active in existing_rows:
                stored_norm = normalize_plate_text(stored_plate) or stored_plate
                if stored_plate == normalized_plate or stored_norm == normalized_plate:
                    return {
                        "status": "duplicate",
                        "resident_id": int(res_id),
                        "plate_number": stored_plate,
                        "name": name,
                        "is_active": bool(is_active),
                    }

            auto_name = f"Resident {normalized_plate}"
            auto_model = vehicle_model.strip() or "Vehicle"
            cur = self.conn.execute(
                """
                INSERT INTO Residents (name, plate_number, apartment_num, phone, vehicle_model, is_active)
                VALUES (?, ?, ?, '', ?, 1)
                """,
                (auto_name, normalized_plate, source_note.strip() or "Auto-OCR", auto_model),
            )
            self.conn.commit()
            return {
                "status": "created",
                "resident_id": int(cur.lastrowid or 0),
                "plate_number": normalized_plate,
                "name": auto_name,
                "vehicle_model": auto_model,
                "apartment_num": source_note.strip() or "Auto-OCR",
                "confidence": float(confidence),
            }

    def update_resident(
        self,
        resident_id: int,
        *,
        name: str | None = None,
        plate_number: str | None = None,
        apartment_num: str | None = None,
        phone: str | None = None,
        vehicle_model: str | None = None,
        is_active: bool | None = None,
    ) -> bool:
        """Update selected fields on an existing resident record."""
        updates: list[str] = []
        params: list[Any] = []

        if name is not None:
            clean_name = name.strip()
            if not clean_name:
                raise ValueError("Resident name cannot be empty.")
            updates.append("name = ?")
            params.append(clean_name)
        if plate_number is not None:
            normalized_plate = normalize_plate_text(plate_number)
            if not normalized_plate:
                raise ValueError("Plate number must contain valid Arabic letters or digits.")
            updates.append("plate_number = ?")
            params.append(normalized_plate)
        if apartment_num is not None:
            updates.append("apartment_num = ?")
            params.append(apartment_num.strip())
        if phone is not None:
            updates.append("phone = ?")
            params.append(phone.strip())
        if vehicle_model is not None:
            updates.append("vehicle_model = ?")
            params.append(vehicle_model.strip())
        if is_active is not None:
            updates.append("is_active = ?")
            params.append(1 if is_active else 0)

        if not updates:
            return False

        params.append(int(resident_id))
        with self._lock:
            cur = self.conn.execute(
                f"UPDATE Residents SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            self.conn.commit()
            return cur.rowcount > 0

    def delete_resident(self, resident_id: int) -> bool:
        """Remove a resident record by id."""
        with self._lock:
            cur = self.conn.execute(
                "DELETE FROM Residents WHERE id = ?",
                (int(resident_id),),
            )
            self.conn.commit()
            return cur.rowcount > 0

    def clear_access_logs(self) -> int:
        """Delete all records from Access_Logs and return the number of rows removed."""
        with self._lock:
            cur = self.conn.execute("DELETE FROM Access_Logs")
            self.conn.commit()
            return int(cur.rowcount or 0)

    def clear_all_data(self) -> None:
        """Remove all rows from Access_Logs, Visitors, and Residents."""
        with self._lock:
            self.conn.execute("DELETE FROM Access_Logs")
            self.conn.execute("DELETE FROM Visitors")
            self.conn.execute("DELETE FROM Residents")
            self.conn.commit()

    def add_visitor(
        self,
        visitor_name: str,
        plate_number: str,
        host_apartment: str,
        valid_hours: float = 24.0,
    ) -> int:
        """Create a temporary visitor gate pass valid for valid_hours from now."""
        clean_name = visitor_name.strip()
        if not clean_name:
            raise ValueError("Visitor name cannot be empty.")
        normalized_plate = normalize_plate_text(plate_number)
        if not normalized_plate:
            raise ValueError("Visitor plate must contain valid Arabic letters or digits.")

        hours = float(valid_hours)
        modifier = f"+{hours:.4f} hours" if hours >= 0 else f"{hours:.4f} hours"

        with self._lock:
            cur = self.conn.execute(
                """
                INSERT INTO Visitors (visitor_name, plate_number, host_apartment, valid_until, is_revoked)
                VALUES (?, ?, ?, datetime('now', ?), 0)
                """,
                (clean_name, normalized_plate, host_apartment.strip(), modifier),
            )
            self.conn.commit()
            return int(cur.lastrowid or 0)

    def list_visitors(self, include_expired: bool = False) -> list[dict[str, Any]]:
        """List temporary visitor passes."""
        query = (
            "SELECT id, visitor_name, plate_number, host_apartment, valid_until, "
            "COALESCE(is_revoked, 0), created_at, "
            "(datetime(valid_until) >= datetime('now') AND COALESCE(is_revoked, 0) = 0) AS is_currently_valid "
            "FROM Visitors"
        )
        if not include_expired:
            query += " WHERE COALESCE(is_revoked, 0) = 0 AND datetime(valid_until) >= datetime('now')"
        query += " ORDER BY id DESC"

        with self._lock:
            rows = self.conn.execute(query).fetchall()

        return [
            {
                "id": r[0],
                "visitor_name": r[1],
                "plate_number": r[2],
                "host_apartment": r[3],
                "valid_until": r[4],
                "is_revoked": bool(r[5]),
                "created_at": r[6] or "",
                "is_currently_valid": bool(r[7]),
            }
            for r in rows
        ]

    def revoke_visitor(self, visitor_id: int) -> bool:
        """Revoke an existing temporary visitor pass."""
        with self._lock:
            cur = self.conn.execute(
                "UPDATE Visitors SET is_revoked = 1 WHERE id = ?",
                (int(visitor_id),),
            )
            self.conn.commit()
            return cur.rowcount > 0

    def get_access_stats(self) -> dict[str, Any]:
        """Aggregate summary metrics for dashboard KPIs and analytics charts."""
        with self._lock:
            total_attempts = int(
                self.conn.execute("SELECT COUNT(*) FROM Access_Logs").fetchone()[0]
            )
            active_residents = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM Residents WHERE COALESCE(is_active, 1) = 1"
                ).fetchone()[0]
            )
            active_visitors = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM Visitors "
                    "WHERE COALESCE(is_revoked, 0) = 0 AND datetime(valid_until) >= datetime('now')"
                ).fetchone()[0]
            )
            status_rows = self.conn.execute(
                "SELECT status, COUNT(*) FROM Access_Logs GROUP BY status ORDER BY COUNT(*) DESC"
            ).fetchall()
            latency_rows = self.conn.execute(
                """
                SELECT strategy, AVG(latency_ms), COUNT(*)
                FROM Access_Logs
                WHERE COALESCE(strategy, '') != '' AND latency_ms > 0
                GROUP BY strategy
                """
            ).fetchall()

        status_counts = {row[0]: int(row[1]) for row in status_rows}
        authorized_count = sum(
            cnt
            for st, cnt in status_counts.items()
            if "Authorized" in st or "Emergency" in st or "Manual Override (OPEN)" in st
        )
        emergency_count = status_counts.get("Emergency Vehicle Bypass", 0)
        denied_count = total_attempts - authorized_count

        return {
            "total_attempts": total_attempts,
            "authorized_count": authorized_count,
            "denied_count": max(0, denied_count),
            "emergency_count": emergency_count,
            "authorization_rate": (
                (authorized_count / total_attempts) * 100.0 if total_attempts > 0 else 0.0
            ),
            "active_residents": active_residents,
            "active_visitors": active_visitors,
            "status_counts": status_counts,
            "avg_latency_by_strategy": {
                row[0]: {"avg_ms": float(row[1]), "count": int(row[2])}
                for row in latency_rows
            },
        }

    def seed_dummy_data(self) -> None:
        """Insert sample Egyptian resident records into the Residents table."""
        dummy_residents = [
            ("Mohamed Zain", "ا ب ج ١٢٣", "A-10", "01001234567", "Hyundai Elantra"),
            ("Samar", "س م ر ٤٥٦٧", "B-12", "01098765432", "Kia Cerato"),
            ("Habiba", "ح ب ي ٧٨٩", "C-15", "01122334455", "Toyota Corolla"),
        ]

        with self._lock:
            self.conn.executemany(
                """
                INSERT OR IGNORE INTO Residents (
                    name, plate_number, apartment_num, phone, vehicle_model, is_active
                )
                VALUES (?, ?, ?, ?, ?, 1)
                """,
                dummy_residents,
            )
            self.conn.commit()
        print("Dummy residents added.")

    def verify_setup(self) -> list[str]:
        """Query Residents, print count and seeded plates, and return the plate list."""
        with self._lock:
            residents = self.conn.execute(
                "SELECT id, name, plate_number, apartment_num FROM Residents ORDER BY id"
            ).fetchall()
        plates = [row[2] for row in residents]

        print(f"Database path: {self.db_path}")
        print(f"Total seeded residents: {len(residents)}")
        print("Seeded Egyptian plates:")
        for _, name, plate_number, apartment_num in residents:
            print(f"- {plate_number} ({name}, Apt {apartment_num})")

        if residents:
            print("Phase 1 database setup is 100% operational.")
        else:
            print("Warning: No residents found in the Residents table.")

        return plates

    def close(self) -> None:
        """Close the database connection safely."""
        with self._lock:
            if self.conn:
                self.conn.close()
                self.conn = None  # type: ignore[assignment]

    def __enter__(self) -> GateRepository:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    with GateRepository() as repo:
        repo.seed_dummy_data()
        repo.verify_setup()
