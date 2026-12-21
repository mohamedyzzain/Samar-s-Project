"""Tests for GateRepository thread-safety, migrations, CRUD, visitors, and fuzzy lookup."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest

from src.database.repository import GateRepository


def test_legacy_schema_migration_preserves_data(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_file)
    conn.execute(
        "CREATE TABLE Residents (id INTEGER PRIMARY KEY, name TEXT NOT NULL, "
        "plate_number TEXT UNIQUE NOT NULL, apartment_num TEXT)"
    )
    conn.execute(
        "CREATE TABLE Access_Logs (id INTEGER PRIMARY KEY, plate_number TEXT NOT NULL, "
        "timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, status TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO Residents (name, plate_number, apartment_num) VALUES (?, ?, ?)",
        ("Legacy User", "ا ب ج ١٢٣", "A-1"),
    )
    conn.execute(
        "INSERT INTO Access_Logs (plate_number, status) VALUES (?, ?)",
        ("ا ب ج ١٢٣", "Authorized Resident"),
    )
    conn.commit()
    conn.close()

    with GateRepository(db_file) as repo:
        residents = repo.list_residents()
        assert len(residents) == 1
        assert residents[0]["name"] == "Legacy User"
        assert residents[0]["is_active"] is True

        recent = repo.get_recent_logs(limit=5)
        assert len(recent) == 1
        assert len(recent[0]) == 4
        assert recent[0][1] == "ا ب ج ١٢٣"


def test_resident_crud_and_plate_normalization() -> None:
    with GateRepository(":memory:") as repo:
        rid = repo.add_resident(
            name="Youssef Ali",
            plate_number="أ ب ج 123",
            apartment_num="D-4",
            phone="01011122233",
            vehicle_model="Hyundai Tucson",
        )
        assert rid > 0

        residents = repo.list_residents(search="Youssef")
        assert len(residents) == 1
        assert residents[0]["plate_number"] == "ا ب ج ١٢٣"

        # Exact verification with un-normalized input
        assert repo.check_and_log_vehicle("أ ب ج 123") is True
        assert repo.check_and_log_vehicle("س س س ٩٩٩") is False

        # Fuzzy verification (distance 1)
        fuzzy_hit = repo.verify_resident("ا ب د ١٢٣", max_fuzzy_distance=1)
        assert fuzzy_hit is not None
        assert fuzzy_hit["match_type"] == "fuzzy"
        assert fuzzy_hit["edit_distance"] == 1

        # Deactivate & delete
        assert repo.update_resident(rid, is_active=False) is True
        assert repo.verify_resident("ا ب ج ١٢٣") is None
        assert repo.delete_resident(rid) is True
        assert repo.list_residents() == []


def test_visitor_pass_active_expiry_and_revocation() -> None:
    with GateRepository(":memory:") as repo:
        vid_active = repo.add_visitor("Guest One", "م ن ه 456", "B-12", valid_hours=4.0)
        vid_expired = repo.add_visitor("Guest Old", "ك ل م 789", "B-12", valid_hours=-2.0)
        assert vid_active > 0 and vid_expired > 0

        match = repo.verify_visitor("م ن ه ٤٥٦")
        assert match is not None
        assert match["visitor_name"] == "Guest One"
        assert repo.verify_visitor("ك ل م ٧٨٩") is None

        assert repo.revoke_visitor(vid_active) is True
        assert repo.verify_visitor("م ن ه ٤٥٦") is None


def test_multithreaded_concurrent_writes(tmp_path: Path) -> None:
    db_file = tmp_path / "threaded.db"
    errors: list[Exception] = []

    with GateRepository(db_file) as repo:
        repo.seed_dummy_data()

        def worker(idx: int) -> None:
            try:
                for step in range(10):
                    plate = "ا ب ج ١٢٣" if step % 2 == 0 else f"ن {idx} {step}"
                    repo.check_and_log_vehicle(plate)
            except Exception as exc:  # pragma: no cover - captured for assertion
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        stats = repo.get_access_stats()
        assert stats["total_attempts"] == 50


def test_register_resident_from_ocr_creates_and_deduplicates() -> None:
    with GateRepository(":memory:") as repo:
        first = repo.register_resident_from_ocr(
            "مصر س ع ص 1631",
            vehicle_model="Car",
            confidence=0.84,
        )
        assert first["status"] == "created"
        assert first["plate_number"] == "س ع ص ١٦٣١"
        assert first["vehicle_model"] == "Car"
        assert first["apartment_num"] == "Auto-OCR"

        residents = repo.list_residents()
        assert len(residents) == 1
        assert repo.verify_resident("س ع ص ١٦٣١") is not None

        dup = repo.register_resident_from_ocr("س ع ص ١٦٣١", vehicle_model="Car")
        assert dup["status"] == "duplicate"
        assert dup["resident_id"] == first["resident_id"]
        assert len(repo.list_residents()) == 1

        with pytest.raises(ValueError):
            repo.register_resident_from_ocr("   ")
