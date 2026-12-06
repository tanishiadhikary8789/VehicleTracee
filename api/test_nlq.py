import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError, URLError
from unittest.mock import patch


_previous_database_path = os.environ.get("VEHICLETRACE_DB")
os.environ["VEHICLETRACE_DB"] = ":memory:"

from api import main

if _previous_database_path is None:
    os.environ.pop("VEHICLETRACE_DB", None)
else:
    os.environ["VEHICLETRACE_DB"] = _previous_database_path


JUDGE_QUERY = (
    "Find all sightings of a white pickup truck with an open bed that entered "
    "campus after 8:00 PM, even if the plate was unreadable."
)


class NaturalLanguageSearchTests(unittest.TestCase):
    def setUp(self):
        self.database_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.database_directory.cleanup)
        self.connection = sqlite3.connect(
            Path(self.database_directory.name) / "vehicletrace-test.db"
        )
        self.connection.row_factory = sqlite3.Row
        self.addCleanup(self.connection.close)
        database_patcher = patch.object(main, "db_connect", return_value=self.connection)
        database_patcher.start()
        self.addCleanup(database_patcher.stop)
        main.initialize_database()

    def add_track(self, track_id, vehicle_type, colour, camera_id="North Gate"):
        with main.db_connect() as connection:
            connection.execute(
                """INSERT INTO vehicle_tracks (
                    job_id, camera_id, filename, track_id, vehicle_type, colour,
                    first_seen, last_seen, first_seconds, last_seconds,
                    frames_seen, average_confidence, best_crop, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"job-{track_id}",
                    camera_id,
                    "test.mp4",
                    track_id,
                    vehicle_type,
                    colour,
                    "00:00:00",
                    "00:00:05",
                    0,
                    5,
                    3,
                    0.9,
                    None,
                    "2026-12-06T10:00:00",
                ),
            )

    def test_judge_query_uses_only_supported_fields_without_ollama(self):
        self.add_track(1, "truck", "white")
        self.add_track(2, "truck", "red")
        self.add_track(3, "car", "white")

        with patch.object(main, "urlopen", side_effect=AssertionError("Ollama should not be called")):
            result = main.search_tracks_natural_language({"query": JUDGE_QUERY})

        self.assertEqual(result["filters"]["vehicle_type"], "truck")
        self.assertEqual(result["filters"]["colour"], "white")
        self.assertIsNone(result["filters"]["min_seconds"])
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["tracks"][0]["track_id"], 1)
        self.assertEqual(result["query_coverage"], "partial")
        self.assertTrue(result["search_performed"])
        self.assertEqual(len(result["unsupported_conditions"]), 3)

    def test_white_vehicle_search_is_deterministic(self):
        filters = main.interpret_nlq("Find white vehicles")

        self.assertEqual(filters["colour"], "white")
        self.assertIsNone(filters["vehicle_type"])

    def test_car_and_motorcycle_searches_are_deterministic(self):
        for query, expected in (("Find cars", "car"), ("Show motorcycles", "motorcycle")):
            with self.subTest(query=query):
                self.assertEqual(main.interpret_nlq(query)["vehicle_type"], expected)

    def test_clip_seconds_are_not_confused_with_clock_time(self):
        clip_filters = main.interpret_nlq("Find cars after 20 seconds")
        clock_filters = main.interpret_nlq("Find cars after 8:00 PM")

        self.assertEqual(clip_filters["min_seconds"], 20)
        self.assertIsNone(clock_filters["min_seconds"])
        self.assertTrue(main.unsupported_nlq_conditions("Find cars after 8:00 PM"))

    def test_existing_camera_and_clip_time_wording_is_deterministic(self):
        filters = main.interpret_nlq("Find a blue car near North Gate in the first 30 seconds")

        self.assertEqual(filters["vehicle_type"], "car")
        self.assertEqual(filters["colour"], "blue")
        self.assertEqual(filters["camera_id"], "north gate")
        self.assertEqual(filters["max_seconds"], 30)

    def test_entry_only_query_does_not_search_all_records(self):
        self.add_track(1, "truck", "white")

        with patch.object(main, "urlopen", side_effect=AssertionError("Ollama should not be called")):
            result = main.search_tracks_natural_language(
                {"query": "Find vehicles that entered campus after 8:00 PM"}
            )

        self.assertFalse(result["search_performed"])
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["tracks"], [])

    def test_unavailable_combined_filters_are_not_silently_narrowed(self):
        filters = main.interpret_nlq("Find cars or motorcycles")

        self.assertIsNone(filters["vehicle_type"])
        self.assertIn(
            "Multiple vehicle types cannot be combined in one search; search each type separately.",
            main.unsupported_nlq_conditions("Find cars or motorcycles"),
        )

    def test_calendar_date_does_not_become_a_search_filter(self):
        result = main.search_tracks_natural_language({"query": "Find white vehicles from yesterday"})

        self.assertTrue(result["search_performed"])
        self.assertIsNone(result["filters"]["camera_id"])
        self.assertEqual(result["filters"]["colour"], "white")
        self.assertEqual(result["query_coverage"], "partial")
        self.assertTrue(any("Calendar-date" in note for note in result["unsupported_conditions"]))

    def test_empty_supported_search_returns_no_fabricated_tracks(self):
        result = main.search_tracks_natural_language({"query": JUDGE_QUERY})

        self.assertTrue(result["search_performed"])
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["tracks"], [])

    def test_ollama_unavailable_has_actionable_error_for_unparsed_query(self):
        with patch.object(main, "urlopen", side_effect=URLError("connection refused")):
            with self.assertRaises(main.HTTPException) as raised:
                main.interpret_nlq("Show me the most unusual vehicle")

        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("Ollama API is unavailable", raised.exception.detail)

    def test_missing_ollama_model_has_actionable_error(self):
        missing_model = HTTPError("http://localhost", 404, "not found", None, None)
        with patch.object(main, "urlopen", side_effect=missing_model):
            with self.assertRaises(main.HTTPException) as raised:
                main.interpret_nlq("Show me the most unusual vehicle")

        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("qwen2.5:3b", raised.exception.detail)

    def test_malformed_ollama_filters_are_rejected(self):
        with self.assertRaises(main.HTTPException) as raised:
            main.parse_nlq_filters("{not valid json")

        self.assertEqual(raised.exception.status_code, 502)

    def test_search_values_remain_sql_parameters(self):
        self.add_track(1, "car", "white")
        result = main.search_tracks(
            vehicle_type="car' OR 1=1 --",
            colour=None,
            camera_id=None,
            after_seconds=None,
            before_seconds=None,
            job_id=None,
        )

        self.assertEqual(result["count"], 0)
        with main.db_connect() as connection:
            table_count = connection.execute("SELECT COUNT(*) FROM vehicle_tracks").fetchone()[0]
        self.assertEqual(table_count, 1)


if __name__ == "__main__":
    unittest.main()
