import sqlite3
import unittest
from examples.preprocessing_demo import aggregate, load_inputs, main_group


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        load_inputs(self.db, [("A", "20210101"), ("B", "2021-01-01"),
                              ("C", "2020-01-01"), ("D", None)], [
            ("A", "H01L 21/02"), ("A", "h01l0021/04"), ("A", "G06F 3/01"),
            ("A", "G06F 3/01"), ("B", "H01L 21/04"), ("B", None),
            ("C", "H01L 21/02"), ("D", "H01L 21/02"), ("E", "G06F 5/00")])

    def test_normalize(self):
        for value in ("H01L 21/02", "h01l0021/04", " H01L  21/00 "):
            self.assertEqual(main_group(value), "H01L 21/00")

    def test_unrecognized(self):
        for value in ("", "unknown", None, "H01L"):
            self.assertIsNone(main_group(value))

    def test_distinct_per_group_year(self):
        self.assertEqual(aggregate(self.db), [
            ("G06F 3/00", 2021, 1), ("H01L 21/00", 2020, 1),
            ("H01L 21/00", 2021, 2)])

    def test_rebuild_for_inclusive_year_bounds(self):
        self.assertEqual(aggregate(self.db, 2020, 2020), [("H01L 21/00", 2020, 1)])
        self.assertEqual(aggregate(self.db, 2022, 2023), [])

    def test_reversed_years(self):
        with self.assertRaises(ValueError):
            aggregate(self.db, 2023, 2022)
