import unittest
import zipfile
import io
import gzip
import pandas as pd

from src.pipeline import Fold, chronological_masks, collapse_duplicate_timestamps, make_calendar_features, regression_metrics, validate_zip_bytes


class MetricsTests(unittest.TestCase):
    def test_mae_and_rmse_on_hand_calculated_example(self):
        result = regression_metrics([0, 3, 6], [1, 1, 8])
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["mae"], 5 / 3)
        self.assertAlmostEqual(result["rmse"], 3 ** 0.5)

    def test_metrics_reject_empty_or_mismatched_vectors(self):
        with self.assertRaises(ValueError):
            regression_metrics([], [])
        with self.assertRaises(ValueError):
            regression_metrics([1], [1, 2])


class DataInvariantTests(unittest.TestCase):
    def test_calendar_features_are_timestamp_only_and_finite(self):
        frame = pd.DataFrame({"date_time": ["2016-01-01 00:00:00", "2016-01-02 12:00:00"], "holiday": ["None", "Test Holiday"]})
        features = make_calendar_features(frame)
        self.assertEqual(list(features.index), [0, 1])
        self.assertEqual(features.loc[0, "is_weekend"], 0)
        self.assertEqual(features.loc[1, "is_weekend"], 1)
        self.assertEqual(features.loc[1, "holiday"], "Test Holiday")
        self.assertTrue(features.select_dtypes("number").notna().all().all())

    def test_time_masks_are_disjoint_and_chronological(self):
        fold = Fold("test", "2016-01-31 23:59:59", "2016-02-01", "2016-02-29 23:59:59", "2016-03-01", "2016-03-31 23:59:59")
        dates = pd.Series(pd.to_datetime(["2016-01-01", "2016-02-01", "2016-02-29", "2016-03-01", "2016-03-31"]))
        train, validation, test = chronological_masks(dates, fold)
        self.assertEqual((int(train.sum()), int(validation.sum()), int(test.sum())), (1, 2, 2))
        self.assertFalse((train & validation).any())
        self.assertFalse((validation & test).any())

    def test_duplicate_local_times_collapse_once_and_reject_conflicting_targets(self):
        rows = pd.DataFrame({
            "date_time": pd.to_datetime(["2016-01-01 08:00", "2016-01-01 08:00"]),
            "traffic_volume": [100, 100], "holiday": ["None", "None"],
            "temp": [270.0, 272.0], "rain_1h": [0.0, 2.0], "snow_1h": [0.0, 0.0],
            "clouds_all": [40.0, 60.0], "weather_main": ["Rain", "Clear"],
        })
        hourly = collapse_duplicate_timestamps(rows)
        self.assertEqual(len(hourly), 1)
        self.assertEqual(hourly.loc[0, "traffic_volume"], 100)
        self.assertEqual(hourly.loc[0, "temp"], 271.0)
        self.assertEqual(hourly.loc[0, "weather_main"], "Clear")
        rows.loc[1, "traffic_volume"] = 101
        with self.assertRaises(ValueError):
            collapse_duplicate_timestamps(rows)

    def test_invalid_download_and_valid_archive_format(self):
        with self.assertRaises(ValueError):
            validate_zip_bytes(b"not a zip")
        contents = gzip.compress(b"date_time,traffic_volume\n2016-01-01,1\n")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("dataset.csv.gz", contents)
        self.assertEqual(validate_zip_bytes(buffer.getvalue()), "dataset.csv.gz")


if __name__ == "__main__":
    unittest.main()
