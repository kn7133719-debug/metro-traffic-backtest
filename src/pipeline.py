"""Rolling-origin backtest for UCI Metro Interstate Traffic Volume.

Weather is a contemporaneous predictor (nowcast-style comparison), not a causal
intervention or a guaranteed-available long-horizon forecast feature.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Noto Sans"], "axes.unicode_minus": False})
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"
DATASET_URL = "https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume"
EXPECTED_ROWS = 48204
EXPECTED_COLUMNS = {
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume",
}
CAL_NUMERIC = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "year_day_sin", "year_day_cos", "is_weekend"]
CAL_CATEGORICAL = ["holiday", "month"]
WEATHER_NUMERIC = ["temp", "rain_1h", "snow_1h", "clouds_all"]
WEATHER_CATEGORICAL = ["weather_main"]

@dataclass(frozen=True)
class Fold:
    name: str
    train_end: str
    validation_start: str
    validation_end: str
    test_start: str
    test_end: str

FOLDS = (
    Fold("origin_2016", "2015-12-31 23:59:59", "2016-01-01", "2016-06-30 23:59:59", "2016-07-01", "2016-12-31 23:59:59"),
    Fold("origin_2017", "2016-12-31 23:59:59", "2017-01-01", "2017-06-30 23:59:59", "2017-07-01", "2017-12-31 23:59:59"),
    Fold("origin_2018", "2017-12-31 23:59:59", "2018-01-01", "2018-06-30 23:59:59", "2018-07-01", "2018-09-30 23:59:59"),
)
PARAMETER_GRID = ({"min_samples_leaf": 2, "max_features": 1.0}, {"min_samples_leaf": 8, "max_features": 1.0})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_zip_bytes(payload: bytes) -> str:
    """Validate a UCI zip payload and return the path of its CSV.GZ member."""
    if not payload.startswith(b"PK"):
        raise ValueError("Downloaded file is not a ZIP archive (missing PK signature)")
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"Corrupt member in ZIP archive: {bad}")
            members = [n for n in archive.namelist() if n.lower().endswith(".csv.gz")]
            if len(members) != 1:
                raise ValueError(f"Expected exactly one CSV.GZ in UCI ZIP, found {len(members)}")
            return members[0]
    except zipfile.BadZipFile as exc:
        raise ValueError("Downloaded file is not a valid ZIP archive") from exc


def make_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build only timestamp-derived predictors; input timestamps are naive local CST."""
    ts = pd.to_datetime(frame["date_time"], errors="raise")
    out = pd.DataFrame(index=frame.index)
    hour = ts.dt.hour + ts.dt.minute / 60
    weekday = ts.dt.day_of_week
    day_of_year = ts.dt.day_of_year - 1
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    out["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    out["year_day_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["year_day_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    out["is_weekend"] = (weekday >= 5).astype(int)
    out["month"] = ts.dt.month.astype(str)
    holiday = frame["holiday"].fillna("None").astype(str)
    out["holiday"] = holiday.replace({"": "None", "None": "None"})
    return out


def chronological_masks(timestamps: pd.Series, fold: Fold) -> tuple[pd.Series, pd.Series, pd.Series]:
    ts = pd.to_datetime(timestamps)
    train = ts <= pd.Timestamp(fold.train_end)
    validation = (ts >= pd.Timestamp(fold.validation_start)) & (ts <= pd.Timestamp(fold.validation_end))
    test = (ts >= pd.Timestamp(fold.test_start)) & (ts <= pd.Timestamp(fold.test_end))
    if not (train.any() and validation.any() and test.any()):
        raise ValueError(f"Fold {fold.name} has an empty train, validation, or test partition")
    if ts[train].max() >= ts[validation].min() or ts[validation].max() >= ts[test].min():
        raise ValueError(f"Fold {fold.name} is not strictly chronological")
    return train, validation, test


def regression_metrics(actual: Iterable[float], predicted: Iterable[float]) -> dict[str, float]:
    y = np.asarray(list(actual), dtype=float)
    p = np.asarray(list(predicted), dtype=float)
    if y.size == 0 or y.shape != p.shape:
        raise ValueError("Metrics require equally sized, non-empty actual and predicted arrays")
    return {"n": int(y.size), "mae": float(mean_absolute_error(y, p)), "rmse": float(math.sqrt(mean_squared_error(y, p)))}


def _model(feature_columns: list[str], categorical: list[str], numeric: list[str], params: dict) -> Pipeline:
    transform = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("numeric", "passthrough", numeric),
    ], remainder="drop", verbose_feature_names_out=False)
    estimator = ExtraTreesRegressor(
        n_estimators=160,
        min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=params["max_features"],
        n_jobs=-1,
        random_state=492,
    )
    return Pipeline([("features", transform), ("model", estimator)])


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset archive is missing: {path}. Run with --download first.")
    validate_zip_bytes(path.read_bytes())
    with zipfile.ZipFile(path) as archive:
        member = validate_zip_bytes(path.read_bytes())
        # Keep the literal category "None" in holiday: it means no holiday, not a missing value.
        frame = pd.read_csv(io.BytesIO(archive.read(member)), compression="gzip", keep_default_na=False)
    missing = EXPECTED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"CSV does not match expected UCI schema; missing columns: {sorted(missing)}")
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} UCI records, got {len(frame)}")
    frame["date_time"] = pd.to_datetime(frame["date_time"], errors="raise")
    for col in ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    if frame["traffic_volume"].isna().any() or not np.isfinite(frame["traffic_volume"]).all():
        raise ValueError("Target has missing or non-finite values")
    return frame.sort_values("date_time", kind="stable").reset_index(drop=True)


def _stable_mode(values: pd.Series) -> str:
    counts = values.astype(str).value_counts()
    tied = counts[counts == counts.max()].index.astype(str).tolist()
    return sorted(tied)[0]


def collapse_duplicate_timestamps(frame: pd.DataFrame) -> pd.DataFrame:
    """Create one record per local hour; retain target only when duplicate labels agree."""
    target_conflicts = frame.groupby("date_time", sort=False)["traffic_volume"].nunique()
    if (target_conflicts > 1).any():
        raise ValueError("Duplicate local timestamps have conflicting traffic targets")
    hourly = (frame.groupby("date_time", sort=True, as_index=False)
              .agg(traffic_volume=("traffic_volume", "first"),
                   holiday=("holiday", "first"),
                   temp=("temp", "mean"),
                   rain_1h=("rain_1h", "mean"),
                   snow_1h=("snow_1h", "mean"),
                   clouds_all=("clouds_all", "mean"),
                   weather_main=("weather_main", _stable_mode)))
    return hourly.reset_index(drop=True)


def data_diagnostics(frame: pd.DataFrame, archive_path: Path) -> dict:
    ts = frame["date_time"]
    unique_ts = ts.drop_duplicates().reset_index(drop=True)
    delta = unique_ts.diff().dropna()
    duplicate_groups = frame.groupby("date_time", sort=False).size()
    duplicate_target_values = frame.groupby("date_time", sort=False)["traffic_volume"].nunique()
    duplicate_weather_values = frame.groupby("date_time", sort=False)["weather_main"].nunique()
    return {
        "archive_file": archive_path.name,
        "archive_sha256": sha256_file(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "csv_member": "Metro_Interstate_Traffic_Volume.csv.gz",
        "csv_rows": int(len(frame)),
        "columns": list(frame.columns),
        "start_local_naive": str(ts.min()),
        "end_local_naive": str(ts.max()),
        "unique_timestamp_count": int(len(unique_ts)),
        "duplicate_timestamp_rows": int(ts.duplicated(keep="first").sum()),
        "duplicate_timestamp_groups": int((duplicate_groups > 1).sum()),
        "maximum_rows_per_timestamp": int(duplicate_groups.max()),
        "duplicate_timestamp_groups_with_conflicting_traffic": int((duplicate_target_values > 1).sum()),
        "duplicate_timestamp_groups_with_multiple_weather_main_labels": int((duplicate_weather_values > 1).sum()),
        "decreasing_timestamp_transitions_after_stable_sort": int((delta < pd.Timedelta(0)).sum()),
        "exact_1h_transitions_after_stable_sort": int((delta == pd.Timedelta(hours=1)).sum()),
        "positive_gaps_over_1h_after_stable_sort": int((delta > pd.Timedelta(hours=1)).sum()),
        "subhour_positive_transitions_after_stable_sort": int(((delta > pd.Timedelta(0)) & (delta < pd.Timedelta(hours=1))).sum()),
        "analysis_records_after_one_row_per_timestamp": int(len(unique_ts)),
        "duplicate_rows_collapsed_before_backtest": int(len(frame) - len(unique_ts)),
        "temp_unit_source_declared": "kelvin",
        "temp_min": float(frame["temp"].min()),
        "temp_max": float(frame["temp"].max()),
        "temp_zero_rows": int((frame["temp"] == 0).sum()),
        "temp_below_freezing_kelvin_rows": int((frame["temp"] < 273.15).sum()),
        "missing_cells_total": int(frame.isna().sum().sum()),
        "missing_cells_by_column": {str(k): int(v) for k, v in frame.isna().sum().items()},
        "empty_string_cells_by_column": {str(c): int((frame[c].astype(str) == "").sum()) for c in frame.columns},
        "traffic_volume_min": float(frame["traffic_volume"].min()),
        "traffic_volume_max": float(frame["traffic_volume"].max()),
    }


def run_backtest(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cal = make_calendar_features(frame)
    weather = frame[WEATHER_NUMERIC + WEATHER_CATEGORICAL].copy()
    weather["weather_main"] = weather["weather_main"].fillna("Unknown").astype(str)
    feature_sets = {
        "calendar_baseline": (cal, CAL_CATEGORICAL, CAL_NUMERIC),
        "calendar_plus_weather": (pd.concat([cal, weather], axis=1), CAL_CATEGORICAL + WEATHER_CATEGORICAL, CAL_NUMERIC + WEATHER_NUMERIC),
    }
    records: list[dict] = []
    predictions: list[pd.DataFrame] = []
    tuning: dict = {}
    for fold in FOLDS:
        train_mask, val_mask, test_mask = chronological_masks(frame["date_time"], fold)
        y = frame["traffic_volume"].astype(float)
        train_idx = np.flatnonzero(train_mask.to_numpy())
        val_idx = np.flatnonzero(val_mask.to_numpy())
        test_idx = np.flatnonzero(test_mask.to_numpy())
        peak_threshold = float(y.iloc[train_idx].quantile(0.90))
        tuning[fold.name] = {}
        for model_name, (X, cats, nums) in feature_sets.items():
            best = None
            candidates = []
            for params in PARAMETER_GRID:
                candidate = _model(list(X.columns), cats, nums, params)
                candidate.fit(X.iloc[train_idx], y.iloc[train_idx])
                val_pred = candidate.predict(X.iloc[val_idx])
                score = mean_absolute_error(y.iloc[val_idx], val_pred)
                candidates.append({"params": params, "validation_mae": float(score)})
                if best is None or score < best[0]:
                    best = (score, params)
            assert best is not None
            selected_params = best[1]
            final_model = _model(list(X.columns), cats, nums, selected_params)
            fit_idx = np.concatenate([train_idx, val_idx])
            final_model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
            pred = final_model.predict(X.iloc[test_idx])
            test_frame = pd.DataFrame({
                "date_time": frame["date_time"].iloc[test_idx].to_numpy(),
                "traffic_actual": y.iloc[test_idx].to_numpy(),
                "traffic_predicted": pred,
                "fold": fold.name,
                "model": model_name,
                "hour": frame["date_time"].iloc[test_idx].dt.hour.to_numpy(),
                "peak_threshold_train_p90": peak_threshold,
            })
            test_frame["segment"] = np.where(test_frame["hour"].between(0, 5), "night_00_05", "all_hours")
            test_frame.loc[test_frame["traffic_actual"] >= peak_threshold, "segment"] = "observed_peak_ge_train_p90"
            predictions.append(test_frame)
            records.append({
                "fold": fold.name,
                "model": model_name,
                "train_start": str(frame.loc[train_mask, "date_time"].min()),
                "train_end": str(frame.loc[train_mask, "date_time"].max()),
                "validation_start": str(frame.loc[val_mask, "date_time"].min()),
                "validation_end": str(frame.loc[val_mask, "date_time"].max()),
                "test_start": str(frame.loc[test_mask, "date_time"].min()),
                "test_end": str(frame.loc[test_mask, "date_time"].max()),
                "train_n": int(train_mask.sum()),
                "validation_n": int(val_mask.sum()),
                "test_n": int(test_mask.sum()),
                "selected_params": json.dumps(selected_params, sort_keys=True),
                **regression_metrics(y.iloc[test_idx], pred),
            })
            tuning[fold.name][model_name] = {"validation_candidates": candidates, "selected_params": selected_params}
    raw_preds = pd.concat(predictions, ignore_index=True)
    # Daily means are the only prediction artifact written: row-level test predictions stay in memory.
    daily = (raw_preds.groupby(["fold", "model", pd.to_datetime(raw_preds["date_time"]).dt.date], as_index=False)
             .agg(traffic_actual_mean=("traffic_actual", "mean"), traffic_predicted_mean=("traffic_predicted", "mean"), hourly_observations=("traffic_actual", "size")))
    daily = daily.rename(columns={"date_time": "date"})
    metric_rows = list(records)
    for fold_name, fold_group in raw_preds.groupby("fold", sort=False):
        for model_name, group in fold_group.groupby("model", sort=False):
            for segment in ["night_00_05", "observed_peak_ge_train_p90"]:
                selected = group[group["segment"] == segment]
                if len(selected):
                    metric_rows.append({"fold": fold_name, "model": model_name, "segment": segment, **regression_metrics(selected["traffic_actual"], selected["traffic_predicted"])})
    overall_rows = []
    for model_name, group in raw_preds.groupby("model", sort=False):
        overall_rows.append({"fold": "all_test_windows", "model": model_name, "train_n": None, "validation_n": None, "test_n": len(group), "selected_params": "per-fold; see backtest_details.json", **regression_metrics(group["traffic_actual"], group["traffic_predicted"])})
        for segment in ["night_00_05", "observed_peak_ge_train_p90"]:
            selected = group[group["segment"] == segment]
            if len(selected):
                overall_rows.append({"fold": "all_test_windows", "model": model_name, "segment": segment, **regression_metrics(selected["traffic_actual"], selected["traffic_predicted"])})
    metrics = pd.DataFrame(metric_rows + overall_rows)
    summary = {
        "protocol": "3 expanding-origin rolling backtests; validation selects min_samples_leaf from {2, 8}; refit on train+validation; held-out test untouched",
        "weather_interpretation": "incremental predictive value conditional on contemporaneous weather features; not causal; weather availability is assumed at prediction time",
        "folds": [asdict(f) for f in FOLDS],
        "validation_tuning": tuning,
        "prediction_output_granularity": "daily mean actual and forecast by held-out fold and model; no row-level test file written",
        "peak_segment_definition": "observed traffic >= 90th percentile of that fold's training traffic; threshold reported on each hourly in-memory prediction",
        "night_segment_definition": "local naive CST clock hours 00:00 through 05:59",
    }
    return metrics, daily, summary


def plot_daily(daily: pd.DataFrame, output_path: Path) -> None:
    folds = list(daily["fold"].drop_duplicates())
    fig, axes = plt.subplots(len(folds), 1, figsize=(13, 3.7 * len(folds)), sharey=True, constrained_layout=True)
    if len(folds) == 1:
        axes = [axes]
    colors = {"calendar_baseline": "#d97706", "calendar_plus_weather": "#2563eb"}
    for ax, fold in zip(axes, folds):
        d = daily[daily["fold"] == fold]
        actual = d[d["model"] == "calendar_baseline"]
        ax.plot(pd.to_datetime(actual["date"]), actual["traffic_actual_mean"], color="#222222", linewidth=1.5, label="Факт: среднее за день")
        for model, group in d.groupby("model", sort=False):
            ax.plot(pd.to_datetime(group["date"]), group["traffic_predicted_mean"], linewidth=1.2, alpha=.9, color=colors[model], label="Календарь" if model == "calendar_baseline" else "Календарь + погода")
        ax.set_title(fold.replace("_", " ").title())
        ax.set_ylabel("Транспортных средств / час\n(среднее за день)")
        ax.grid(True, alpha=.22)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.legend(ncol=3, loc="upper left", frameon=False)
    axes[-1].set_xlabel("Дата (локальное время без TZ в исходном файле)")
    fig.suptitle("I-94: факт и прогноз на отложенных временных окнах", fontsize=15, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def run(archive_path: Path | None = None, output_dir: Path | None = None) -> dict:
    archive_path = archive_path or PROJECT_DIR / "raw" / "metro-interstate-traffic-volume.zip"
    output_dir = output_dir or PROJECT_DIR / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    source_frame = load_dataset(archive_path)
    diagnostics = data_diagnostics(source_frame, archive_path)
    frame = collapse_duplicate_timestamps(source_frame)
    diagnostics["analysis_timestamp_count"] = int(len(frame))
    metrics, daily, summary = run_backtest(frame)
    metrics.to_csv(output_dir / "backtest_metrics.csv", index=False, float_format="%.6f")
    daily.to_csv(output_dir / "daily_test_predictions.csv", index=False, float_format="%.3f")
    plot_daily(daily, output_dir / "fact_vs_forecast.png")
    (output_dir / "data_audit.json").write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary["metrics"] = metrics.astype(object).where(pd.notna(metrics), None).to_dict(orient="records")
    summary["data_audit"] = diagnostics
    (output_dir / "backtest_details.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return {"diagnostics": diagnostics, "metrics": metrics, "daily": daily, "summary": summary}
