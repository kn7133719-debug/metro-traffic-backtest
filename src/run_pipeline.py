"""CLI: python -m src.run_pipeline [--download]"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from src.download_data import download
from src.pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузить официальный архив UCI и выполнить rolling-origin бэктест")
    parser.add_argument("--download", action="store_true", help="заново скачать официальный ZIP в raw/ перед запуском")
    args = parser.parse_args()
    if args.download:
        print("Загрузка и проверка официального архива UCI...")
        print(json.dumps(download(), ensure_ascii=False, indent=2))
    result = run()
    print("\nОсновные метрики (см. outputs/backtest_metrics.csv):")
    overall = result["metrics"].query("fold == 'all_test_windows' and segment.isna()")
    print(overall[["model", "test_n", "mae", "rmse"]].to_string(index=False))
    print(f"\nАудит: {Path(__file__).resolve().parents[1] / 'outputs' / 'data_audit.json'}")
    print(f"График: {Path(__file__).resolve().parents[1] / 'outputs' / 'fact_vs_forecast.png'}")

if __name__ == "__main__":
    main()
