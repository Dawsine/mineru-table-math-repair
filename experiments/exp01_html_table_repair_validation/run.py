from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mineru_table_math_repair.repair import repair_markdown_file


def load_config(config_path: Path) -> dict:
    raw_text = config_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        return yaml.safe_load(raw_text)
    except ModuleNotFoundError:
        return json.loads(raw_text)


def main() -> int:
    start_time = time.time()
    experiment_root = Path(__file__).resolve().parent
    config_path = experiment_root / "config.yaml"
    results_root = experiment_root / "results"
    repaired_root = results_root / "repaired"
    repaired_root.mkdir(parents=True, exist_ok=True)

    config = load_config(config_path)
    reports = []
    for raw_sample in config["samples"]:
        sample_path = Path(raw_sample).resolve()
        report = repair_markdown_file(sample_path, output_dir=repaired_root, suffix=".tablefixed")
        reports.append(report.to_dict())

    elapsed_seconds = time.time() - start_time
    summary = {
        "experiment": config["experiment"]["name"],
        "runtime_seconds": round(elapsed_seconds, 3),
        "sample_count": len(reports),
        "reports": reports,
    }
    summary_path = results_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
