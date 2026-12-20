"""Freeze the monthly models before opening the 2025 holdout. Then evaluate once."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from quant_lab.data.process_lock import data_lock
from quant_lab.research.overnight_holdout import FIRST, LAST, evaluate, freeze
from quant_lab.research.service import (
    code_version,
    dataset_version,
    file_digest,
    runtime_manifest,
)
from scripts.run_overnight import PRICES, RAW, load_market

DIRECTORY = ROOT / "reports/generated/overnight_holdout/2025"


def fingerprint():
    data = dataset_version(PRICES)
    if data["provider"] != "baostock":
        raise ValueError("The holdout requires the audited BaoStock dataset")
    return {
        "market": data["sha256"],
        "calendar": file_digest(RAW / "trade_calendar.parquet"),
        "source": code_version(ROOT),
        "command": file_digest(Path(__file__)),
        "loader": file_digest(ROOT / "scripts/run_overnight.py"),
        "training_config": file_digest(ROOT / "configs/ml_research.yaml"),
        "config": file_digest(ROOT / "configs/research.yaml"),
        "runtime": runtime_manifest(),
    }


def run(stage):
    frozen = DIRECTORY / "frozen"
    result = DIRECTORY / "evaluation"
    freeze_only = stage == "freeze"
    destination = frozen if freeze_only else result
    if destination.exists():
        print(f"Already completed. Preserved: {destination}")
        return
    if not freeze_only and not frozen.exists():
        raise SystemExit("Run the freeze command first.")
    inputs = fingerprint()
    if not freeze_only:
        protocol = frozen / "protocol.json"
        locked = json.loads(protocol.read_text(encoding="utf-8"))["inputs"]
        if (
            file_digest(protocol)
            != (frozen / "protocol.sha256").read_text(encoding="ascii")
            or locked != inputs
        ):
            raise ValueError("Frozen protocol or research inputs have changed")
    with TemporaryDirectory(dir=DIRECTORY) as tmp:
        output = Path(tmp)
        market, sessions = load_market(FIRST if freeze_only else LAST)
        if freeze_only:
            record = freeze(ROOT, market, sessions, output)
            record["inputs"] = inputs
            filename = "protocol.json"
        else:
            record = evaluate(market, sessions, frozen, output)
            record["protocol_sha256"] = file_digest(protocol)
            record["execution_inputs"] = inputs
            filename = "summary.json"
        if inputs != fingerprint():
            raise RuntimeError(
                "Data, source code or environment changed during the run"
            )
        record["created_utc"] = datetime.now(timezone.utc).isoformat()
        path = output / filename
        path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        if freeze_only:
            (output / "protocol.sha256").write_text(file_digest(path), encoding="ascii")
        output.rename(destination)
    print(f"Saved {destination / filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "evaluate"])
    args = parser.parse_args()
    with data_lock(DIRECTORY / "holdout.lock"):
        run(args.stage)
