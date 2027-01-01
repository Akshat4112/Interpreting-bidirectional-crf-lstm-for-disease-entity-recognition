"""Report document-clustered explanation diagnostics from explicit JSONL metric rows.

No model training/held-out iteration is performed here. See
`docs/explanation-quality.md` for the required eligible-target frame and schema.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from explainers.quality_controls import summarize_metric_rows


def _strict_json(raw):
    """Reject ambiguous object members and non-standard numeric constants."""
    def object_pairs(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate JSON object member")
            obj[key] = value
        return obj

    def reject_constant(_):
        raise ValueError("nonfinite JSON constant")

    return json.loads(raw, object_pairs_hook=object_pairs, parse_constant=reject_constant)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL metric rows")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] /
                        "docs" / "explanation-quality-config.json")
    args = parser.parse_args(argv)
    raw, config_raw = args.input.read_bytes(), args.config.read_bytes()
    try:
        config = _strict_json(config_raw)
        rows = [_strict_json(line) for line in raw.splitlines() if line.strip()]
    except (ValueError, UnicodeError) as exc:
        parser.error(str(exc))
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        parser.error("unsupported config schema")
    if not rows:
        parser.error("no eligible target metric rows")
    boot = config["bootstrap"]
    if boot["unit"] != "document":
        parser.error("document bootstrap required")
    report = summarize_metric_rows(rows, draws=boot["draws"], seed=boot["seed"],
                                   confidence=boot["confidence"])
    report.update(input_sha256=hashlib.sha256(raw).hexdigest(),
                  config_sha256=hashlib.sha256(config_raw).hexdigest(),
                  config=config, input_metric_rows=len(rows))
    # Exclusive creation guards against silently overwriting a frozen report.
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False, sort_keys=True)
        f.write("\n")
    print(f"Reported {len(rows)} metric rows, {len(report['summaries'])} summaries, "
          f"{len(report['paired_contrasts'])} paired exploratory contrasts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
