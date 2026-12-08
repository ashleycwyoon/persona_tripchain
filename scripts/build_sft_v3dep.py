#!/usr/bin/env python3
"""Student2 SFT data with the departure time instead of the first dwell (processed_v3dep).

The processed_v3ctxt Student2 targets with their stays in the depart format of
tripchain/stay_times.py: the first stay gives the clock time the person leaves it
("07:30"), the stays in between keep dwell_time_min, and the last stay, which runs to the
end of the day, has no time. Everything else (prompts, locations, trip modes,
reasoning2) is unchanged; each target is checked to give back the source dwells.

Writes <out>/sft/student2_tripmode/{train,validation}.jsonl and manifest.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tripchain.paths import DATA_ROOT  # noqa: E402
from tripchain.stay_times import check_times, to_depart, with_dwell  # noqa: E402


def convert(row: dict) -> dict:
    messages = [dict(message) for message in row["messages"]]
    target = json.loads(messages[1]["content"])
    spatial = target["location_dwell_by_activity"]
    target["location_dwell_by_activity"] = to_depart(spatial)
    check_times(target["location_dwell_by_activity"], "depart")
    back = with_dwell(target["location_dwell_by_activity"])
    if [item.get("dwell_time_min") for item in back[:-1]] != [item["dwell_time_min"] for item in spatial[:-1]]:
        raise ValueError(f"person_id={row['person_id']}: depart format does not give back the dwells")
    messages[1]["content"] = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    return {**row, "messages": messages}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DATA_ROOT / "processed_v3ctxt" / "sft" / "student2_tripmode")
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "processed_v3dep")
    args = parser.parse_args()
    out = args.out / "sft" / "student2_tripmode"
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for part in ("train", "validation"):
        rows = [json.loads(line) for line in (args.source / f"{part}.jsonl").read_text(encoding="utf-8").splitlines()]
        (out / f"{part}.jsonl").write_text(
            "".join(json.dumps(convert(row), ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        counts[part] = len(rows)
    manifest = {"source": str(args.source), "time_format": "depart", "counts": counts}
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
