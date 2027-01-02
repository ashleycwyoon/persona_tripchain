#!/usr/bin/env python3
"""Calibrate the simulator's travel times against the KTDB survey, per routing mode.

collect  Runs the ground-truth days (dong, dwell and main mode of every trip as surveyed)
         through the environment and writes one row per trip: the surveyed travel time
         (arrival - departure) and the routed one. Needs the GraphHopper server.
fit      Fits  calibrated = intercept + slope * routed  per routing mode on the collect
         rows of the train split, by least squares between the quantiles of the two
         distributions (the survey and the routed trip are not the same door-to-door
         trip, only the same dong pair, so a paired regression would shrink the spread).
         Writes the parameters as the `graphhopper.travel_time_calibration` config block
         and, with --check, reports the fit on another split's collect rows.

The collect run must use a config without `graphhopper.travel_time_calibration`.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tripchain.common import load_config, rows_by_id  # noqa: E402
from tripchain.environment import TripChainEnvironment  # noqa: E402
from tripchain.population_metrics import jsd  # noqa: E402
from tripchain.trip_modes import ROUTING, mode_preference_from_trips  # noqa: E402

QUANTILES = np.arange(5, 96, 1)
BINS = [0, 5, 10, 15, 20, 30, 40, 50, 60, 75, 90, 120, 1e9]
_ENV = None
_CFG = None


def policy_record(truth: dict, demographics: dict) -> dict:
    """The ground-truth day in the form the environment evaluates (Student2's output keys)."""
    spatial = []
    for activity in truth["activities"]:
        source = activity.get("location") or {}
        if source.get("sido") == "Seoul":
            location = {
                "scope": "seoul",
                "gu": source.get("gu"),
                "administrative_dong_name": source.get("administrative_dong_name"),
            }
        else:
            location = {"scope": "external", "sido": source.get("sido"), "sigungu": source.get("gu")}
        spatial.append(
            {
                "activity_index": activity["activity_index"],
                "location": location,
                "dwell_time_min": activity["dwell_time_min"],
            }
        )
    return {
        "person_id": str(truth["person_id"]),
        "demographics": demographics,
        "activity_sequence": truth["activity_sequence"],
        "location_dwell_by_activity": spatial,
        "trip_modes": truth["trip_modes"],
        "mode_preference": mode_preference_from_trips(truth["trip_modes"]),
    }


def _init(config_path: str) -> None:
    global _ENV, _CFG
    _CFG = load_config(config_path)
    if _CFG["graphhopper"].get("travel_time_calibration"):
        raise SystemExit("collect needs a config without graphhopper.travel_time_calibration")
    _ENV = TripChainEnvironment(_CFG)


def _trips(item: tuple[dict, dict]) -> list[dict]:
    truth, demographics = item
    acts = truth["activities"]
    evaluated = _ENV.evaluate(policy_record(truth, demographics))
    if not evaluated.get("feasible"):
        return [{"person_id": truth["person_id"], "status": evaluated.get("failure_reason") or evaluated.get("status")}]
    rows = []
    for i, edge in enumerate(evaluated["final_trip_chain"]["trips"]):
        departure = acts[i]["start_time_min"] + acts[i]["dwell_time_min"]
        rows.append(
            {
                "person_id": truth["person_id"],
                "trip": i,
                "main_mode": truth["trip_modes"][i],
                "routing_mode": edge["routing_profile"].split("_")[0],
                "fallback": bool(edge.get("mode_fallback")),
                "same_dong": (acts[i].get("location") or {}).get("administrative_dong_code")
                == (acts[i + 1].get("location") or {}).get("administrative_dong_code"),
                "departure_min": departure,
                "survey_min": acts[i + 1]["start_time_min"] - departure,
                "routed_min": edge["travel_time_min"],
                "distance_km": edge.get("distance_km"),
            }
        )
    return rows


def collect(args) -> None:
    truths = rows_by_id(args.ground_truth)
    demos = rows_by_id(args.demographics)
    items = [(t, demos[pid]["demographics"]) for pid, t in truths.items() if len(t["activities"]) > 1 and pid in demos]
    if args.limit:
        items = items[: args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with Pool(args.workers, initializer=_init, initargs=(args.config,)) as pool, args.output.open("w") as handle:
        for rows in pool.imap_unordered(_trips, items, chunksize=8):
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            done += 1
            if done % 500 == 0:
                print(f"{done}/{len(items)} people", flush=True)
    print(f"finished: {done} people -> {args.output}", flush=True)


def load_trips(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """routing mode -> (surveyed minutes, routed minutes) of the usable trips."""
    by_mode: dict[str, list[tuple[float, float]]] = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "trip" not in row or row["fallback"] or row["main_mode"] not in ROUTING:
            continue
        if not 0 < row["survey_min"] <= 240 or row["routed_min"] <= 0:
            continue
        by_mode.setdefault(ROUTING[row["main_mode"]][0], []).append((row["survey_min"], row["routed_min"]))
    return {mode: tuple(np.array(v).T) for mode, v in by_mode.items()}


def band_shares(values: np.ndarray) -> np.ndarray:
    return np.histogram(values, bins=BINS)[0] / max(1, len(values))


def calibrated(routed: np.ndarray, params: dict) -> np.ndarray:
    knot = params.get("knot_min", np.inf)
    beyond = params.get("slope_after", 0.0) * np.maximum(routed - knot, 0) if "knot_min" in params else 0.0
    return params["intercept_min"] + params["slope"] * np.minimum(routed, knot) + beyond


def fit_two_slopes(survey: np.ndarray, routed: np.ndarray) -> dict:
    """Least absolute error fit with another slope beyond a knot, which is searched on a grid."""
    best = None
    for knot in np.quantile(routed, np.linspace(0.2, 0.9, 15)):
        columns = np.c_[np.ones_like(routed), np.minimum(routed, knot), np.maximum(routed - knot, 0)]
        weight = np.ones_like(survey)
        for _ in range(40):  # iteratively reweighted least squares
            root = np.sqrt(weight)
            beta = np.linalg.lstsq(columns * root[:, None], survey * root, rcond=None)[0]
            weight = 1 / np.maximum(np.abs(survey - columns @ beta), 1)
        error = np.abs(survey - columns @ beta).mean()
        if best is None or error < best[0]:
            best = (error, knot, beta)
    _, knot, (intercept, slope, after) = best
    return {
        "intercept_min": round(float(intercept), 2),
        "slope": round(float(slope), 3),
        "knot_min": round(float(knot), 1),
        "slope_after": round(float(after), 3),
    }


def summary(survey: np.ndarray, routed: np.ndarray, params: dict | None) -> dict:
    value = routed if params is None else calibrated(routed, params)
    return {
        "trips": int(len(survey)),
        "survey_median": float(np.median(survey)),
        "median": float(np.median(value)),
        "survey_mean": float(survey.mean()),
        "mean": float(value.mean()),
        "under_10_min_share": float((value < 10).mean()),
        "survey_under_10_min_share": float((survey < 10).mean()),
        "jsd": float(jsd(dict(enumerate(band_shares(survey))), dict(enumerate(band_shares(value))))),
    }


def fit(args) -> None:
    train = load_trips(args.trips)
    check = load_trips(args.check) if args.check else {}
    calibration, report = {}, {}
    for mode, (survey, routed) in sorted(train.items()):
        if mode in args.two_slopes.split(","):
            params = fit_two_slopes(survey, routed)
        else:
            slope, intercept = np.polyfit(np.percentile(routed, QUANTILES), np.percentile(survey, QUANTILES), 1)
            params = {"intercept_min": round(float(intercept), 2), "slope": round(float(slope), 3)}
        calibration[mode] = params
        report[mode] = {"params": params, "train_before": summary(survey, routed, None), "train_after": summary(survey, routed, params)}
        if mode in check:
            report[mode]["check_before"] = summary(*check[mode], None)
            report[mode]["check_after"] = summary(*check[mode], params)
    args.output.write_text(json.dumps({"travel_time_calibration": calibration, "report": report}, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--config", required=True)
    c.add_argument("--ground-truth", required=True)
    c.add_argument("--demographics", required=True)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--workers", type=int, default=16)
    c.add_argument("--limit", type=int, default=0)
    c.set_defaults(run=collect)
    f = sub.add_parser("fit")
    f.add_argument("--trips", type=Path, required=True)
    f.add_argument("--check", type=Path)
    f.add_argument("--output", type=Path, required=True)
    f.add_argument("--two-slopes", default="car", help="comma-separated modes with a second slope for long trips")
    f.set_defaults(run=fit)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
