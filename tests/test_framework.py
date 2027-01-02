from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tripchain.distribution_reward import log_share, share_ratio
from tripchain.graphhopper import GraphHopperClient
from tripchain.optimizer import optimize_chain
from tripchain.rewards import score_rollout
from tripchain.scheduling import schedule_activity
from tripchain.rollout import merge_policy_outputs
from tripchain.environment import TripChainEnvironment
from tripchain.refinement import requires_student1_repair
from tripchain.residence import (
    augment_demographics,
    residence_from_activities,
    validate_residence_demographics,
)
from tripchain.inference import build_student2_user


class FakeClient:
    def routes(self, origin, destination, mode, departure_min):
        times = {"walk": 30.0, "bike": 10.0, "car": 8.0, "bus": 20.0, "subway": 15.0}
        return [
            {
                "route_id": f"{mode}:{origin['poi_id']}:{destination['poi_id']}",
                "mode": mode,
                "routing_profile": mode,
                "travel_time_min": times[mode],
                "distance_km": 3.0,
                "transfer_count": 0,
                "travel_time_source": "fake",
            }
        ]


def poi(name):
    return {"poi_id": name, "latitude": 37.5, "longitude": 127.0}


def write_rewards_config(tmp_path):
    """A minimal --config for scripts/prepare_policy_updates.py: reward settings, no distribution term."""
    path = tmp_path / "rewards.yaml"
    path.write_text(
        json.dumps(
            {
                "rewards": {  # JSON is valid YAML
                    "weights": {
                        "activity": 1.0,
                        "location": 1.0,
                        "dwell": 1.0,
                        "mode_preference": 0.5,
                        "feasibility": 1.5,
                        "start_time": 1.0,
                    },
                    "dwell_tolerance_min": 120.0,
                    "start_time_tolerance_min": 60.0,
                    "future_discount": 0.95,
                    "feasibility": {
                        "bonus": 1.0,
                        "time_per_minute": 0.01,
                        "route_per_leg": 0.5,
                        "mode_per_violation": 0.5,
                        "activity_per_violation": 0.5,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def optimizer_config(modes):
    return {
        "scheduling": {
            "day_minutes": 1440,
        },
        "graphhopper": {"modes": modes},
        "optimization": {
            "max_states_per_signature": 16,
            "max_total_states": 256,
            "selection_temperature": 0.01,
            "selection_seed": 1030,
            "diversity_time_bucket_min": 30,
            "preference_weight": 1.0,
            "distance_weight": 0.0,
            "transfer_weight": 0.0,
            "waiting_weight": 0.0,
        },
    }


def test_bike_time_is_walk_time_divided_by_three(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"paths": [{"time": 900000, "distance": 3000}]}).encode()

    monkeypatch.setattr("tripchain.graphhopper.urlopen", lambda *args, **kwargs: Response())
    client = GraphHopperClient(
        {
            "base_url": "http://localhost:8989",
            "service_date": "2026-08-06",
            "timezone_offset": "+09:00",
            "timeout_sec": 1,
            "bike_walk_speedup": 3,
        }
    )
    origin, destination = poi("a"), poi("b")
    walk = client.routes(origin, destination, "walk", 100)[0]
    bike = client.routes(origin, destination, "bike", 100)[0]
    assert walk["travel_time_min"] == 15
    assert bike["travel_time_min"] == 5
    assert bike["travel_time_source"] == "walk_divided_by_3"
    assert bike["routing_profile"] == "bike_proxy_walk"


def test_scheduler_does_not_force_day_to_1440_or_stretch_home():
    record = {
        "person_id": "p1",
        "demographics": {"can_drive": "no"},
        "activity_sequence": ["home", "work", "home"],
        "location_dwell_by_activity": [
            {"dwell_time_min": 100},
            {"dwell_time_min": 200},
            {"dwell_time_min": 100},
        ],
        "mode_preference": [{"rank": 1, "mode": "walk", "count": 2}],
    }
    selected, _ = optimize_chain(
        record,
        [[poi("h")], [poi("w")], [poi("h")]],
        FakeClient(),
        optimizer_config(["walk"]),
    )
    assert selected is not None
    assert selected["day_end_min"] == 460
    assert selected["unallocated_day_slack_min"] == 980
    assert selected["activities"][-1]["predicted_dwell_time_min"] == 100
    assert selected["activities"][-1]["end_min"] - selected["activities"][-1]["start_min"] == 100


def test_final_home_residual_fills_the_day_instead_of_overrunning():
    record = {
        "person_id": "p1",
        "demographics": {"can_drive": "no"},
        "activity_sequence": ["home", "work", "home"],
        "location_dwell_by_activity": [
            {"dwell_time_min": 400},
            {"dwell_time_min": 600},
            {"dwell_time_min": 900},  # would end past 1440 if taken literally
        ],
        "mode_preference": [{"rank": 1, "mode": "walk", "count": 2}],
    }
    layers = [[poi("h")], [poi("w")], [poi("h")]]
    literal, _ = optimize_chain(record, layers, FakeClient(), optimizer_config(["walk"]))
    assert literal is None
    config = optimizer_config(["walk"])
    config["scheduling"]["final_home_residual"] = True
    selected, _ = optimize_chain(record, layers, FakeClient(), config)
    assert selected is not None
    assert selected["day_end_min"] == 1440
    assert selected["activities"][1]["end_min"] - selected["activities"][1]["start_min"] == 600


def test_final_residual_also_ends_a_day_away_from_home():
    record = {
        "person_id": "p1",
        "demographics": {"can_drive": "no"},
        "activity_sequence": ["home", "work"],
        "location_dwell_by_activity": [{"dwell_time_min": 1000}, {"dwell_time_min": 900}],
        "mode_preference": [{"rank": 1, "mode": "walk", "count": 1}],
    }
    layers = [[poi("h")], [poi("w")]]
    config = optimizer_config(["walk"])
    config["scheduling"]["final_home_residual"] = True
    selected, _ = optimize_chain(record, layers, FakeClient(), config)
    assert selected is not None
    assert selected["day_end_min"] == 1440
    assert selected["activities"][-1]["activity_type"] == "work"


def test_dwell_reward_skips_final_home_when_it_is_residual():
    from tripchain.rewards import dwell_reward

    sequence = ["home", "work", "home"]
    predicted = [{"dwell_time_min": 400}, {"dwell_time_min": 600}, {"dwell_time_min": 100}]
    target = [{"dwell_time_min": 400}, {"dwell_time_min": 600}, {"dwell_time_min": 400}]
    assert dwell_reward(sequence, sequence, predicted, target, 30.0) < 1.0
    assert dwell_reward(sequence, sequence, predicted, target, 30.0, final_home_residual=True) == 1.0


def test_private_car_continuity_never_teleports_vehicle():
    record = {
        "person_id": "driver",
        "demographics": {"can_drive": "yes"},
        "activity_sequence": ["home", "work", "shopping", "home"],
        "location_dwell_by_activity": [{"dwell_time_min": 30}] * 4,
        "mode_preference": [
            {"rank": 1, "mode": "car_driver", "count": 2},
            {"rank": 2, "mode": "walk", "count": 1},
        ],
    }
    selected, _ = optimize_chain(
        record,
        [[poi("h")], [poi("w")], [poi("s")], [poi("h")]],
        FakeClient(),
        optimizer_config(["car", "walk"]),
    )
    assert selected is not None
    car_location = "h"
    for edge in selected["edges"]:
        if edge["mode"] == "car_driver":
            assert edge["origin_poi_id"] == car_location
            car_location = edge["destination_poi_id"]


def test_dense_reward_passes_future_feasibility_to_both_students():
    policy = {
        "activity_sequence": ["home", "work", "home"],
        "location_dwell_by_activity": [
            {"location": {"gu": "A", "administrative_dong_name": "x"}, "dwell_time_min": 100},
            {"location": {"gu": "A", "administrative_dong_name": "y"}, "dwell_time_min": 200},
            {"location": {"gu": "A", "administrative_dong_name": "x"}, "dwell_time_min": 100},
        ],
        "mode_preference": [{"rank": 1, "mode": "walk", "count": 2}],
    }
    target = {
        "activity_sequence": policy["activity_sequence"],
        "activities": policy["location_dwell_by_activity"],
        "mode_preference": policy["mode_preference"],
    }
    config = {
        "rewards": {
            "weights": {
                "activity": 1,
                "location": 1,
                "dwell": 1,
                "mode_preference": 1,
                "feasibility": 2,
            },
            "dwell_tolerance_min": 120,
            "future_discount": 0.9,
            "feasibility": {
                "bonus": 1,
                "time_per_minute": 0.01,
                "route_per_leg": 0.5,
                "mode_per_violation": 0.5,
                "activity_per_violation": 0.5,
            },
        }
    }
    result = score_rollout(policy, target, {"feasible": True, "violations": {}}, config)
    assert result["components"]["feasibility"] == 1
    assert result["returns"]["student2"] > 3
    assert result["returns"]["student1"] > 4


def test_activity_starts_on_arrival_without_time_windows():
    # Time windows were removed: a late arrival is kept and starts when it arrives.
    record = {
        "person_id": "late",
        "demographics": {"can_drive": "no"},
        "activity_sequence": ["home", "work"],
        "location_dwell_by_activity": [{"dwell_time_min": 500}, {"dwell_time_min": 60}],
        "mode_preference": [{"rank": 1, "mode": "walk", "count": 1}],
    }
    selected, _ = optimize_chain(record, [[poi("h")], [poi("w")]], FakeClient(), optimizer_config(["walk"]))
    assert selected is not None
    work = selected["activities"][1]
    assert work["start_min"] == work["arrival_min"] and work["waiting_min"] == 0
    timing = schedule_activity("work", 50, 60)
    assert timing["start_min"] == 50 and timing["end_min"] == 110 and timing["waiting_min"] == 0


def test_realized_return_is_feasibility_only():
    policy = {
        "activity_sequence": ["home"],
        "location_dwell_by_activity": [{"location": {}, "dwell_time_min": 1440}],
        "mode_preference": [],
    }
    target = {"activity_sequence": ["home"], "activities": policy["location_dwell_by_activity"], "mode_preference": []}
    config = {
        "rewards": {
            "weights": {"activity": 0, "location": 0, "dwell": 0, "mode_preference": 0, "feasibility": 2},
            "dwell_tolerance_min": 120,
            "future_discount": 0.5,
            "feasibility": {
                "bonus": 1,
                "time_per_minute": 0,
                "route_per_leg": 0,
                "mode_per_violation": 0,
                "activity_per_violation": 0,
            },
        }
    }
    environment = {"feasible": True, "violations": {}, "final_trip_chain": {"activities": [{"activity_type": "home"}]}}
    result = score_rollout(policy, target, environment, config)
    assert "time_window" not in result["components"]
    assert result["returns"]["student2"] == pytest.approx(0.5 * 2)
    assert result["returns"]["student1"] == pytest.approx(0.25 * 2)


def test_start_time_reward_compares_realized_starts_with_person_gt():
    from tripchain.rewards import start_time_reward

    target = [
        {"activity_type": "home", "start_time_min": 0},
        {"activity_type": "work", "start_time_min": 300},
        {"activity_type": "home", "start_time_min": 900},
    ]
    chain = {
        "activities": [
            {"activity_type": "home", "start_min": 0},
            {"activity_type": "work", "start_min": 360},
            {"activity_type": "home", "start_min": 900},
        ]
    }
    sequence = ["home", "work", "home"]
    # First home is excluded; work is 60 min late (exp(-1)), final home exact.
    assert start_time_reward(sequence, {"final_trip_chain": chain}, target, 60) == pytest.approx((math.exp(-1) + 1) / 2)
    # An extra unmatched activity scores 0 through the denominator.
    longer = {
        "activities": chain["activities"][:2] + [{"activity_type": "meal", "start_min": 500}] + chain["activities"][2:]
    }
    assert start_time_reward(sequence, {"final_trip_chain": longer}, target, 60) == pytest.approx(
        (math.exp(-1) + 1) / 3
    )
    # No realized schedule: nothing to judge.
    assert start_time_reward(sequence, {}, target, 60) == 0.0


def test_start_time_reward_enters_both_returns_as_realized_outcome():
    policy = {"activity_sequence": ["home", "work", "home"], "location_dwell_by_activity": [], "mode_preference": []}
    target = {
        "activity_sequence": ["home", "work", "home"],
        "mode_preference": [],
        "activities": [
            {"activity_type": "home", "start_time_min": 0},
            {"activity_type": "work", "start_time_min": 300},
            {"activity_type": "home", "start_time_min": 900},
        ],
    }
    config = {
        "rewards": {
            "weights": {
                "activity": 0,
                "location": 0,
                "dwell": 0,
                "mode_preference": 0,
                "feasibility": 0,
                "start_time": 1,
            },
            "dwell_tolerance_min": 120,
            "start_time_tolerance_min": 60,
            "future_discount": 0.5,
            "feasibility": {
                "bonus": 0,
                "time_per_minute": 0,
                "route_per_leg": 0,
                "mode_per_violation": 0,
                "activity_per_violation": 0,
            },
        }
    }
    environment = {
        "feasible": True,
        "violations": {},
        "final_trip_chain": {
            "activities": [
                {"activity_type": "home", "start_min": 0},
                {"activity_type": "work", "start_min": 300},
                {"activity_type": "home", "start_min": 900},
            ]
        },
    }
    result = score_rollout(policy, target, environment, config)
    assert result["components"]["start_time"] == pytest.approx(1.0)
    assert result["returns"]["student2"] == pytest.approx(0.5)
    assert result["returns"]["student1"] == pytest.approx(0.25)


def test_student_prompt_interfaces_match_original_two_stage_schema():
    student1 = {
        "person_id": "p",
        "demographics": {"age": 30},
        "activity_sequence": ["home"],
        "persona_bundle": {
            "professional_persona": "p",
            "family_persona": "f",
            "persona": "g",
            "hobbies_and_interests_list": ["h"],
        },
        "reasoning1": "r1",
    }
    student2 = {
        **student1,
        "location_dwell_by_activity": [
            {
                "activity_index": 0,
                "location": {"scope": "seoul", "administrative_dong_name": "Sajik-dong", "gu": "Jongno-gu"},
                "dwell_time_min": 100,
            }
        ],
        "mode_preference": [{"rank": 1, "mode": "walk", "count": 1}],
        "reasoning2": "r2",
    }
    merged = merge_policy_outputs(student1, student2)
    assert merged["activity_sequence"] == ["home"]
    assert set(merged) == {
        "person_id",
        "demographics",
        "activity_sequence",
        "persona_bundle",
        "reasoning1",
        "location_dwell_by_activity",
        "mode_preference",
        "reasoning2",
    }


def test_home_only_day_is_physically_feasible():
    class HomeGrounder:
        def sample_layers(self, record):
            home = {"poi_id": "home", "latitude": 37.5, "longitude": 127.0}
            return [[home]], [{"activity_index": 0, "synthetic_home_anchor": True}]

    environment = TripChainEnvironment.__new__(TripChainEnvironment)
    environment.config = {
        "scheduling": {
            "day_minutes": 1440,
        },
        "graphhopper": {"modes": ["walk"]},
        "optimization": {
            "max_states_per_signature": 16,
            "max_total_states": 256,
            "selection_temperature": 0.1,
            "selection_seed": 1030,
            "diversity_time_bucket_min": 30,
            "preference_weight": 1.0,
            "distance_weight": 0.0,
            "transfer_weight": 0.0,
            "waiting_weight": 0.0,
        },
    }
    environment.grounder = HomeGrounder()
    environment.client = object()
    result = environment.evaluate(
        {
            "person_id": "home-day",
            "activity_sequence": ["home"],
            "location_dwell_by_activity": [
                {
                    "activity_index": 0,
                    "location": {"scope": "seoul", "administrative_dong_name": "Sajik-dong", "gu": "Jongno-gu"},
                    "dwell_time_min": 1440,
                }
            ],
            "mode_preference": [],
        }
    )
    assert result["feasible"] is True
    assert result["final_trip_chain"]["day_end_min"] == 1440
    assert result["violations"]["activity_count"] == 0
    assert not requires_student1_repair({"failure_reason": "NO_FEASIBLE_GLOBAL_COMBINATION"})


def test_residence_is_added_to_the_demographics_seen_by_both_students():
    activities = [
        {
            "activity_type": "home",
            "location": {
                "sido": "Seoul",
                "gu": "Gangnam-gu",
                "administrative_dong_name": "Samseong 2-dong",
            },
        }
    ]
    residence = residence_from_activities(activities)
    assert residence == {
        "sido": "Seoul",
        "sigungu": "Gangnam-gu",
        "administrative_dong_name": "Samseong 2-dong",
    }
    demographics = augment_demographics({"age": 30}, residence)
    validate_residence_demographics(demographics)
    assert demographics["residence"] == residence


def test_residence_validation_rejects_incomplete_demographics():
    try:
        validate_residence_demographics({"residence": {"sido": "Seoul"}})
    except ValueError as error:
        assert "demographics.residence" in str(error)
    else:
        raise AssertionError("incomplete residence must be rejected")


def test_student2_prompt_is_the_original_four_key_schema_without_location_list():
    record = {
        "person_id": "p",
        "demographics": {
            "age": 30,
            "residence": {
                "sido": "Seoul",
                "sigungu": "Gangnam-gu",
                "administrative_dong_name": "Samseong 2-dong",
            },
        },
        "activity_sequence": ["home", "leisure", "home"],
        "persona_bundle": {},
        "reasoning1": "test",
        "status": "ok",
    }
    user = build_student2_user(record)
    assert set(user) == {"demographics", "activity_sequence", "persona_bundle", "reasoning1"}


def test_rollout_trace_keeps_exact_student2_prompt_for_policy_update(tmp_path):
    import subprocess
    import sys

    from tripchain.rollout import run_rollout

    class FixedEnvironment:
        def evaluate(self, record):
            return {"feasible": True, "violations": {}}

    demographics = {"age": 30}
    student2_input = {
        "demographics": demographics,
        "activity_sequence": ["home"],
        "persona_bundle": {},
        "reasoning1": "r1",
    }
    student1 = {
        "person_id": "p",
        "demographics": demographics,
        "activity_sequence": ["home"],
        "persona_bundle": {},
        "reasoning1": "r1",
    }
    student2 = {
        "person_id": "p",
        "demographics": demographics,
        "activity_sequence": ["home"],
        "location_dwell_by_activity": [],
        "mode_preference": [],
        "reasoning2": "r2",
        "student2_input": student2_input,
    }
    config = {
        "rewards": {
            "weights": {"activity": 1, "location": 1, "dwell": 1, "mode_preference": 1, "feasibility": 1},
            "dwell_tolerance_min": 120,
            "future_discount": 0.9,
            "feasibility": {
                "bonus": 1,
                "time_per_minute": 0,
                "route_per_leg": 0,
                "mode_per_violation": 0,
                "activity_per_violation": 0,
            },
        }
    }
    rows = []
    for rollout_id, reasoning in (("a", "r2"), ("b", "other")):
        row = run_rollout(
            student1,
            {**student2, "reasoning2": reasoning},
            {"activity_sequence": ["home"]},
            FixedEnvironment(),
            config,
            rollout_id,
        )
        rows.append(row)
    assert rows[0]["decision_trace"]["student2"]["input"] == student2_input
    assert rows[0]["decision_trace"]["student1"]["input"] == {"demographics": demographics}

    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts/prepare_policy_updates.py"
    config_path = write_rewards_config(tmp_path)
    subprocess.run(
        [sys.executable, str(script), str(rollouts), "--output-dir", str(tmp_path / "u"), "--config", config_path],
        check=True,
        capture_output=True,
    )
    update = json.loads((tmp_path / "u/student2_updates.jsonl").read_text().splitlines()[0])
    assert json.loads(update["messages"][0]["content"]) == student2_input

    legacy = dict(rows[0])
    legacy["decision_trace"] = {
        **rows[0]["decision_trace"],
        "student2": {**rows[0]["decision_trace"]["student2"], "input": None},
    }
    rollouts.write_text(json.dumps(legacy) + "\n" + json.dumps(rows[1]) + "\n", encoding="utf-8")
    failed = subprocess.run(
        [sys.executable, str(script), str(rollouts), "--output-dir", str(tmp_path / "v"), "--config", config_path],
        capture_output=True,
        text=True,
    )
    assert failed.returncode != 0 and "no stored prompt input" in failed.stderr


def test_student2_failure_resamples_the_unchanged_prompt(monkeypatch):
    from tripchain import inference

    calls = []
    outputs = iter(['{"bad": 1}', '{"ok": 1}'])

    def fake_generate(model, tokenizer, users, max_tokens, temperature, top_p):
        calls.append((users[0], temperature))
        return [next(outputs)]

    def validator(value):
        if "ok" not in value:
            raise ValueError("invalid")

    monkeypatch.setattr(inference, "generate_batch", fake_generate)
    user = {"demographics": {}, "activity_sequence": ["home"]}
    value = inference.resample_valid(None, None, user, 10, 4, 0.7, 0.9, validator)
    assert value == {"ok": 1}
    assert calls == [(user, 0.7), (user, 0.7)]


def test_resume_merge_keeps_repaired_base_rows_over_stale_shards(tmp_path):
    from tripchain.parallel_inference import merge_successful_outputs

    base = tmp_path / "student1.jsonl"
    shard = tmp_path / "student1.shard0-of-1.jsonl"
    base.write_text(json.dumps({"person_id": "p", "activity_sequence": ["repaired"]}) + "\n")
    shard.write_text(
        json.dumps({"person_id": "p", "activity_sequence": ["stale"]})
        + "\n"
        + json.dumps({"person_id": "q", "activity_sequence": ["new"]})
        + "\n"
    )
    merged = merge_successful_outputs([{"person_id": "p"}, {"person_id": "q"}], base, [shard], include_base=True)
    rows = [json.loads(line) for line in base.read_text().splitlines()]
    assert merged == 2
    assert [row["activity_sequence"] for row in rows] == [["repaired"], ["new"]]


def test_location_and_dwell_rewards_align_activities_like_evaluation():
    from tripchain.rewards import dwell_reward, location_reward

    def item(gu, dong, dwell):
        return {"location": {"gu": gu, "administrative_dong_name": dong}, "dwell_time_min": dwell}

    target_sequence = ["home", "work", "home"]
    target = [item("Mapo-gu", "a", 600), item("Gangnam-gu", "b", 480), item("Mapo-gu", "a", 300)]
    predicted_sequence = ["home", "shopping", "work", "home"]
    predicted = [
        item("Mapo-gu", "a", 600),
        item("Jung-gu", "c", 60),
        item("Gangnam-gu", "b", 480),
        item("Mapo-gu", "a", 300),
    ]
    # All three matched activities are correct; the extra activity scores 0.
    assert location_reward(predicted_sequence, target_sequence, predicted, target) == 3 / 4
    assert dwell_reward(predicted_sequence, target_sequence, predicted, target, 120) == 3 / 4
    # rewards.matched_denominator: only the matched activities are scored, so the extra one costs nothing here.
    assert location_reward(predicted_sequence, target_sequence, predicted, target, matched=True) == 1.0
    assert dwell_reward(predicted_sequence, target_sequence, predicted, target, 120, matched=True) == 1.0


def test_matched_denominator_counts_a_sequence_difference_only_in_the_activity_reward():
    from tripchain.rewards import score_rollout, trip_mode_reward

    def item(dong, dwell):
        return {"location": {"gu": "Mapo-gu", "administrative_dong_name": dong}, "dwell_time_min": dwell}

    target = {
        "activity_sequence": ["home", "work", "home"],
        "activities": [item("a", 600), item("b", 480), item("a", 300)],
        "trip_modes": ["bus", "bus"],
    }
    policy = {
        "activity_sequence": ["home", "work", "shopping", "home"],
        "location_dwell_by_activity": [item("a", 600), item("b", 480), item("c", 30), item("a", 300)],
        "trip_modes": ["bus", "walk", "bus"],
    }
    config = {
        "rewards": {
            "weights": {"activity": 1.0, "location": 1.0, "dwell": 1.0, "trip_mode": 0.5, "feasibility": 1.5},
            "future_discount": 0.95,
            "dwell_tolerance_min": 120,
            "feasibility": {},
        }
    }
    longest = score_rollout(policy, target, {"status": "outside_poi_coverage"}, config)["components"]
    config["rewards"]["matched_denominator"] = True
    matched = score_rollout(policy, target, {"status": "outside_poi_coverage"}, config)["components"]
    assert longest["activity"] == matched["activity"] == pytest.approx(6 / 7)
    assert (longest["location"], longest["dwell"], longest["trip_mode"]) == (3 / 4, 3 / 4, 2 / 3)
    assert (matched["location"], matched["dwell"], matched["trip_mode"]) == (1.0, 1.0, 1.0)
    # No matched trip scores 0, and a day without trips on both sides still scores 1.
    assert trip_mode_reward(["home"], ["home", "work", "home"], [], ["bus", "bus"], matched=True) == 0.0
    assert trip_mode_reward(["home"], ["home"], [], [], matched=True) == 1.0


def test_two_level_groups_compare_student2_within_one_student1_output(tmp_path):
    import subprocess
    import sys

    def rollout(branch, sample, s1_return, s2_return):
        return {
            "person_id": "p",
            "rollout_id": f"{branch}-{sample}",
            "status": "ok",
            "decision_trace": {
                "student1": {"input": {"demographics": {}}, "output": {"activity_sequence": [branch]}},
                "student2": {"input": {"activity_sequence": [branch]}, "output": {"reasoning2": sample}},
            },
            "rewards": {"components": {}, "returns": {"student1": s1_return, "student2": s2_return}},
        }

    rows = [
        rollout("A", "1", 1.0, 1.0),
        rollout("A", "2", 3.0, 3.0),
        rollout("B", "1", 0.0, 9.0),
        rollout("B", "2", 0.0, 9.5),
    ]
    path = tmp_path / "rollouts.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts/prepare_policy_updates.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            str(path),
            "--output-dir",
            str(tmp_path / "u"),
            "--config",
            write_rewards_config(tmp_path),
        ],
        check=True,
        capture_output=True,
    )
    read = lambda name: [json.loads(line) for line in (tmp_path / "u" / name).read_text().splitlines()]

    student2 = {row["rollout_id"]: row["group_advantage"] for row in read("student2_updates.jsonl")}
    # B's high Student2 returns are not compared against A's samples: each branch is
    # centered on its own mean, then both share one pooled std, so B's near-tie
    # (9.0 vs 9.5) gets a smaller advantage than A's clear gap (1.0 vs 3.0).
    scale = math.sqrt((1.0 + 1.0 + 0.0625 + 0.0625) / 4)
    assert student2 == pytest.approx(
        {"A-1": -1.0 / scale, "A-2": 1.0 / scale, "B-1": -0.25 / scale, "B-2": 0.25 / scale}
    )

    student1 = read("student1_updates.jsonl")
    assert [(row["return"], row["group_advantage"], row["branch_size"]) for row in student1] == [
        (2.0, 1.0, 2),
        (0.0, -1.0, 2),
    ]


def test_pooled_advantages_keep_between_group_magnitudes():
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts/prepare_policy_updates.py"
    spec = importlib.util.spec_from_file_location("prepare_policy_updates", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    (clear, tie, three), _ = module.pooled_advantages([[0.0, 4.0], [1.0, 1.1], [0.0, 1.0, 2.0]])
    # Centered within each group, so every group sums to zero.
    assert sum(clear) == pytest.approx(0.0) and sum(three) == pytest.approx(0.0)
    # A per-group z-score would give the near-tie group +/-1 like the clear one.
    assert abs(tie[0]) < 0.05 * abs(clear[0])
    flat = clear + tie + three
    assert math.sqrt(sum(value * value for value in flat) / len(flat)) == pytest.approx(1.0)
    # All-equal returns: zero std falls back to 1.0 instead of dividing by zero.
    assert module.pooled_advantages([[2.0, 2.0], [5.0, 5.0]])[0] == [[0.0, 0.0], [0.0, 0.0]]


def test_trace_output_order_follows_the_configured_profile():
    from tripchain.common import OUTPUT_ORDERS
    from tripchain.rollout import run_rollout

    assert OUTPUT_ORDERS["reason_first"] == (
        ("persona_bundle", "reasoning1", "activity_sequence"),
        ("reasoning2", "location_dwell_by_activity", "mode_preference"),
    )

    class FixedEnvironment:
        def evaluate(self, record):
            return {"feasible": True, "violations": {}}

    student1 = {
        "person_id": "p",
        "demographics": {},
        "activity_sequence": ["home"],
        "persona_bundle": {},
        "reasoning1": "r1",
    }
    student2 = {
        "person_id": "p",
        "activity_sequence": ["home"],
        "location_dwell_by_activity": [],
        "mode_preference": [],
        "reasoning2": "r2",
        "student2_input": {},
    }
    for name, (order1, order2) in OUTPUT_ORDERS.items():
        config = {
            "inference": {"output_order": name},
            "rewards": {
                "weights": {"activity": 1, "location": 1, "dwell": 1, "mode_preference": 1, "feasibility": 1},
                "dwell_tolerance_min": 120,
                "future_discount": 0.9,
                "feasibility": {
                    "bonus": 1,
                    "time_per_minute": 0,
                    "route_per_leg": 0,
                    "mode_per_violation": 0,
                    "activity_per_violation": 0,
                },
            },
        }
        trace = run_rollout(student1, student2, {"activity_sequence": ["home"]}, FixedEnvironment(), config)[
            "decision_trace"
        ]
        assert tuple(trace["student1"]["output"]) == order1
        assert tuple(trace["student2"]["output"]) == order2


def test_outside_seoul_activity_is_set_aside_like_tripchain_1015():
    from tripchain.rewards import feasibility_reward

    environment = TripChainEnvironment.__new__(TripChainEnvironment)
    environment.config = {}

    def record(home_scope, work_scope):
        place = lambda scope: {"location": {"scope": scope}, "dwell_time_min": 60}
        return {
            "person_id": "p",
            "activity_sequence": ["home", "work", "home"],
            "location_dwell_by_activity": [place(home_scope), place(work_scope), place(home_scope)],
        }

    outside = environment.evaluate(record("seoul", "external"))
    assert outside["status"] == "outside_poi_coverage" and outside["feasible"] is None
    config = {
        "rewards": {
            "feasibility": {
                "bonus": 1,
                "time_per_minute": 0.01,
                "route_per_leg": 0.5,
                "mode_per_violation": 0.5,
                "activity_per_violation": 0.5,
            }
        }
    }
    assert feasibility_reward(outside, config) == 0.0
    home_outside = environment.evaluate(record("external", "seoul"))
    assert home_outside["feasible"] is False and "HOME_OUTSIDE_SEOUL" in home_outside["failure_reason"]


def test_outside_poi_coverage_rollouts_are_not_penalized_in_groups():
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts/prepare_policy_updates.py"
    spec = importlib.util.spec_from_file_location("prepare_policy_updates", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rewards = {"weights": {"feasibility": 1.5}, "future_discount": 0.5}

    def row(status, feasibility, local):
        realized = 1.5 * feasibility
        return {
            "status": status,
            "rewards": {
                "components": {"feasibility": feasibility},
                "returns": {"student2": local + 0.5 * realized, "student1": local + 0.25 * realized},
            },
        }

    # A group with an unjudged sample is compared on its local terms only: the outside
    # sample with the better location wins, and it cannot escape an infeasible sibling.
    rows = [row("ok", 1.0, 1.0), row("infeasible", 0.0, 1.0), row("outside_poi_coverage", 0.0, 2.0)]
    assert module.neutral_returns(rows, rewards) == [(1.0, 1.0), (1.0, 1.0), (2.0, 2.0)]
    # Without an unjudged sample, the full returns are kept.
    judged = rows[:2]
    assert module.neutral_returns(judged, None) == [(1.0 + 0.25 * 1.5, 1.0 + 0.5 * 1.5), (1.0, 1.0)]


def test_outside_seoul_is_scored_as_a_location_choice():
    from tripchain.rewards import location_match

    def seoul(dong, gu):
        return {"scope": "seoul", "administrative_dong_name": dong, "gu": gu}

    def observed(dong, gu, sido="Seoul"):
        return {"administrative_dong_name": dong, "gu": gu, "sido": sido}

    def external(sigungu, sido):
        return {"scope": "external", "sido": sido, "sigungu": sigungu}

    assert location_match(seoul("a", "Mapo-gu"), observed("a", "Mapo-gu")) == 1.0
    assert location_match(seoul("b", "Mapo-gu"), observed("a", "Mapo-gu")) == 0.5
    # Sigungu is the finest level Student2 can name outside Seoul: full credit.
    truth = observed("Gochon-eup", "Gimpo-si", "Gyeonggi-do")
    assert location_match(external("Gimpo-si", "Gyeonggi-do"), truth) == 1.0
    assert location_match(external("Suwon-si", "Gyeonggi-do"), truth) == 0.5
    # Wrong side of the Seoul boundary scores 0 either way.
    assert location_match(external("Gimpo-si", "Gyeonggi-do"), observed("a", "Mapo-gu")) == 0.0
    assert location_match(seoul("a", "Mapo-gu"), truth) == 0.0


def trip_mode_record(trip_modes, can_drive="yes"):
    return {
        "person_id": "tm",
        "demographics": {"can_drive": can_drive},
        "activity_sequence": ["home", "work", "home"],
        "location_dwell_by_activity": [{"dwell_time_min": 400}, {"dwell_time_min": 500}, {"dwell_time_min": 400}],
        "trip_modes": trip_modes,
    }


def test_each_leg_is_routed_in_the_student2_trip_mode():
    layers = [[poi("h")], [poi("w")], [poi("h")]]
    selected, stats = optimize_chain(
        trip_mode_record(["subway", "bus"]),
        layers,
        FakeClient(),
        optimizer_config(["walk", "bike", "bus", "subway", "car"]),
    )
    assert [edge["mode"] for edge in selected["edges"]] == ["subway", "bus"]
    assert not any(edge["mode_fallback"] for edge in selected["edges"])
    assert stats["mode_fallback_transitions"] == 0


def test_unrealizable_trip_mode_falls_back_and_counts_as_mode_violation():
    from tripchain.environment import _violations

    # Took the subway to work, so the car is still at home for the drive back.
    layers = [[poi("h")], [poi("w")], [poi("h")]]
    selected, stats = optimize_chain(
        trip_mode_record(["subway", "car_driver"]),
        layers,
        FakeClient(),
        optimizer_config(["walk", "bus", "subway", "car"]),
    )
    assert selected is not None
    assert selected["edges"][1]["mode_fallback"] is True
    assert selected["edges"][1]["mode"] != "car_driver"
    assert _violations(selected, stats)["mode_count"] == 1


def test_a_bus_path_stands_for_a_missing_subway_path_and_fallbacks_are_the_quickest():
    class BusOnly(FakeClient):
        def routes(self, origin, destination, mode, departure_min):
            return [] if mode == "subway" else super().routes(origin, destination, mode, departure_min)

    class NoTransit(FakeClient):
        def routes(self, origin, destination, mode, departure_min):
            return [] if mode in ("subway", "bus") else super().routes(origin, destination, mode, departure_min)

    record = {
        "person_id": "p",
        "demographics": {"can_drive": "no"},
        "activity_sequence": ["home", "work"],
        "location_dwell_by_activity": [{"dwell_time_min": 60}, {"dwell_time_min": 60}],
        "trip_modes": ["subway"],
    }
    config = optimizer_config(["walk", "bike", "bus", "subway", "car"])
    config["optimization"].update(transit_substitute=True, fallback_fastest=True)
    layers = [[poi("h")], [poi("w")]]
    leg = optimize_chain(record, layers, BusOnly(), config)[0]["edges"][0]
    assert (leg["mode"], leg["mode_fallback"], leg["travel_time_min"]) == ("subway", False, 20.0)
    assert leg["transit_substitute"] is True
    # Without any transit path it is a violation, replaced by the car (8 min), not the walk (30 min).
    leg = optimize_chain(record, layers, NoTransit(), config)[0]["edges"][0]
    assert leg["mode_fallback"] is True and leg["travel_time_min"] == 8.0
    # Configs without the switches keep the violation.
    config["optimization"].update(transit_substitute=False, fallback_fastest=False)
    assert optimize_chain(record, layers, BusOnly(), config)[0]["edges"][0]["mode_fallback"] is True


def test_a_subway_trip_is_routed_by_subway_where_the_bus_is_quicker():
    from tripchain.graphhopper import GraphHopperClient

    def path(minutes, *routes):
        ride = [{"type": "pt", "route_id": route, "geometry": {"coordinates": [[127.0, 37.5], [127.1, 37.5]]}} for route in routes]
        return {"time": minutes * 60000, "distance": 500.0, "transfers": len(routes) - 1, "legs": ride}

    def client(answers, **extra):
        value = GraphHopperClient({"base_url": "http://x", "service_date": "2026-08-06", "timezone_offset": "+09:00", "timeout_sec": 30, **extra})
        asked = []

        def fetch(url):
            kind = "blocked" if "blocked_route_types=169" in url else "hour" if "profile_duration" in url else "shared"
            asked.append(kind)
            return answers.get(kind, [])

        value._fetch = fetch
        return value, asked

    here, there = poi("a"), {"poi_id": "b", "latitude": 37.5, "longitude": 127.1}
    masks = {"blocked_route_types": {"bus": 214, "subway": 169}}
    quick_bus = [path(20, "BR_1")]
    value, asked = client({"shared": quick_bus, "blocked": [path(35, "RR_2")]}, **masks)
    route = value.routes(here, there, "subway", 480)[0]
    assert (route["travel_time_min"], route["transit_route_ids"], asked) == (35.0, ["RR_2"], ["shared", "blocked"])
    assert route["distance_km"] > 8  # the ride, not only the walk to the station
    # Only reachable with a bus to the station: the quickest such path of the next hour.
    value, asked = client({"shared": quick_bus, "hour": [path(50, "BR_1", "RR_2"), path(40, "BR_3", "RR_2")]}, **masks)
    assert value.routes(here, there, "subway", 480)[0]["travel_time_min"] == 40.0 and asked[-1] == "hour"
    # Not asked again when there is one already, nor without the setting.
    value, asked = client({"shared": [path(30, "RR_2")]}, **masks)
    assert value.routes(here, there, "subway", 480) and asked == ["shared"]
    value, asked = client({"shared": quick_bus})
    assert value.routes(here, there, "subway", 480) == [] and asked == ["shared"]


def test_main_mode_is_the_longest_vehicle_stage():
    from tripchain.trip_modes import main_mode, mode_preference_from_trips

    assert main_mode([("walk", 8), ("bus", 5), ("subway", 30), ("walk", 6)]) == "subway"
    assert main_mode([("walk", 20), ("subway", 5)]) == "subway"  # walking to transit is access
    assert main_mode([("walk", 15)]) == "walk"
    assert main_mode([("bus", 10), ("subway", 10)]) == "subway"  # tie: survey order
    assert mode_preference_from_trips(["subway", "walk", "subway"])[0] == {"rank": 1, "mode": "subway", "count": 2}


def test_trip_mode_reward_aligns_trips_through_their_arrival_activities():
    from tripchain.rewards import trip_mode_reward

    sequence = ["home", "work", "home"]
    assert trip_mode_reward(sequence, sequence, ["subway", "bus"], ["subway", "walk"]) == 0.5
    assert trip_mode_reward(["home"], ["home"], [], []) == 1.0
    # A missing activity drops its trip; the denominator keeps the longer chain.
    assert (
        trip_mode_reward(
            ["home", "work", "home"], ["home", "shopping", "work", "home"], ["bus", "bus"], ["walk", "bus", "bus"]
        )
        == 2 / 3
    )


def test_student2_trip_mode_schema_is_validated():
    from tripchain.inference import validate_student2

    location = {"scope": "seoul", "administrative_dong_name": "a", "gu": "b"}
    value = {
        "reasoning2": "r",
        "location_dwell_by_activity": [
            {"activity_index": i, "location": location, "dwell_time_min": 10} for i in range(3)
        ],
        "trip_modes": ["subway", "walk"],
    }
    validate_student2(value, ["home", "work", "home"])
    with pytest.raises(ValueError):
        validate_student2({**value, "trip_modes": ["subway"]}, ["home", "work", "home"])
    with pytest.raises(ValueError):
        validate_student2({**value, "trip_modes": ["subway", "rocket"]}, ["home", "work", "home"])


def test_distribution_reward_penalizes_overgenerated_values():
    from tripchain.distribution_reward import build_distribution_rewards

    demo = {"occupation": "office_worker", "age": 40, "gender": "female"}
    hwh, hwoh = ["home", "work", "home"], ["home", "work", "other", "home"]
    truth = [(demo, hwh, ["subway", "subway"])] * 5 + [(demo, hwoh, ["bus", "walk", "bus"])] * 5
    branches = [(demo, hwh)] * 9 + [(demo, hwoh)]
    rollouts = [(demo, ["subway", "subway"])] * 9 + [(demo, ["bus", "walk", "bus"])]
    sequence, modes = build_distribution_rewards(branches, rollouts, truth, prior_strength=1.0, score=log_share(3.0))
    assert sequence[0] < 0 < sequence[-1]
    assert modes[0] < 0 < modes[-1]


def test_distribution_reward_leaves_the_sample_out_of_q():
    # A rare pattern under-generated as a class (1 of 10 vs 3 of 10 in the truth)
    # but unique in its cell: with itself counted in Q it was penalized.
    from tripchain.distribution_reward import build_distribution_rewards

    demo = {"occupation": "office_worker", "age": 40, "gender": "female"}
    hwh, rare = ["home", "work", "home"], ["home", "work", "other", "shopping", "home"]
    truth = [(demo, hwh, [])] * 7 + [(demo, rare, [])] * 3
    branches = [(demo, hwh)] * 9 + [(demo, rare)]
    sequence, _ = build_distribution_rewards(branches, [], truth, prior_strength=1.0, score=log_share(3.0))
    assert sequence[-1] > 0 > sequence[0]


def test_distance_mode_reward_changes_the_mode_of_the_right_trips():
    # Truth: short trips walk, long trips subway. The policy uses subway for half of
    # the short trips. Demographic-only cells see too much subway and also punish
    # subway on long trips; distance cells punish only the short-trip subway.
    from tripchain.distribution_reward import build_distribution_rewards

    demo = {"occupation": "office_worker", "age": 40, "gender": "female"}
    truth = [(demo, [], ["walk", "subway"], ["same_dong", "10km+"])] * 10
    rollouts = [(demo, ["walk", "subway"], ["same_dong", "10km+"])] * 5 + [
        (demo, ["subway", "subway"], ["same_dong", "10km+"])
    ] * 5
    _, by_distance = build_distribution_rewards([], rollouts, truth, prior_strength=1.0, score=log_share(3.0))
    _, by_demo = build_distribution_rewards(
        [], [r[:2] for r in rollouts], [t[:3] for t in truth], prior_strength=1.0, score=log_share(3.0)
    )
    assert by_distance[0] > 0 > by_distance[-1]
    # long-trip subway is right in both rollouts: its distance-cell reward is the same
    # for good and bad rollouts, so the gap comes from the short trip only
    assert by_distance[0] - by_distance[-1] > by_demo[0] - by_demo[-1] > 0


def test_distance_mode_reward_leaves_own_trips_out_per_cell():
    from collections import Counter
    from tripchain.distribution_reward import MODE_DISTANCE_LEVELS, CellDistribution

    demo = {"occupation": "office_worker", "age": 40, "gender": "female"}
    item = lambda band, mode: ({**demo, "distance_band": band}, mode)
    q = CellDistribution(
        [item("same_dong", "walk")] * 3 + [item("10km+", "subway")] * 3,
        {"walk", "subway"},
        prior_strength=1.0,
        levels=MODE_DISTANCE_LEVELS,
    )
    own = [item("same_dong", "walk"), item("10km+", "subway")]
    exclude = q.own_counts_by_key(own)
    # the short-trip cell loses one walk, the long-trip cell one subway, the root both
    keys_short = [k for k in exclude if k and k[0] == "same_dong"]
    assert all(exclude[k] == Counter({"walk": 1}) for k in keys_short)
    assert exclude[()] == Counter({"walk": 1, "subway": 1})
    # leaving one walk out of three still makes walk the dominant short-trip mode
    assert q.prob(*own[0], exclude_by_key=exclude) > 0.5


def test_trip_distance_bands():
    from tripchain.trip_distance import TripDistance

    centroids = {"1": (37.50, 127.00), "2": (37.51, 127.00), "3": (37.60, 127.00)}
    d = TripDistance(centroids, {("a-dong", "b-gu"): "2"})
    loc = lambda code: {"administrative_dong_code": code}
    assert d.band(loc("1"), loc("1")) == "same_dong"
    assert d.band(loc("1"), {"administrative_dong_name": "A-dong", "gu": "B-gu"}) == "<3km"
    assert d.band(loc("1"), loc("3")) == "10km+"
    assert d.band(loc("1"), loc("4150000000")) == "outside_seoul"
    assert d.band(loc("1"), {"scope": "external"}) == "outside_seoul"
    assert d.day_bands([{"location": loc("1")}, {"location": loc("1")}, {"location": loc("3")}]) == [
        "same_dong",
        "10km+",
    ]


def test_departure_reward_spreads_hours_within_the_same_purpose():
    # Truth: workers leave at 5, 7 and 8; the policy sends 9 of 10 at 8 o'clock.
    from tripchain.distribution_reward import build_departure_rewards

    demo = {"occupation": "office_worker", "age": 40, "gender": "female"}
    truth = [(demo, "work", "5")] * 3 + [(demo, "work", "7")] * 3 + [(demo, "work", "8")] * 4
    rollouts = [(demo, "work", "8")] * 9 + [(demo, "work", "5"), None]
    rewards = build_departure_rewards(rollouts, truth, prior_strength=1.0, score=log_share(3.0))
    assert rewards[0] < 0 < rewards[9]
    assert rewards[10] == 0.0


def test_departure_reward_compares_within_the_first_purpose():
    # Shopping leaves at 13 in the truth; a 13 o'clock shopper is not pushed
    # towards the workers' 8 o'clock although workers dominate the people.
    from tripchain.distribution_reward import build_departure_rewards

    demo = {"occupation": "office_worker", "age": 40, "gender": "female"}
    truth = [(demo, "work", "8")] * 20 + [(demo, "shopping", "13")] * 5
    rollouts = [(demo, "work", "8")] * 20 + [(demo, "shopping", "13")] * 3 + [(demo, "shopping", "8")] * 2
    rewards = build_departure_rewards(rollouts, truth, prior_strength=1.0, score=log_share(3.0))
    assert rewards[20] > 0 > rewards[-1]


def test_student1_rejects_unknown_activity_types():
    from tripchain.inference import validate_student1

    value = {
        "activity_sequence": ["home", "farm", "home"],
        "persona_bundle": {
            "professional_persona": "",
            "family_persona": "",
            "persona": "",
            "hobbies_and_interests_list": [],
        },
        "reasoning1": "x",
    }
    with pytest.raises(ValueError, match="unknown activity"):
        validate_student1(value)
    validate_student1({**value, "activity_sequence": ["home", "work", "home"]})


def test_mode_fallback_penalty_is_a_share_of_the_day_legs():
    from tripchain.rewards import feasibility_reward

    cfg = {
        "rewards": {
            "feasibility": {
                "bonus": 1,
                "time_per_minute": 0.01,
                "route_per_leg": 0.5,
                "mode_share_penalty": 1.0,
                "activity_per_violation": 0.5,
            }
        }
    }

    def day(legs, fallbacks):
        trips = [{"mode_fallback": i < fallbacks} for i in range(legs)]
        return {
            "status": "ok",
            "feasible": True,
            "final_trip_chain": {"trips": trips},
            "violations": {"time_min": 0, "route_count": 0, "mode_count": fallbacks, "activity_count": 0},
        }

    # home-work-home with one unroutable leg keeps the former per-violation 0.5
    assert feasibility_reward(day(2, 1), cfg) == 0.5
    # the same fallback rate on a longer day is no longer penalized more
    assert feasibility_reward(day(4, 2), cfg) == feasibility_reward(day(2, 1), cfg)
    assert feasibility_reward(day(6, 1), cfg) > feasibility_reward(day(2, 1), cfg)
    # configs without the key keep the per-violation count
    old = {"rewards": {"feasibility": {**cfg["rewards"]["feasibility"], "mode_per_violation": 0.5}}}
    del old["rewards"]["feasibility"]["mode_share_penalty"]
    assert feasibility_reward(day(4, 2), old) == 0.0


def test_location_reward_can_leave_home_out():
    from tripchain.rewards import location_reward

    def stay(dong):
        return {"location": {"scope": "seoul", "administrative_dong_name": dong, "gu": "A-gu"}}

    def score(sequence, dongs, target=("home", "work", "home"), target_dongs=("h", "w", "h")):
        days = [stay(d) for d in dongs], [stay(d) for d in target_dongs]
        return location_reward(list(sequence), list(target), *days, matched=True, exclude_home=True)

    assert score(["home", "work", "home"], ["h", "w", "h"]) == 1.0
    assert score(["home", "work", "home"], ["h", "x", "h"]) == 0.5
    # Only the homes match: no longer a perfect location score.
    assert score(["home", "leisure", "home"], ["h", "w", "h"]) == 0.0
    assert score(["home"], ["h"]) == 0.0
    # Neither day leaves home.
    assert score(["home"], ["h"], ["home"], ["h"]) == 1.0


def test_infeasible_days_lose_one_penalty_whatever_the_cause():
    from tripchain.rewards import feasibility_reward

    settings = {"bonus": 1.0, "infeasible_penalty": 2.0, "time_per_minute": 0.01, "mode_share_penalty": 1.0}
    config = {"rewards": {"feasibility": {**settings, "student2_mode_per_violation": 0.5}}}

    def score(feasible, **violations):
        return feasibility_reward({"feasible": feasible, "violations": violations}, config, student2=True)

    assert score(True) == 1.0
    assert score(False, time_min=60, route_count=1) == pytest.approx(-1.6)
    # No building in the dong and a home outside Seoul score the same.
    assert score(False, route_count=1, activity_count=1) == score(False, route_count=1) == -1.0
    assert score(True, mode_count=3) > score(False, route_count=1)
    # Unroutable modes are counted on feasible days only.
    assert score(False, route_count=1, mode_count=1) == -1.0


def test_student2_loses_a_fixed_amount_per_unroutable_mode_and_student1_a_share():
    from tripchain.rewards import score_rollout

    def returns(fallbacks, **extra):
        environment = {
            "status": "ok",
            "feasible": True,
            "final_trip_chain": {"trips": [{"mode_fallback": i < fallbacks} for i in range(4)]},
            "violations": {"mode_count": fallbacks},
        }
        config = {
            "rewards": {
                "weights": {"activity": 1.0, "location": 1.0, "dwell": 0.0, "trip_mode": 0.5, "feasibility": 1.5},
                "dwell_tolerance_min": 120,
                "future_discount": 0.95,
                "feasibility": {
                    "bonus": 1.0,
                    "time_per_minute": 0.01,
                    "route_per_leg": 0.5,
                    "mode_share_penalty": 1.0,
                    "activity_per_violation": 0.5,
                    **extra,
                },
            }
        }
        return score_rollout({"activity_sequence": ["home"]}, {"activity_sequence": ["home"]}, environment, config)

    clean, one, two = (returns(n, student2_mode_per_violation=0.5)["returns"] for n in (0, 1, 2))
    # Student2: 0.5 per violation; Student1: 1/4 of the day per violation.
    assert clean["student2"] - one["student2"] == pytest.approx(0.95 * 1.5 * 0.5)
    assert clean["student2"] - two["student2"] == pytest.approx(0.95 * 1.5 * 1.0)
    assert clean["student1"] - one["student1"] == pytest.approx(0.95**2 * 1.5 * 0.25)
    # Without the key both Students keep the share.
    assert returns(1)["returns"]["student2"] == pytest.approx(clean["student2"] - 0.95 * 1.5 * 0.25)
    assert "feasibility_student2" not in returns(1)["components"]


def test_distance_band_reward_moves_far_work_trips_closer():
    from tripchain.distribution_reward import distance_band_rewards

    demo = {"occupation": "office_worker", "age": 40, "gender": "female"}
    # GT: work trips mostly short; policy: half of the work trips far.
    truth = [(demo, ["work", "home"], ["<3km", "<3km"])] * 8 + [(demo, ["work", "home"], ["10km+", "10km+"])] * 2
    near = (demo, ["work", "home"], ["<3km", "<3km"])
    far = (demo, ["work", "home"], ["10km+", "10km+"])
    rewards = distance_band_rewards([near, far] * 5, truth, prior_strength=1.0, score=log_share(3.0))
    assert rewards[0] > 0 > rewards[1]
    # purpose matters: far shopping trips are judged in the shopping cell, not by work trips
    shop_truth = truth + [(demo, ["shopping", "home"], ["10km+", "10km+"])] * 10
    shop = (demo, ["shopping", "home"], ["10km+", "10km+"])
    r = distance_band_rewards([near, far] * 5 + [shop] * 10, shop_truth, prior_strength=1.0, score=log_share(3.0))
    assert r[-1] > r[1]


def test_activity_count_reward_rewards_the_undergenerated_length_for_any_sequence():
    from tripchain.distribution_reward import activity_count_rewards

    demo = {"occupation": "office_worker", "age": 30, "gender": "female"}
    long_day = ["home", "work", "eat_out", "work", "home"]
    truth = [(demo, ["home", "work", "home"], [])] * 5 + [(demo, long_day, [])] * 5
    # The policy generates the 3-activity day 9 times in 10; its only long day is a sequence the truth never has.
    unseen_long = ["home", "leisure", "shopping", "leisure", "home"]
    branches = [(demo, ["home", "work", "home"])] * 9 + [(demo, unseen_long)]
    rewards = activity_count_rewards(branches, truth, prior_strength=1.0, score=log_share(3.0))
    assert all(value < 0 for value in rewards[:9])
    assert rewards[9] > 0
    from tripchain.distribution_reward import activity_count_bucket

    assert activity_count_bucket(["a"] * 9) == activity_count_bucket(["a"] * 12) == "9"


def test_balanced_smoothing_does_not_reward_a_value_neither_side_has():
    from tripchain.distribution_reward import build_distribution_rewards

    demo = {"occupation": "office_worker", "age": 30, "gender": "female"}
    truth = [(demo, ["home", "work", "home"], [])] * 50
    # Two generated samples per person; one branch is a sequence the truth does not have.
    branches = [(demo, ["home", "work", "home"])] * 99 + [(demo, ["home", "leisure", "home"])]
    plain, _ = build_distribution_rewards(branches, [], truth, prior_strength=20.0, score=log_share(3.0))
    balanced, _ = build_distribution_rewards(branches, [], truth, prior_strength=20.0, score=log_share(3.0), balanced=True)
    assert plain[-1] > 0.5
    assert abs(balanced[-1]) < 0.05


def test_teacher_label_must_agree_with_household_size():
    import importlib.util

    spec = importlib.util.spec_from_file_location("teacher_ctx", Path(__file__).parents[1] / "scripts" / "teacher_ctx.py")
    teacher_ctx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(teacher_ctx)
    check = teacher_ctx.context_violation

    assert check({"household": {"members": 2}}, ["She lives alone in an officetel."])
    assert check({"household": {"members": 2}}, ["She lives with her husband."]) is None
    assert check({"household": {"members": 1}}, ["Living alone in a villa."]) is None
    assert check({"household": {"members": 3}}, ["He works alone and commutes by subway."]) is None
    assert check({}, ["Living alone in a villa."]) is None


def test_meteor_scores_reordered_activities_between_no_match_and_identity():
    from tripchain.rewards import meteor_reward

    truth = ["home", "leisure", "work", "home"]
    assert meteor_reward(["home", "work", "leisure", "home"], truth) == pytest.approx(0.5)
    assert meteor_reward(truth, truth) == pytest.approx(1 - 0.5 / 4**3)
    assert meteor_reward(["shop"], truth) == 0.0
    # Recall counts nine times precision: an extra activity costs less than a missing one.
    assert meteor_reward(["home", "work", "shop", "home"], ["home", "work", "home"]) > meteor_reward(
        ["home", "work", "home"], ["home", "work", "shop", "home"]
    )


def test_first_departure_reward_compares_the_end_of_the_first_stay():
    from tripchain.rewards import first_departure_reward

    day = lambda dwell: [{"start_time_min": 0, "dwell_time_min": dwell}, {"dwell_time_min": 60}]
    assert first_departure_reward(day(300), day(300), 60) == 1.0
    assert first_departure_reward(day(240), day(300), 60) == pytest.approx(math.exp(-1))
    assert first_departure_reward(day(300)[:1], day(300)[:1], 60) == 1.0
    assert first_departure_reward(day(300)[:1], day(300), 60) == 0.0


def test_only_the_mode_cells_use_gender():
    from tripchain.distribution_reward import DISTANCE_LEVELS, LEVELS, MODE_DISTANCE_LEVELS, cell_keys

    man, woman = ({"occupation": "student", "age": 20, "gender": gender} for gender in ("male", "female"))
    assert cell_keys(man, "work", LEVELS) == cell_keys(woman, "work", LEVELS)
    assert cell_keys(man, None, DISTANCE_LEVELS) == cell_keys(woman, None, DISTANCE_LEVELS)
    assert cell_keys(man, None, MODE_DISTANCE_LEVELS) != cell_keys(woman, None, MODE_DISTANCE_LEVELS)


def test_rare_sequences_share_a_class_and_get_a_reward_when_undergenerated():
    from collections import Counter

    from tripchain.distribution_reward import build_distribution_rewards, sequence_class

    demo = {"occupation": "office_worker", "age": 40, "gender": "male"}
    common = ["home", "work", "home"]
    rare = [["home", "work", middle, "leisure", "home"] for middle in ("shopping", "medical", "eat_out", "other")]
    surveyed = Counter({"home-work-home": 60, **{"-".join(sequence): 5 for sequence in rare}})
    label = lambda sequence: sequence_class(sequence, surveyed, 50)
    assert label(common) == common
    assert len({label(sequence)[0] for sequence in rare}) == 1
    assert label(["home", "leisure", "home"]) != label(["home", "school", "home"])
    # 25% of the survey has a rare work day, the policy writes 5%.
    truth = [(demo, label(common), [])] * 60 + [(demo, label(sequence), []) for sequence in rare] * 5
    branches = [(demo, label(common))] * 95 + [(demo, label(rare[0]))] * 5
    rewards, _ = build_distribution_rewards(branches, [], truth, prior_strength=20.0, score=log_share(3.0), balanced=True)
    assert rewards[-1] > 0 > rewards[0]


def test_calibration_adds_the_remaining_gap_and_keeps_the_reward(monkeypatch):
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts/prepare_policy_updates.py"
    spec = importlib.util.spec_from_file_location("prepare_policy_updates", script)
    ppu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ppu)

    demo = {"occupation": "student", "age": 20, "gender": "male"}

    def row(work):
        output = {"activity_sequence": ["home", "work", "home"] if work else ["home", "leisure", "home"]}
        trace = {"student1": {"input": {"demographics": demo}, "output": output}}
        return {"decision_trace": trace, "rewards": {"components": {}}, "work": work}

    # The survey has 40% work days; the first candidates had 80%.
    def terms(rows, config, targets, counted, population=False):
        kept = [r for r, keep in zip(rows, counted) if keep]
        share = sum(r["work"] for r in kept) / len(kept)
        value = [math.log(0.4 / share) if r["work"] else math.log(0.6 / (1 - share)) for r in rows]
        others = {name: [0.0] * len(rows) for name in ("activity_count", *ppu.STUDENT2_TERMS)}
        return {"sequence": value, **others}

    monkeypatch.setattr(ppu, "distribution_terms", terms)
    config = {"rewards": {"distribution": {"sequence": 1.0, "clip": 3.0}}}

    def reward(*samples, step=1.0):
        rows = [row(i < 8) for i in range(10)]
        ppu.add_distribution_rewards(rows, config, {}, None, [[row(i < n) for i in range(10)] for n in samples], step)
        return rows[0]["rewards"]["components"]["distribution_sequence"]

    first = reward()
    assert first == pytest.approx(math.log(0.5))
    # Round 1 reached the survey share: the reward that got it there is kept.
    assert reward(4) == pytest.approx(first)
    # Still too many work days: pushed harder; too few: pushed less.
    assert reward(6) == pytest.approx(first + math.log(0.4 / 0.6))
    assert reward(2) > first
    assert reward(6, step=0.5) == pytest.approx(first + 0.5 * math.log(0.4 / 0.6))
    # The gaps of two rounds add up.
    assert reward(6, 5) == pytest.approx(first + math.log(0.4 / 0.6) + math.log(0.4 / 0.5))


def test_work_time_is_scored_given_the_arrival():
    from tripchain.distribution_reward import WORK_LENGTH_EDGES, build_departure_rewards

    demo = {"occupation": "self_employed", "age": 40, "gender": "male"}
    bins = len(WORK_LENGTH_EDGES) + 1
    # Late arrivals work short days in the survey; the policy gives them long ones.
    truth = [(demo, "2", "2")] * 40 + [(demo, "5", "0")] * 40
    rollouts = [(demo, "2", "2")] * 40 + [(demo, "5", "2")] * 30 + [(demo, "5", "0")] * 10
    rewards = build_departure_rewards(rollouts, truth, prior_strength=5.0, score=log_share(3.0), balanced=True, bins=bins)
    assert rewards[40] < 0 < rewards[-1]
    # The same work time is fine after an early arrival.
    assert abs(rewards[0]) < 0.2


def test_work_schedule_bin_uses_the_first_arrival_and_the_total_work_time():
    from tripchain.distribution_reward import work_schedule_bin

    day = [("home", 0, 300), ("work", 330, 240), ("eat_out", 580, 50), ("work", 640, 200), ("home", 900, 0)]
    # Arrives at 08:30 (origin 03:00) -> band 2 (8-9); works 7 h 20 min -> band 2 (7-9).
    assert work_schedule_bin(day, 3) == "2_2"
    assert work_schedule_bin([("home", 0, 600), ("work", 660, 180), ("home", 900, 0)], 3) == "5_0"
    assert work_schedule_bin([("home", 0, 600), ("shopping", 660, 60), ("home", 900, 0)], 3) is None


def test_work_schedule_reward_favours_the_schedule_the_policy_lacks():
    from tripchain.distribution_reward import work_schedule_rewards

    demo = {"occupation": "self_employed", "age": 50, "gender": "male"}
    truth = [(demo, "2_2")] * 6 + [(demo, "5_1")] * 4
    rollouts = [(demo, "2_2")] * 9 + [(demo, "5_1")] + [None]
    rewards = work_schedule_rewards(rollouts, truth, prior_strength=1.0, score=log_share(3.0))
    assert rewards[0] < 0 < rewards[9]
    assert rewards[10] == 0.0


def test_population_layer_scores_the_pooled_shares():
    from tripchain.distribution_reward import DEMOGRAPHIC_LAYERS, work_schedule_rewards

    # Twenty cells of ten people; in each the surveyed days are 6 x "2_2" and 4 x "5_1",
    # and the policy has one "5_1" too few.
    truth, rollouts = [], []
    for index in range(20):
        demo = {"occupation": f"job{index}", "age": 30, "gender": "male"}
        truth += [(demo, "2_2")] * 6 + [(demo, "5_1")] * 4
        rollouts += [(demo, "2_2")] * 7 + [(demo, "5_1")] * 3
    rewards = work_schedule_rewards(
        rollouts, truth, prior_strength=20.0, score=log_share(3.0), levels=DEMOGRAPHIC_LAYERS["population"]
    )
    # 200 people in one group: the reward is the log ratio of the pooled shares.
    assert rewards[0] == pytest.approx(math.log(0.6 / 0.7), abs=0.02)
    assert rewards[7] == pytest.approx(math.log(0.4 / 0.3), abs=0.02)


def test_a_scored_only_sample_takes_its_reward_from_the_policy_sample():
    from tripchain.distribution_reward import work_schedule_rewards

    demo = {"occupation": "self_employed", "age": 50, "gender": "male"}
    truth = [(demo, "2_2")] * 6 + [(demo, "5_1")] * 4
    # The policy now generates the surveyed shares; the two old rollouts are only scored.
    current = [(demo, "2_2")] * 60 + [(demo, "5_1")] * 40
    old = [(demo, "2_2"), (demo, "5_1")]
    rewards = work_schedule_rewards(
        current + old, truth, prior_strength=1.0, score=log_share(3.0), counted=[True] * 100 + [False] * 2
    )
    assert abs(rewards[-2]) < 0.05 and abs(rewards[-1]) < 0.05
    # Counted with the old policy's own rollouts (nine to one), the rare schedule was pushed.
    stale = work_schedule_rewards([(demo, "2_2")] * 9 + [(demo, "5_1")], truth, prior_strength=1.0, score=log_share(3.0))
    assert stale[9] > 0.5
    # A scored-only sample changes nobody else's reward.
    alone = work_schedule_rewards(current, truth, prior_strength=1.0, score=log_share(3.0))
    assert rewards[:100] == pytest.approx(alone)


def test_dwell_bins_skip_work_and_the_first_and_last_stay():
    from tripchain.distribution_reward import dwell_bins

    activities = ["home", "work", "eat_out", "home", "shopping", "home"]
    assert dwell_bins(activities, [300, 240, 50, 10, 70, 0]) == (["eat_out", "home", "shopping"], ["2", "0", "3"])
    assert dwell_bins(["home"], [1440]) == ([], [])


def test_activity_start_reward_scores_every_arrival_within_its_activity_type():
    from tripchain.distribution_reward import activity_start_rewards, start_bins

    day = [("home", 0, 300), ("work", 330, 480), ("shopping", 900, 30), ("home", 1000, 0)]
    # Origin 03:00: arrivals at 08:30, 18:00 and 19:40 (band 7 is 18-21); the first stay has no arrival.
    assert start_bins(day, 3) == (["work", "shopping", "home"], ["2", "7", "7"])
    assert start_bins(day[:1], 3) == ([], [])
    demo = {"occupation": "self_employed", "age": 50, "gender": "male"}
    truth = [(demo, ["work"], ["2"])] * 6 + [(demo, ["work"], ["5"])] * 4
    rollouts = [(demo, ["work"], ["2"])] * 9 + [(demo, ["work"], ["5"])] + [(demo, [], [])]
    rewards = activity_start_rewards(rollouts, truth, prior_strength=1.0, score=log_share(3.0))
    assert rewards[0] < 0 < rewards[9]
    assert rewards[10] == 0.0


def test_dwell_bins_with_work_keep_the_work_stays_and_split_the_long_ones():
    from tripchain.distribution_reward import dwell_bins

    activities = ["home", "work", "eat_out", "work", "home"]
    # 8 h -> band 6 (7-9 h), 10 h -> band 7 (9-11 h); without work both stays are left out.
    assert dwell_bins(activities, [300, 480, 50, 600, 0], include_work=True) == (
        ["work", "eat_out", "work"],
        ["6", "2", "7"],
    )
    assert dwell_bins(activities, [300, 480, 50, 600, 0]) == (["eat_out"], ["2"])


def test_activity_dwell_reward_compares_within_the_activity_type():
    from tripchain.distribution_reward import activity_dwell_rewards

    demo = {"occupation": "office_worker", "age": 30, "gender": "female"}
    truth = [(demo, ["shopping", "leisure"], ["2", "4"])] * 5 + [(demo, ["shopping"], ["3"])] * 5
    rollouts = [(demo, ["shopping"], ["2"])] * 9 + [(demo, ["shopping"], ["3"])] + [(demo, [], [])]
    rewards = activity_dwell_rewards(rollouts, truth, prior_strength=1.0, score=log_share(3.0))
    assert rewards[0] < 0 < rewards[9]
    assert rewards[10] == 0.0


def test_extra_candidates_are_accepted_when_they_leave_in_another_half_hour(tmp_path):
    import subprocess
    import sys

    def rows(path, values):
        path.write_text(
            "".join(
                json.dumps(
                    {
                        "person_id": person,
                        "status": "ok",
                        "activity_sequence": ["home", "work", "home"],
                        "location_dwell_by_activity": [{"dwell_time_min": minutes}],
                    }
                )
                + "\n"
                for person, minutes in values
            )
        )

    script = [sys.executable, "scripts/select_extra_candidates.py"]
    rows(tmp_path / "student1.jsonl", [("a", 0), ("b", 0), ("c", 0)])
    rows(tmp_path / "first.jsonl", [("a", 300), ("b", 300), ("c", 300)])
    # a: 05:00 and 05:20 after the origin are one half hour; b: another one; c: the same minute.
    rows(tmp_path / "second.jsonl", [("a", 320), ("b", 330), ("c", 300)])
    subprocess.run(
        [*script, "departures", "--student1", tmp_path / "student1.jsonl", "--student2", tmp_path / "first.jsonl"]
        + [tmp_path / "second.jsonl", "--people", tmp_path / "try_1.jsonl", "--values", tmp_path / "values.json"],
        check=True,
    )
    assert json.loads((tmp_path / "values.json").read_text()) == {"a": "10", "c": "10"}
    rows(tmp_path / "tried.jsonl", [("a", 420), ("c", 310)])
    subprocess.run(
        [*script, "accept", "--kind", "departure", "--tried", tmp_path / "tried.jsonl", "--values"]
        + [tmp_path / "values.json", "--accepted", tmp_path / "accepted.jsonl", "--source", tmp_path / "try_1.jsonl"]
        + ["--people", tmp_path / "try_2.jsonl"],
        check=True,
    )
    accepted = [json.loads(line)["person_id"] for line in (tmp_path / "accepted.jsonl").read_text().splitlines()]
    remaining = [json.loads(line)["person_id"] for line in (tmp_path / "try_2.jsonl").read_text().splitlines()]
    assert (accepted, remaining) == (["a"], ["c"])


def test_weighted_overlap_ranks_a_swapped_day_above_a_missing_activity():
    from tripchain.rewards import weighted_overlap_reward

    target = ["home", "work", "leisure", "home"]
    candidates = [target, ["home", "leisure", "work", "home"], ["home", "work", "home"], ["home", "leisure", "home"]]
    # Work 9 h and leisure 1 h: same > swapped > leisure missing > work missing.
    long_work = [weighted_overlap_reward(c, target, [600, 540, 60, 300]) for c in candidates]
    assert long_work[0] == pytest.approx(1.0)
    assert long_work[0] > long_work[1] > long_work[2] > long_work[3]
    # Missing a short activity no longer scores below the order-only LCS F1.
    from tripchain.rewards import activity_reward

    assert long_work[2] >= activity_reward(candidates[2], target)
    assert long_work[1] == pytest.approx(0.9)
    # Every further misplaced activity takes off the same amount.
    order = ["home", "work", "eat_out", "leisure", "shopping", "home"]
    moved = ["home", "eat_out", "work", "shopping", "leisure", "home"]
    assert weighted_overlap_reward(moved, order, [400, 500, 60, 60, 30, 300]) == pytest.approx(0.8)
    # The weights are this person's dwell: with 30 min of work and 5 h of leisure, missing leisure costs more.
    short_work = [weighted_overlap_reward(c, target, [600, 30, 300, 300]) for c in candidates]
    assert short_work[3] > short_work[2]
    # An activity the target does not have only lowers the score.
    assert weighted_overlap_reward(["home", "work", "shopping", "leisure", "home"], target, [600, 540, 60, 300]) < 1.0
    assert weighted_overlap_reward([], target, [600, 540, 60, 300]) == 0.0


def test_weighted_overlap_matches_the_longest_stay_of_a_repeated_activity():
    from tripchain.rewards import weighted_overlap_reward

    target = ["home", "work", "work", "home"]
    one_work = ["home", "work", "home"]
    # The one predicted work is matched to the 5-hour stay wherever it is, so only the 30-minute stay is missing.
    first_long = weighted_overlap_reward(one_work, target, [300, 300, 30, 400])
    second_long = weighted_overlap_reward(one_work, target, [300, 30, 300, 400])
    assert first_long == pytest.approx(second_long)
    # Missing a 30-minute stay of two costs less than missing half of an equally split day.
    assert first_long > weighted_overlap_reward(one_work, target, [300, 165, 165, 400])
    # A day that repeats an activity, with a longer later stay, still scores 1 against itself.
    repeated = ["home", "work", "eat_out", "work", "home"]
    assert weighted_overlap_reward(repeated, repeated, [360, 140, 35, 280, 475]) == pytest.approx(1.0)


def test_weighted_overlap_does_not_score_an_omission_as_out_of_order():
    from tripchain.rewards import weighted_overlap_reward

    target, dwell = ["home", "escort_care", "work", "escort_care", "home"], [420, 5, 480, 10, 0]

    def score(*day):
        return weighted_overlap_reward(["home", *day, "home"], target, dwell)

    # The remaining care stop is paired with the one on its side of work.
    assert score("escort_care", "work") > 0.9 and score("work", "escort_care") > 0.9
    assert min(score("escort_care", "work"), score("work", "escort_care")) > score("work")
    # Both stops there, one on the wrong side of work: out of order.
    assert score("escort_care", "escort_care", "work") == pytest.approx(0.9)
    # A degenerate day is scored without trying every pairing.
    assert 0.0 <= weighted_overlap_reward(["home", "work"] * 40, ["work", "home"] * 20, [30] * 40) <= 1.0


def test_depart_format_gives_back_the_dwells_and_rejects_misplaced_times():
    from tripchain.stay_times import check_times, clock_minutes, to_depart, with_dwell

    dwell = [{"location": "h", "dwell_time_min": 270}, {"location": "w", "dwell_time_min": 540}, {"location": "h", "dwell_time_min": 300}]
    depart = to_depart(dwell)
    # The day starts at 03:00: leaving home after 270 minutes is 07:30; the last stay has no time.
    assert depart == [{"location": "h", "depart": "07:30"}, {"location": "w", "dwell_time_min": 540}, {"location": "h"}]
    check_times(depart, "depart")
    assert [item.get("dwell_time_min") for item in with_dwell(depart)] == [270, 540, None]
    # A clock time before the origin is on the next calendar day.
    assert clock_minutes("01:30") == 1350
    # One stay has no time; a day of one stay in the dwell format passes unchanged.
    assert to_depart([{"location": "h", "dwell_time_min": 1440}]) == [{"location": "h"}]
    assert with_dwell(dwell) == dwell
    for bad in (
        [{"depart": "07:30"}, {"depart": "18:00"}, {}],
        [{"dwell_time_min": 270}, {"dwell_time_min": 540}, {}],
        [{"depart": "7:30"}, {"dwell_time_min": 540}, {}],
        [{"depart": "07:30"}, {"dwell_time_min": 540}, {"dwell_time_min": 300}],
    ):
        with pytest.raises(ValueError):
            check_times(bad, "depart")


def test_student2_validator_follows_the_time_format():
    from tripchain.inference import validate_student2

    location = {"scope": "seoul", "administrative_dong_name": "a", "gu": "b"}
    value = {
        "reasoning2": "r",
        "location_dwell_by_activity": [
            {"activity_index": 0, "location": location, "depart": "07:30"},
            {"activity_index": 1, "location": location, "dwell_time_min": 540},
            {"activity_index": 2, "location": location},
        ],
        "trip_modes": ["subway", "subway"],
    }
    validate_student2(value, ["home", "work", "home"], time_format="depart")
    with pytest.raises(ValueError):
        validate_student2(value, ["home", "work", "home"])


def test_depart_format_schedules_the_same_day_as_its_dwells():
    stays = [{"dwell_time_min": 270}, {"dwell_time_min": 540}, {"dwell_time_min": 300}]
    config = optimizer_config(["walk"])
    config["scheduling"].update({"final_home_residual": True, "day_origin_hour": 3})
    layers = [[poi("h")], [poi("w")], [poi("h")]]
    days = []
    for spatial in (stays, [{"depart": "07:30"}, {"dwell_time_min": 540}, {}]):
        record = {
            "person_id": "p1",
            "demographics": {"can_drive": "no"},
            "activity_sequence": ["home", "work", "home"],
            "location_dwell_by_activity": spatial,
            "mode_preference": [{"rank": 1, "mode": "walk", "count": 2}],
        }
        selected, _ = optimize_chain(record, layers, FakeClient(), config)
        days.append([(a["start_min"], a["end_min"]) for a in selected["activities"]])
    assert days[0] == days[1]
    assert days[1][0] == (0, 270)


def test_generated_departure_reads_the_departure_time():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from prepare_policy_updates import generated_departure

    def row(spatial):
        return {
            "decision_trace": {
                "student1": {"input": {"demographics": {}}, "output": {"activity_sequence": ["home", "work", "home"]}},
                "environment": {"policy_output": {"activity_sequence": ["home", "work", "home"], "location_dwell_by_activity": spatial}},
            }
        }

    # 07:30 is 270 minutes after the 03:00 origin: hour bin 4, as a first dwell of 270 minutes.
    assert generated_departure(row([{"depart": "07:30"}, {"dwell_time_min": 540}, {}]), 3)[2] == "4"
    assert generated_departure(row([{"dwell_time_min": 270}, {"dwell_time_min": 540}, {"dwell_time_min": 300}]), 3)[2] == "4"


def test_a_day_may_start_away_from_home_and_a_home_day_needs_no_time():
    class Grounder:
        def sample_layers(self, record):
            return [[poi(activity)] for activity in record["activity_sequence"]], []

    environment = TripChainEnvironment.__new__(TripChainEnvironment)
    environment.config = optimizer_config(["walk"])
    environment.config["scheduling"].update({"final_home_residual": True, "day_origin_hour": 3})
    environment.grounder = Grounder()
    environment.client = FakeClient()
    place = {"scope": "seoul", "administrative_dong_name": "Sajik-dong", "gu": "Jongno-gu"}

    def day(sequence, spatial):
        return environment.evaluate(
            {
                "person_id": "p",
                "demographics": {"can_drive": "no"},
                "activity_sequence": sequence,
                "location_dwell_by_activity": [{"activity_index": i, "location": place, **item} for i, item in enumerate(spatial)],
                "trip_modes": ["walk"] * (len(sequence) - 1),
            }
        )

    # A night shift: the day starts at work at 03:00 and leaves it at 08:00.
    night = day(["work", "home"], [{"depart": "08:00"}, {}])
    assert night["feasible"] is True
    assert night["final_trip_chain"]["activities"][0]["end_min"] == 300
    home = day(["home"], [{}])
    assert home["feasible"] is True and home["final_trip_chain"]["day_end_min"] == 1440


def test_student2_spans_cover_each_variable_value():
    from tripchain.token_credit import compact, student2_spans

    place = {"scope": "seoul", "administrative_dong_name": "Sajik-dong", "gu": "Jongno-gu"}
    answer = {
        "reasoning2": "leaves at 07:30",
        "location_dwell_by_activity": [
            {"activity_index": 0, "location": place, "depart": "07:30"},
            {"activity_index": 1, "location": place, "dwell_time_min": 540},
            {"activity_index": 2, "location": place},
        ],
        "trip_modes": ["subway", "walk"],
    }
    text = compact(answer)
    spans = student2_spans(answer)
    pick = lambda name: [text[start:end] for start, end in spans[name]]
    assert pick("depart") == ['"07:30"']
    assert pick("dwell") == ["540"]
    assert pick("location") == [compact(place)] * 3
    assert pick("mode") == ['"subway"', '"walk"']
    # In the dwell format the first dwell is the departure.
    old = {**answer, "location_dwell_by_activity": [{"activity_index": 0, "location": place, "dwell_time_min": 270}]}
    assert [compact(old)[a:b] for a, b in student2_spans(old)["depart"]] == ["270"]


def test_share_ratio_is_zero_for_a_right_share_and_averages_zero_over_the_policy():
    score = share_ratio(5.0)
    assert score(0.38, 0.38) == 0.0
    assert score(0.1, 0.2) == pytest.approx(-0.5)
    assert score(0.3, 0.01) == 4.0
    surveyed, generated = (0.5, 0.3, 0.2), (0.3, 0.5, 0.2)
    assert sum(q * score(p, q) for p, q in zip(surveyed, generated)) == pytest.approx(0.0)
    # The log form averages below 0, so centering it would reward the third value, whose share is right.
    assert sum(q * log_share(3.0)(p, q) for p, q in zip(surveyed, generated)) < 0


def _group_people(days):
    """(demographics, surveyed days) of office workers in one dong; day: [(activity, dong, dwell)], modes."""
    people, targets = {}, {}
    for index, (stays, modes) in enumerate(days):
        person = str(index)
        people[person] = {
            "occupation": "office_worker",
            "age": 40,
            "gender": "male",
            "residence": {"sigungu": "Mapo-gu", "administrative_dong_name": "Hapjeong-dong"},
        }
        targets[person] = {
            "person_id": person,
            "activity_sequence": [activity for activity, _, _ in stays],
            "activities": [
                {
                    "activity_type": activity,
                    "dwell_time_min": dwell,
                    "location": {"sido": "Seoul", "gu": "Mapo-gu", "administrative_dong_name": dong},
                }
                for activity, dong, dwell in stays
            ],
            "trip_modes": modes,
        }
    return people, targets


def test_group_average_leaves_only_what_fits_the_person_better_than_the_group():
    from tripchain.group_average import GroupAverage

    def shop(dong):
        return [("home", "Hapjeong-dong", 600), ("shopping", dong, 30), ("home", "Hapjeong-dong", 700)]

    # 30 people shop in the home dong on foot, 10 in another dong by bus.
    days = [(shop("Hapjeong-dong"), ["walk", "walk"])] * 30 + [(shop("Seogyo-dong"), ["bus", "bus"])] * 10
    people, targets = _group_people(days)
    group = GroupAverage(people, targets)
    place = lambda dong: {"scope": "seoul", "gu": "Mapo-gu", "administrative_dong_name": dong}

    # The person's own day is left out: person 0 has 29 of 39 others in the home dong.
    assert group.location("0", "shopping", place("Hapjeong-dong")) == pytest.approx((29 + 0.5 * 10) / 39)
    assert group.location("39", "shopping", place("Hapjeong-dong")) == pytest.approx((30 + 0.5 * 9) / 39)
    # Everybody has the same sequence, so giving it says nothing about the person.
    assert group.activity("0", ["home", "shopping", "home"]) == pytest.approx(1.0)
    assert group.mode("0", "shopping", "walk") > 0.6 > 0.4 > group.mode("0", "shopping", "bus")

    config = {
        "rewards": {
            "weights": {"activity": 1.0, "location": 1.0, "dwell": 0.0, "trip_mode": 0.5, "feasibility": 1.5},
            "activity_metric": "weighted_overlap",
            "matched_denominator": True,
            "location_excludes_home": True,
            "dwell_tolerance_min": 120,
            "future_discount": 0.95,
            "feasibility": {
                "bonus": 1.0,
                "time_per_minute": 0.01,
                "route_per_leg": 0.5,
                "mode_per_violation": 0.5,
                "activity_per_violation": 0.5,
            },
        }
    }

    def components(person, dong, mode):
        policy = {
            "activity_sequence": ["home", "shopping", "home"],
            "location_dwell_by_activity": [
                {"location": place("Hapjeong-dong"), "dwell_time_min": 600},
                {"location": place(dong), "dwell_time_min": 30},
                {"location": place("Hapjeong-dong")},
            ],
            "trip_modes": [mode, mode],
        }
        environment = {"status": "ok", "feasible": True, "violations": {}}
        return score_rollout(policy, targets[person], environment, config, group)["components"]

    # Always naming the home dong gains nothing over the whole group.
    always_home = [components(person, "Hapjeong-dong", "walk")["location"] for person in targets]
    assert sum(always_home) / len(always_home) == pytest.approx(0.0, abs=1e-9)
    # The rarer place and mode score higher where they are the person's own.
    typical, special = components("0", "Hapjeong-dong", "walk"), components("39", "Seogyo-dong", "bus")
    assert special["location"] > typical["location"] > 0
    assert special["trip_mode"] > typical["trip_mode"] > 0
    assert components("39", "Hapjeong-dong", "walk")["location"] < 0


def test_a_home_only_day_gets_no_free_location_or_mode_points():
    from tripchain.rewards import location_reward, trip_mode_reward

    home = [{"location": {"scope": "seoul", "gu": "Mapo-gu", "administrative_dong_name": "Hapjeong-dong"}}]
    assert location_reward(["home"], ["home"], home, home, True, True) == 1.0
    assert location_reward(["home"], ["home"], home, home, True, True, lambda *_: 0.5) == 0.0
    assert trip_mode_reward(["home"], ["home"], [], [], True) == 1.0
    assert trip_mode_reward(["home"], ["home"], [], [], True, lambda *_: 0.5) == 0.0


def test_ratio_terms_are_not_centered_and_never_surveyed_sequences_score_zero(monkeypatch):
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts/prepare_policy_updates.py"
    spec = importlib.util.spec_from_file_location("prepare_policy_updates", script)
    ppu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ppu)

    sequences = [["home", "work", "home"], ["home", "leisure", "home"], ["home", "other", "home"]]
    demo = {"occupation": "student", "age": 20, "gender": "male"}
    rows = [
        {
            "decision_trace": {"student1": {"input": {"demographics": demo}, "output": {"activity_sequence": seq}}},
            "rewards": {"components": {}},
        }
        for seq in sequences
    ]
    targets = {"1": {"activity_sequence": sequences[0]}, "2": {"activity_sequence": sequences[1]}}
    monkeypatch.setattr(
        ppu,
        "distribution_terms",
        lambda *_, **__: {"sequence": [0.4, 0.2, 3.0], "activity_count": [0.0] * 3}
        | {name: [0.5] * 3 for name in ppu.STUDENT2_TERMS},
    )
    settings = {"form": "ratio", "ratio_cap": 5.0, "sequence": 1.0, "trip_mode": 2.0, "sequence_min_count": 50}
    ppu.add_distribution_rewards(rows, {"rewards": {"distribution": settings}}, targets)
    assert [row["rewards"]["distribution_returns"]["student1"] for row in rows] == [0.4, 0.2, 0.0]
    assert [row["rewards"]["distribution_parts"]["mode"] for row in rows] == [1.0] * 3
    with pytest.raises(SystemExit):
        ppu.add_distribution_rewards(rows, {"rewards": {"distribution": settings}}, targets, policy_sample=rows)
