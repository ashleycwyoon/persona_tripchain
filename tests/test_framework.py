from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tripchain.distribution_reward import (
    ACTIVITY_LEVELS,
    LEVELS,
    MODE_LEVELS,
    SCHEDULE_LEVELS,
    share_ratio,
    share_rewards,
)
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


REWARDS = {
    "rewards": {
        "weights": {"activity": 1.0, "location": 1.0, "trip_mode": 0.5},
        "long_walk": {"max_minutes": 90, "penalty": 0.5},
    }
}


def load_prepare_policy_updates():
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts/prepare_policy_updates.py"
    spec = importlib.util.spec_from_file_location("prepare_policy_updates", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_rollout_trace_keeps_exact_student2_prompt_for_policy_update():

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
    rows = []
    for rollout_id, reasoning in (("a", "r2"), ("b", "other")):
        row = run_rollout(
            student1,
            {**student2, "reasoning2": reasoning},
            {"activity_sequence": ["home"], "activities": [{"dwell_time_min": 1440}]},
            FixedEnvironment(),
            REWARDS,
            rollout_id,
        )
        rows.append(row)
    assert rows[0]["decision_trace"]["student2"]["input"] == student2_input
    assert rows[0]["decision_trace"]["student1"]["input"] == {"demographics": demographics}

    ppu = load_prepare_policy_updates()
    for row in rows:
        row["rewards"]["distribution_parts"] = dict.fromkeys(("depart", "dwell", "location", "mode"), 0.0)
    records = lambda: list(ppu.student2_records({"p": {"branch": rows}}, REWARDS["rewards"], 2))
    assert json.loads(records()[0]["messages"][0]["content"]) == student2_input

    rows[0]["decision_trace"]["student2"]["input"] = None
    with pytest.raises(ValueError, match="no stored prompt input"):
        records()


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


def test_pooled_advantages_keep_between_group_magnitudes():
    module = load_prepare_policy_updates()
    advantages = lambda groups: module.pooled_advantages(groups, [[0.0] * len(group) for group in groups])[0]
    clear, tie, three = advantages([[0.0, 4.0], [1.0, 1.1], [0.0, 1.0, 2.0]])
    # Centered within each group, so every group sums to zero.
    assert sum(clear) == pytest.approx(0.0) and sum(three) == pytest.approx(0.0)
    # A per-group z-score would give the near-tie group +/-1 like the clear one.
    assert abs(tie[0]) < 0.05 * abs(clear[0])
    flat = clear + tie + three
    assert math.sqrt(sum(value * value for value in flat) / len(flat)) == pytest.approx(1.0)
    # All-equal returns: zero std falls back to 1.0 instead of dividing by zero.
    assert advantages([[2.0, 2.0], [5.0, 5.0]]) == [[0.0, 0.0], [0.0, 0.0]]
    # A distribution reward is added as it is: it can favour both answers of a group.
    both, _ = module.pooled_advantages([[1.0, 1.0]], [[0.5, 0.5]])
    assert both == [[1.0, 1.0]]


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
        config = {"inference": {"output_order": name}, **REWARDS}
        target = {"activity_sequence": ["home"], "activities": [{"dwell_time_min": 1440}]}
        trace = run_rollout(student1, student2, target, FixedEnvironment(), config)["decision_trace"]
        assert tuple(trace["student1"]["output"]) == order1
        assert tuple(trace["student2"]["output"]) == order2


def test_outside_seoul_activity_is_set_aside_like_tripchain_1015():
    from tripchain.rewards import can_be_carried_out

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
    assert can_be_carried_out(outside) is None
    home_outside = environment.evaluate(record("external", "seoul"))
    assert home_outside["feasible"] is False and "HOME_OUTSIDE_SEOUL" in home_outside["failure_reason"]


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


def test_a_bicycle_can_be_taken_away_from_home():
    layers = [[poi("h")], [poi("w")], [poi("h")]]
    config = optimizer_config(["walk", "bike", "bus", "subway", "car"])
    config["optimization"].update(fallback_fastest=True)
    selected, _ = optimize_chain(trip_mode_record(["bus", "bicycle"]), layers, FakeClient(), config)
    assert [(edge["mode"], edge["mode_fallback"]) for edge in selected["edges"]] == [("bus", False), ("bicycle", False)]

    # It does not replace another mode for a person who rides none that day.
    class NoCar(FakeClient):
        def routes(self, origin, destination, mode, departure_min):
            return [] if mode in ("car", "subway") else super().routes(origin, destination, mode, departure_min)

    selected, _ = optimize_chain(trip_mode_record(["bus", "subway"]), layers, NoCar(), config)
    assert selected["edges"][1]["mode"] == "bus"


def test_work_in_one_dong_is_one_building_except_for_two_stays_in_a_row():
    import pandas as pd

    from tripchain.poi import POIGrounder

    grounder = POIGrounder.__new__(POIGrounder)
    rows = [
        {"poi_id": f"{dong}{i}", "longitude": 127.0, "latitude": 37.5, "administrative_dong_code": dong, "office": "yes"}
        for dong in ("111", "112")
        for i in range(20)
    ]
    frame = pd.DataFrame(rows)
    grounder.by_dong = {dong: group.reset_index(drop=True) for dong, group in frame.groupby("administrative_dong_code")}
    anything = {"osm": {"office": ["*"]}}
    grounder.mapping = {"home": anything, "work": anything, "eat_out": anything}
    grounder.lookup = {("a", "g"): "111", ("b", "g"): "112"}
    grounder.config = {"master_pool_size": 20, "active_pool_size": 5, "seed": 1, "min_official_match_confidence": 0.8}

    def pools(*stays):
        record = {
            "person_id": "p",
            "activity_sequence": [kind for kind, _ in stays],
            "location_dwell_by_activity": [
                {"location": {"administrative_dong_name": dong, "gu": "g"}} for _, dong in stays
            ],
        }
        return [[place["poi_id"] for place in layer] for layer in grounder.sample_layers(record)[0]]

    _, work, lunch, back, _ = pools(("home", "a"), ("work", "b"), ("eat_out", "b"), ("work", "b"), ("home", "a"))
    assert len(work) == 1 and work == back
    assert len(lunch) == 5
    # The next workplace in a row is another building; after lunch the first one again.
    _, first, second, _, last = pools(("home", "a"), ("work", "b"), ("work", "b"), ("eat_out", "b"), ("work", "b"))
    assert first == last and len(first) == 1 and first[0] not in second
    # Another dong is another workplace, and a place visited once keeps its candidates.
    _, here, there = pools(("home", "a"), ("work", "a"), ("work", "b"))
    assert len(here) == len(there) == 5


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


def test_teacher_texts_must_not_give_the_answers_away():
    from tripchain import teacher

    facts = {"age": 44, "gender": "male", "occupation": "office_worker", "household": {"members": 3}}
    place = lambda dong, gu: {"sido": "Seoul", "administrative_dong_name": dong, "gu": gu}
    day = {
        "activities": [
            {"activity_type": "home", "location": place("Hapjeong-dong", "Mapo-gu"), "start_time_min": 0, "dwell_time_min": 300},
            {"activity_type": "work", "location": place("Yeoksam 1-dong", "Gangnam-gu"), "start_time_min": 340, "dwell_time_min": 540},
        ],
        "trip_modes": ["subway"],
    }

    def bad(name, text, demographics=facts):
        return bool(teacher.text_problems(name, text, demographics, day))

    # Call 1 has not seen the places, times and modes, and must not invent them.
    for text in ("He works in Gangnam-gu.", "He walks a lot.", "A long commute tires him.", "He works nine hours.", "He is up at 6 AM."):
        assert bad("persona", text) and bad("reasoning1", text)
    assert not bad("persona", "He is driven and worries about his daughter.")
    # Call 2 may speak of the modes of the day, but not of others, nor write the answer down.
    assert not bad("reasoning2", "The subway spares him the traffic on the way to another district.")
    for text in ("He drives to work.", "He goes to Yeoksam 1-dong.", "He leaves at 08:00.", "He stays 540 minutes."):
        assert bad("reasoning2", text)
    # A known household must not be contradicted; an unanswered one may be anything.
    assert bad("family_persona", "He lives alone.")
    assert not bad("family_persona", "He lives alone.", {"age": 44})
    # The first prompt shows neither places nor modes, the second both.
    first = teacher.call1_prompt(facts, ["home", "work"])
    assert "Gangnam" not in first and "subway" not in first
    labels = dict.fromkeys(teacher.PERSONA_TEXTS, "x") | {"hobbies_and_interests_list": ["y"], "reasoning1": "z"}
    second = teacher.call2_prompt(facts, labels, day)
    assert "by subway to work in Yeoksam 1-dong, Gangnam-gu" in second and "leaves at 08:00" in second
    assert teacher.drop_sentences({"persona": "He is calm. He walks a lot."}, facts, day) == {"persona": "He is calm."}


def test_weighted_overlap_ranks_a_swapped_day_above_a_missing_activity():
    from tripchain.rewards import weighted_overlap_reward

    target = ["home", "work", "leisure", "home"]
    candidates = [target, ["home", "leisure", "work", "home"], ["home", "work", "home"], ["home", "leisure", "home"]]
    # Work 9 h and leisure 1 h: same > swapped > leisure missing > work missing.
    long_work = [weighted_overlap_reward(c, target, [600, 540, 60, 300]) for c in candidates]
    assert long_work[0] == pytest.approx(1.0)
    assert long_work[0] > long_work[1] > long_work[2] > long_work[3]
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
        return score_rollout(policy, targets[person], environment, REWARDS, group)["components"]

    # Always naming the home dong gains nothing over the whole group.
    always_home = [components(person, "Hapjeong-dong", "walk")["location"] for person in targets]
    assert sum(always_home) / len(always_home) == pytest.approx(0.0, abs=1e-9)
    # The rarer place and mode score higher where they are the person's own.
    typical, special = components("0", "Hapjeong-dong", "walk"), components("39", "Seogyo-dong", "bus")
    assert special["location"] > typical["location"] > 0
    assert special["trip_mode"] > typical["trip_mode"] > 0
    assert components("39", "Hapjeong-dong", "walk")["location"] < 0


def test_location_and_mode_score_the_matched_activities_only_and_leave_home_out():
    from tripchain.rewards import location_reward, trip_mode_reward

    def location(sequence, dongs, target=("home", "work", "home"), target_dongs=("h", "w", "h")):
        stay = lambda dong: {"location": {"scope": "seoul", "administrative_dong_name": dong, "gu": "A-gu"}}
        return location_reward(list(sequence), list(target), [stay(d) for d in dongs], [stay(d) for d in target_dongs])

    assert location(["home", "work", "home"], ["h", "w", "h"]) == 1.0
    assert location(["home", "work", "home"], ["h", "x", "h"]) == 0.5
    # An activity the person did not have is counted by the activity reward, not here.
    assert location(["home", "shopping", "work", "home"], ["h", "x", "w", "h"]) == 1.0
    # Only the homes match, or nobody leaves home: nothing to score.
    assert location(["home", "leisure", "home"], ["h", "w", "h"]) == 0.0
    assert location(["home"], ["h"], ["home"], ["h"]) == 0.0

    day = ["home", "work", "home"]
    assert trip_mode_reward(day, day, ["subway", "bus"], ["subway", "walk"]) == 0.5
    # Trips are matched through the activity they arrive at.
    assert trip_mode_reward(day, ["home", "shopping", "work", "home"], ["bus", "bus"], ["walk", "bus", "bus"]) == 1.0
    assert trip_mode_reward(["home"], ["home"], [], []) == 0.0


def test_each_student_is_scored_on_what_it_decides_and_an_impossible_day_fails():
    def rewards(fallbacks=0, **environment):
        environment = {"status": "ok", "feasible": True, "violations": {"mode_count": fallbacks}, **environment}
        sequence = ["home", "work", "home"]
        target = {"activity_sequence": sequence, "activities": [{"dwell_time_min": 400}] * 3, "trip_modes": ["bus", "bus"]}
        policy = {"activity_sequence": sequence, "trip_modes": ["bus", "walk"]}
        return score_rollout(policy, target, environment, REWARDS)

    for result in (rewards(), rewards(1), rewards(feasible=False)):
        assert result["returns"] == pytest.approx({"student1": 1.0, "student2": 0.5 * 0.5})
    assert rewards()["can_be_carried_out"] is True
    # Driving where the car is not, and a day without a schedule.
    assert rewards(1)["can_be_carried_out"] is False
    assert rewards(feasible=False)["can_be_carried_out"] is False
    # Nothing to judge outside Seoul, nor in a home dong without a home in the building catalog.
    assert rewards(status="outside_poi_coverage", feasible=None)["can_be_carried_out"] is None
    assert rewards(feasible=False, failure_reason="ValueError:NO_HOME_POI:1")["can_be_carried_out"] is None


def test_a_very_long_walk_is_possible_but_costs_mode_points():
    def day(minutes):
        trips = [{"traveler_mode": "walk", "travel_time_min": minutes}, {"traveler_mode": "bus", "travel_time_min": 200}]
        environment = {"status": "ok", "feasible": True, "violations": {}, "final_trip_chain": {"trips": trips}}
        sequence = ["home", "work", "home"]
        target = {"activity_sequence": sequence, "activities": [{"dwell_time_min": 400}] * 3, "trip_modes": ["walk", "bus"]}
        policy = {"activity_sequence": sequence, "trip_modes": ["walk", "bus"]}
        return score_rollout(policy, target, environment, REWARDS)

    assert day(90)["components"]["trip_mode"] == 1.0
    assert day(91)["components"]["trip_mode"] == 0.5
    assert day(91)["can_be_carried_out"] is True


def test_share_ratio_is_zero_for_a_right_share_and_averages_zero_over_the_policy():
    assert share_ratio(0.38, 0.38, 5.0) == 0.0
    assert share_ratio(0.1, 0.2, 5.0) == pytest.approx(-0.5)
    assert share_ratio(0.3, 0.01, 5.0) == 4.0
    surveyed, generated = (0.5, 0.3, 0.2), (0.3, 0.5, 0.2)
    assert sum(q * share_ratio(p, q, 5.0) for p, q in zip(surveyed, generated)) == pytest.approx(0.0)


WORKER = {"occupation": "office_worker", "age": 40, "gender": "female"}


def one_each(values, **extra):
    """One generated answer per value, each with that single item."""
    return [[({**WORKER, **extra}, value)] for value in values]


def test_share_rewards_penalize_what_is_generated_too_often():
    truth = [(WORKER, "a")] * 5 + [(WORKER, "b")] * 5
    rewards = share_rewards(one_each("a" * 9 + "b"), truth, LEVELS, 1.0, 5.0)
    assert rewards[0] < 0 < rewards[-1]
    # An answer without items has nothing to score.
    assert share_rewards([[], *one_each("ab")], truth, LEVELS, 1.0, 5.0)[0] == 0.0


def test_share_rewards_leave_the_sample_out_of_its_own_share():
    # The value is rarer than in the survey as a whole but the only one of its cell: counted in
    # its own Q it would look too common there.
    other = {**WORKER, "age": 70}
    truth = [(WORKER, "a")] * 70 + [(WORKER, "b")] * 30 + [(other, "a")] * 7 + [(other, "b")] * 3
    samples = one_each("a" * 90 + "b" * 10) + [[(other, "b")]]
    assert share_rewards(samples, truth, LEVELS, 1.0, 5.0)[-1] > 0


def test_share_rewards_smooth_a_larger_sample_by_the_same_number_of_people():
    # Two generated answers per person; one is a value the survey does not have.
    truth = [(WORKER, "a")] * 50
    rewards = share_rewards(one_each("a" * 99 + "b"), truth, LEVELS, 20.0, 5.0)
    assert abs(rewards[-1]) < 0.05


def test_trip_rewards_compare_within_the_distance_band_and_the_purpose():
    at = lambda **extra: {**WORKER, **extra}
    near, far = at(distance_band="<3km"), at(distance_band="10km+")
    truth = [(near, "walk"), (far, "subway")] * 10
    # Half of the short trips go by subway: those are the wrong ones, not the long ones.
    good, bad = [(near, "walk"), (far, "subway")], [(near, "subway"), (far, "subway")]
    rewards = share_rewards([good, bad] * 10, truth, MODE_LEVELS, 1.0, 5.0)
    assert rewards[0] > 0 > rewards[1]

    work, shop = at(purpose="work"), at(purpose="shopping")
    truth = [(work, "<3km")] * 8 + [(work, "10km+")] * 2 + [(shop, "10km+")] * 10
    samples = [[(work, "<3km")], [(work, "10km+")]] * 5 + [[(shop, "10km+")]] * 10
    rewards = share_rewards(samples, truth, ACTIVITY_LEVELS, 1.0, 5.0)
    assert rewards[0] > 0 > rewards[1]
    # Far shopping trips are judged by shopping trips.
    assert rewards[-1] > rewards[1]


def test_work_time_is_scored_given_the_arrival():
    early, late = {**WORKER, "purpose": "2"}, {**WORKER, "purpose": "5"}
    # Late arrivals work short days in the survey; the policy gives them long ones.
    truth = [(early, "2")] * 40 + [(late, "0")] * 40
    samples = [[(early, "2")]] * 40 + [[(late, "2")]] * 30 + [[(late, "0")]] * 10
    rewards = share_rewards(samples, truth, SCHEDULE_LEVELS, 5.0, 5.0)
    assert rewards[40] < 0 < rewards[-1]
    # The same work time is fine after an early arrival.
    assert abs(rewards[0]) < 0.2


def test_only_the_mode_cells_use_gender():
    from tripchain.distribution_reward import cell_keys

    man, woman = ({"occupation": "student", "age": 20, "gender": gender} for gender in ("male", "female"))
    for levels in (LEVELS, ACTIVITY_LEVELS, SCHEDULE_LEVELS):
        assert cell_keys(man, levels) == cell_keys(woman, levels)
    assert cell_keys(man, MODE_LEVELS) != cell_keys(woman, MODE_LEVELS)


def test_rare_sequences_share_a_class_and_get_a_reward_when_undergenerated():
    from collections import Counter

    from tripchain.distribution_reward import sequence_class

    common = ["home", "work", "home"]
    rare = [["home", "work", middle, "leisure", "home"] for middle in ("shopping", "medical", "eat_out", "other")]
    surveyed = Counter({"home-work-home": 60, **{"-".join(sequence): 5 for sequence in rare}})
    label = lambda sequence: sequence_class(sequence, surveyed, 50)
    assert label(common) == "home-work-home"
    assert len({label(sequence) for sequence in rare}) == 1
    assert label(["home", "leisure", "home"]) != label(["home", "school", "home"])
    # 25% of the survey has a rare work day, the policy writes 5%.
    truth = [(WORKER, label(common))] * 60 + [(WORKER, label(sequence)) for sequence in rare] * 5
    rewards = share_rewards(one_each([label(common)] * 95 + [label(rare[0])] * 5), truth, LEVELS, 20.0, 5.0)
    assert rewards[-1] > 0 > rewards[0]


def test_work_bands_use_the_first_arrival_and_the_total_work_time():
    from tripchain.distribution_reward import work_bands

    day = [("home", 0, 300), ("work", 330, 240), ("eat_out", 580, 50), ("work", 640, 200), ("home", 900, 0)]
    # Arrives at 08:30 (origin 03:00) -> band 2 (8-9); works 7 h 20 min -> band 2 (7-9).
    assert work_bands(day, 3) == ("2", "2")
    assert work_bands([("home", 0, 600), ("work", 660, 180), ("home", 900, 0)], 3) == ("5", "0")
    assert work_bands([("home", 0, 600), ("shopping", 660, 60), ("home", 900, 0)], 3) is None


def test_dwell_bands_skip_work_and_the_first_and_last_stay():
    from tripchain.distribution_reward import dwell_bands

    activities = ["home", "work", "eat_out", "home", "shopping", "home"]
    assert dwell_bands(activities, [300, 240, 50, 10, 70, 0]) == [("eat_out", "2"), ("home", "0"), ("shopping", "3")]
    assert dwell_bands(["home"], [1440]) == []


def test_generated_items_read_each_term_from_the_answer_and_the_schedule():
    ppu = load_prepare_policy_updates()

    def items(spatial, chain=()):
        sequence = ["home", "work", "home"]
        policy = {"activity_sequence": sequence, "location_dwell_by_activity": spatial, "trip_modes": ["bus", "walk"]}
        trace = {
            "student1": {"input": {"demographics": WORKER}, "output": {"activity_sequence": sequence}},
            "environment": {"policy_output": policy, "final_trip_chain": {"activities": list(chain)}},
        }
        found = ppu.generated_items({"decision_trace": trace}, ["3-10km", "<3km"], 3)
        return {name: [(demo.get("purpose"), value) for demo, value in values] for name, values in found.items()}

    # 07:30 is 270 minutes after the 03:00 origin: hour bin 4, as a first dwell of 270 minutes.
    depart = items([{"depart": "07:30"}, {"dwell_time_min": 540}, {}])
    assert depart["first_departure"] == [("work", "4")]
    assert items([{"dwell_time_min": 270}, {"dwell_time_min": 540}, {"dwell_time_min": 300}]) == depart
    assert depart["trip_distance"] == [("work", "3-10km"), ("home", "<3km")]
    assert [value for _, value in depart["trip_mode"]] == ["bus", "walk"]
    # Work comes from the realized schedule only.
    assert depart["work_arrival"] == depart["work_hours"] == []
    chain = [
        {"activity_type": "home", "start_min": 0, "end_min": 270},
        {"activity_type": "work", "start_min": 330, "end_min": 870},
        {"activity_type": "home", "start_min": 900, "end_min": 1440},
    ]
    realized = items([{"depart": "07:30"}, {"dwell_time_min": 540}, {}], chain)
    assert (realized["work_arrival"], realized["work_hours"]) == ([("work", "2")], [("2", "3")])


def test_a_never_surveyed_sequence_scores_zero(monkeypatch):
    ppu = load_prepare_policy_updates()
    from tripchain import trip_distance

    class Distance:
        @classmethod
        def from_config(cls, config):
            return cls()

        def day_bands(self, activities):
            return []

    monkeypatch.setattr(trip_distance, "TripDistance", Distance)
    sequences = {"1": ["home", "work", "home"], "2": ["home", "leisure", "home"], "3": ["home", "other", "home"]}
    monkeypatch.setattr(ppu, "demographics_by_person", lambda config: dict.fromkeys(sequences, WORKER))
    rows = [
        {
            "person_id": person,
            "decision_trace": {
                "student1": {"input": {"demographics": WORKER}, "output": {"activity_sequence": sequence}},
                "environment": {"policy_output": {"activity_sequence": sequence}},
            },
        }
        for person, sequence in sequences.items()
    ]
    targets = {person: {"activity_sequence": sequences["1"]} for person in "12"} | {
        "3": {"activity_sequence": sequences["2"]}
    }
    settings = {"ratio_cap": 5.0, "prior_strength": 1.0, "trip_prior_strength": 1.0, "sequence_min_count": 1}
    config = {"rewards": {"distribution": settings}, "scheduling": {"day_origin_hour": 3}}
    work, _, unseen = ppu.distribution_terms(rows, config, targets)["sequence"]
    assert work > 0
    assert unseen == 0.0


def scored_people(rollouts):
    """people of scripts/prepare_policy_updates.py from (branch, sample, (student1, student2) returns, passes)."""
    branches = {}
    for branch, sample, (student1, student2), passes in rollouts:
        row = {
            "person_id": "p",
            "rollout_id": f"{branch}-{sample}",
            "status": "outside_poi_coverage" if passes is None else "ok" if passes else "infeasible",
            "decision_trace": {
                "student1": {"input": {"demographics": {}}, "output": {"activity_sequence": [branch]}},
                "student2": {"input": {"activity_sequence": [branch]}, "output": {"reasoning2": sample}},
            },
            "rewards": {
                "components": {"location": 0.0, "trip_mode": 0.0},
                "returns": {"student1": student1, "student2": student2},
                "can_be_carried_out": passes,
                "distribution_student1": 0.0,
                "distribution_parts": dict.fromkeys(("depart", "dwell", "location", "mode"), 0.0),
            },
        }
        branches.setdefault(branch, []).append(row)
    return {"p": branches}


def test_two_level_groups_compare_student2_within_one_student1_output():
    ppu = load_prepare_policy_updates()
    people = scored_people(
        [
            ("A", "1", (2.0, 1.0), True),
            ("A", "2", (2.0, 3.0), True),
            ("B", "1", (0.0, 9.0), True),
            ("B", "2", (0.0, 9.5), True),
        ]
    )
    rewards = REWARDS["rewards"]
    student2 = {row["rollout_id"]: row["group_advantage"] for row in ppu.student2_records(people, rewards, 2)}
    # B's high Student2 returns are not compared against A's samples: each branch is
    # centered on its own mean, then both share one pooled std, so B's near-tie
    # (9.0 vs 9.5) gets a smaller advantage than A's clear gap (1.0 vs 3.0).
    scale = math.sqrt((1.0 + 1.0 + 0.0625 + 0.0625) / 4)
    assert student2 == pytest.approx(
        {"A-1": -1.0 / scale, "A-2": 1.0 / scale, "B-1": -0.25 / scale, "B-2": 0.25 / scale}
    )
    student1 = list(ppu.student1_records(people, 2))
    assert [(row["return"], row["group_advantage"], row["branch_size"]) for row in student1] == [
        (2.0, 1.0, 2),
        (0.0, -1.0, 2),
    ]


def test_feasibility_comes_before_the_rewards_of_student2():
    ppu = load_prepare_policy_updates()
    people = scored_people(
        [
            # Both can be carried out: the rewards decide.
            ("A", "1", (0.0, 1.0), True),
            ("A", "2", (0.0, 3.0), True),
            # Only one can: it wins, whatever its reward.
            ("B", "1", (0.0, 0.0), True),
            ("B", "2", (0.0, 50.0), False),
            # None can: neither is encouraged.
            ("C", "1", (0.0, 1.0), False),
            ("C", "2", (0.0, 2.0), False),
            # A day outside Seoul is not judged, so the rewards decide.
            ("D", "1", (0.0, 1.0), None),
            ("D", "2", (0.0, 3.0), False),
        ]
    )
    records = {row["rollout_id"]: row["group_advantage"] for row in ppu.student2_records(people, REWARDS["rewards"], 2)}
    assert records == pytest.approx({"A-1": -1.0, "A-2": 1.0, "B-1": 1.0, "B-2": -1.0, "C-1": -1.0, "C-2": -1.0, "D-1": -1.0, "D-2": 1.0})


def test_distribution_weights_give_every_term_one_spread_and_the_individual_reward_its_share(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from measure_distribution_weights import equal_mode_weight, share_weights, write_config

    individual = [1.0, -1.0, 1.0, -1.0]
    terms = {"trip_mode": [0.5, 0.5, -0.5, -0.5], "activity_dwell": [4.0, -4.0, -4.0, 4.0]}
    result = share_weights(individual, terms, 0.5)
    assert result["weights"]["trip_mode"] * 0.5 == pytest.approx(result["weights"]["activity_dwell"] * 4.0)
    assert result["individual_share"] == pytest.approx(0.5)

    source = tmp_path / "config.yaml"
    source.write_text("rewards:\n  weights:\n    trip_mode: 0.5\n  distribution:\n    trip_mode: 0.1\n")
    write_config(str(source), str(tmp_path / "new.yaml"), 0.3, {"trip_mode": 0.25})
    assert (tmp_path / "new.yaml").read_text() == source.read_text().replace("0.5", "0.300").replace("0.1", "0.250")


@pytest.mark.parametrize(
    ("works_at", "reason", "levels"),
    [
        (3, "NO_FEASIBLE_GLOBAL_COMBINATION", ["initial", "lv1_poi", "lv2_student2"] + ["lv3_student1"] * 3),
        (99, "NO_FEASIBLE_GLOBAL_COMBINATION", ["initial", "lv1_poi", "lv2_student2"] + ["lv3_student1"] * 5),
        (1, "ValueError:NO_HOME_POI:1", ["initial", "lv1_poi", "lv2_student2"]),
    ],
)
def test_refinement_writes_the_day_again_up_to_five_times(monkeypatch, works_at, reason, levels):
    from tripchain import refinement

    class Environment:
        def __init__(self, config):
            pass

        def evaluate(self, record):
            feasible = record["version"] >= works_at
            return {"feasible": feasible, "status": "ok" if feasible else "failed", "failure_reason": reason}

    monkeypatch.setattr(refinement, "TripChainEnvironment", Environment)
    result = refinement.refine_inference(
        {"version": 0},
        {"poi_sampling": {"seed": 1}},
        regenerate_student2=lambda record, environment: record,
        regenerate_student1=lambda record, environment: {"version": record["version"] + 1},
    )
    assert [step["level"] for step in result["repair_history"]] == levels
    assert result["status"] == ("ok" if works_at == 3 else "infeasible")


@pytest.mark.parametrize(("fixed_at", "mode_count", "tries"), [(1, 0, 4), (99, 1, 8)])
def test_refinement_also_replaces_days_with_an_impossible_mode(monkeypatch, fixed_at, mode_count, tries):
    import sys

    from tripchain import refinement

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from refine_infeasible import needs_refinement

    class Environment:
        def __init__(self, config):
            pass

        def evaluate(self, record):
            return {"feasible": True, "status": "ok", "violations": {"mode_count": int(record["version"] < fixed_at)}}

    monkeypatch.setattr(refinement, "TripChainEnvironment", Environment)
    result = refinement.refine_inference(
        {"version": 0},
        {"poi_sampling": {"seed": 1}},
        regenerate_student2=lambda record, environment: record,
        regenerate_student1=lambda record, environment: {"version": record["version"] + 1},
    )
    assert len(result["repair_history"]) == tries
    # Without a better day the first one is kept, with its violation.
    assert result["status"] == "ok" and result["environment"]["violations"]["mode_count"] == mode_count
    assert result["record"]["version"] == (1 if mode_count == 0 else 0)

    row = lambda row_status, **environment: {"status": row_status, "decision_trace": {"environment": environment}}
    assert needs_refinement(row("ok", feasible=True, violations={"mode_count": 1}))
    assert needs_refinement(row("infeasible", feasible=False))
    assert not needs_refinement(row("ok", feasible=True, violations={"mode_count": 0}))
    assert not needs_refinement(row("outside_poi_coverage", status="outside_poi_coverage", feasible=None))


def test_the_trip_mode_gets_the_spread_of_the_location():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from measure_distribution_weights import equal_mode_weight

    row = lambda location, mode: {"rewards": {"components": {"location": location, "trip_mode": mode}}}
    groups = [("a", [row(0.0, 1.0), row(0.2, 0.0)]), ("b", [row(0.1, 0.0), row(0.3, 1.0)])]
    assert equal_mode_weight(groups, 1.0) == pytest.approx(0.2)


def test_a_dong_without_a_medical_building_uses_the_class_of_clinics():
    import pandas as pd

    from tripchain.poi import semantic_mask

    mapping = {"medical": {"osm": {"amenity": ["hospital"]}, "official_use_fallback": ["제1종근린생활시설"]}}
    dong = lambda *rows: pd.DataFrame(rows, columns=["amenity", "official_main_use"]).assign(match_confidence=1.0)
    shop, home, hospital = (None, "제1종근린생활시설"), (None, "공동주택"), ("hospital", "의료시설")
    assert semantic_mask(dong(shop, home), "medical", mapping, 0.8).tolist() == [True, False]
    assert semantic_mask(dong(shop, home, hospital), "medical", mapping, 0.8).tolist() == [False, False, True]


def test_a_blank_licence_answer_does_not_rule_driving_out():
    layers = [[poi("h")], [poi("w")], [poi("h")]]
    config = optimizer_config(["walk", "bus", "subway", "car"])

    def violations(demographics):
        record = {**trip_mode_record(["car_driver", "car_driver"]), "demographics": demographics}
        return [edge["mode_fallback"] for edge in optimize_chain(record, layers, FakeClient(), config)[0]["edges"]]

    assert violations({"can_drive": "yes"}) == violations({}) == [False, False]
    assert violations({"can_drive": "no"}) == [True, True]


def test_travel_time_calibration_can_change_its_slope_on_long_trips():
    base = {"base_url": "http://x", "service_date": "2026-08-06", "timezone_offset": "+09:00", "timeout_sec": 30}
    car = {"intercept_min": 6.0, "slope": 3.0, "knot_min": 10.0, "slope_after": 1.5}
    client = GraphHopperClient({**base, "travel_time_calibration": {"car": car, "bus": {"intercept_min": 1, "slope": 2}}})
    minutes = lambda mode, routed: client._timed(mode, routed)["travel_time_min"]
    assert (minutes("car", 5), minutes("car", 10), minutes("car", 20)) == (21.0, 36.0, 51.0)
    assert minutes("bus", 20) == 41.0


def test_only_answers_that_cannot_be_true_are_left_out():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_survey_split import impossible_answer

    def reason(mode, minutes, km, age=40):
        stays = [
            {"activity_type": "home", "location": {}, "start_time_min": 0, "dwell_time_min": 300},
            {"activity_type": "work", "location": {}, "start_time_min": 300 + minutes, "dwell_time_min": 480},
        ]
        day = {"activity_sequence": ["home", "work"], "activities": stays, "trip_modes": [mode]}
        return impossible_answer(day, age, lambda *_: km)

    assert "walk" in reason("walk", 25, 9.0)
    assert reason("subway", 25, 9.0) is None
    # A long walk is possible, and five minutes of rounding are allowed for.
    assert reason("walk", 120, 9.0) is None
    assert reason("walk", 10, 1.9) is None
    # A place outside Seoul has no distance to check.
    assert reason("walk", 1, None) is None
    assert reason("walk", 30, 1.0, age=12) == "work at age 12"


def test_simulated_times_fall_into_the_bin_of_the_surveyed_time_they_stand_for():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate_population import binned

    assert binned(9.9, 10, 12) == binned(10, 10, 12) == 1
    assert binned(479.999, 60, 12) == binned(480, 60, 12) == 8
    assert binned(7, 10, 12) == 0 and binned(500, 10, 12) == 12


def test_a_copied_day_comes_from_the_most_similar_group_and_starts_at_the_own_home():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from copy_similar_person import ATTRIBUTES, Donors, copied_rows

    person = lambda **extra: {"occupation": "student", "age": 20, "gender": "male", "can_drive": "no", **extra}
    train = {str(i): (person(household={"members": 3}), {}) for i in range(10)}
    train |= {str(i): (person(household={"members": 2}), {}) for i in range(10, 13)}
    train |= {"99": (person(occupation="manager"), {})}
    donors = Donors(train, min_donors=5)
    assert donors.similar(person(household={"members": 3})) == ([str(i) for i in range(10)], len(ATTRIBUTES))
    # Too few people in households of two: the household size and what follows it no longer count.
    group, shared = donors.similar(person(household={"members": 2}))
    assert len(group) == 13 and shared == [name for name, _ in ATTRIBUTES].index("household size")
    assert len(donors.similar(person(occupation="nobody"))[0]) == 14

    place = lambda dong: {"sido": "Seoul", "administrative_dong_name": dong, "gu": "g"}
    stays = [("home", "a", 0, 300), ("work", "b", 330, 500), ("home", "a", 860, 580)]
    day = {
        "activity_sequence": ["home", "work", "home"],
        "activities": [
            {"activity_type": kind, "location": place(dong), "start_time_min": start, "dwell_time_min": stay}
            for kind, dong, start, stay in stays
        ],
        "trip_modes": ["bus", "walk"],
    }
    facts = person(residence={"sido": "Seoul", "sigungu": "h", "administrative_dong_name": "mine"})
    _, student2, rollout = copied_rows("7", facts, day)
    dongs = [stay["location"]["administrative_dong_name"] for stay in student2["location_dwell_by_activity"]]
    assert dongs == ["mine", "b", "mine"]
    trips = rollout["decision_trace"]["environment"]["final_trip_chain"]["trips"]
    assert [trip["travel_time_min"] for trip in trips] == [30, 30]
