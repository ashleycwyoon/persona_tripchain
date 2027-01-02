"""How well an answer fits the other people of a group: the part of an individual score that
says nothing about the person.

With rewards.subtract_group_average, every individual score is

    score(answer, own surveyed day) - mean score(answer, surveyed days of similar people)

An answer that fits everybody equally well, such as home-work-home, the home dong or the
usual mode, then scores 0 on average whatever its plain score is, and only what fits this
person better than the group is rewarded. The person's own day is never part of the average.

  activity   other people of the same occupation x age
  location   destinations of the same activity of people living in the same gu; "the home
             dong" of each of them counts as the home dong of the person
  trip mode  trips to the same activity of people of the same occupation x age
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

from .distribution_reward import DISTANCE_LEVELS, LEVELS, CellDistribution, cell_keys
from .rewards import location_match, weighted_overlap_reward

# People of the parent group that count in a small group's mode shares.
MODE_PRIOR_STRENGTH = 40.0
# Below this many destinations of other people, those of all of Seoul are used.
MIN_DESTINATIONS = 20
HOME_DONG = "home dong"


def _place(location: dict[str, Any]) -> tuple:
    """The fields location_match reads, hashable."""
    names = ("scope", "sido", "sigungu", "gu", "administrative_dong_name", "administrative_dong_code")
    return tuple((name, str(location[name])) for name in names if location.get(name))


def _days(target: dict[str, Any]) -> list[dict[str, Any]]:
    return target.get("activities") or []


class GroupAverage:
    def __init__(self, demographics: dict[str, dict], targets: dict[str, dict], people: int = 60, seed: int = 0):
        """demographics, targets: by person, the input of Student1 and the surveyed day.
        people: number of surveyed days an activity sequence is compared with."""
        self.demographics = {person: demographics[person] for person in targets if person in demographics}
        self.days = {
            person: (
                targets[person].get("activity_sequence") or [],
                [float(stay.get("dwell_time_min") or 0) for stay in _days(targets[person])],
            )
            for person in self.demographics
        }
        self.people = people
        self.home = {person: self._home(demo) for person, demo in self.demographics.items()}

        rng = random.Random(seed)
        members: dict[tuple, list[str]] = defaultdict(list)
        for person, demo in self.demographics.items():
            for key in cell_keys(demo, None, LEVELS):
                members[key].append(person)
        for group in members.values():
            rng.shuffle(group)
        self._members = members
        self._overlap: dict[tuple, dict[str, float]] = {}

        self._destinations: dict[tuple, Counter] = defaultdict(Counter)
        self._own_destinations: dict[tuple, Counter] = defaultdict(Counter)
        self._match: dict[tuple, dict] = {}
        trips = []
        self._own_trips: dict[str, list] = {}
        for person, demo in self.demographics.items():
            home = self.home[person]
            stays = _days(targets[person])
            for stay in stays:
                kind, location = str(stay["activity_type"]), stay.get("location") or {}
                if kind == "home":
                    continue
                place = HOME_DONG if home and location_match(home, location) == 1.0 else _place(location)
                for group in {home.get("gu"), None}:
                    self._destinations[group, kind][place] += 1
                self._own_destinations[person, kind][place] += 1
            own = [
                ({**demo, "trip_purpose": kind}, str(mode))
                for kind, mode in zip(self.days[person][0][1:], targets[person].get("trip_modes") or [])
            ]
            self._own_trips[person] = own
            trips += own
        self._modes = CellDistribution(trips, {mode for _, mode in trips}, MODE_PRIOR_STRENGTH, levels=DISTANCE_LEVELS)

    @staticmethod
    def _home(demo: dict[str, Any]) -> dict[str, Any]:
        residence = demo.get("residence") or {}
        if not residence.get("administrative_dong_name"):
            return {}
        return {
            "scope": "seoul",
            "gu": residence.get("sigungu"),
            "administrative_dong_name": residence["administrative_dong_name"],
        }

    def _mates(self, person: str) -> list[str]:
        """`people` others: of the person's own cell, then of its parents."""
        mates: list[str] = []
        for key in cell_keys(self.demographics[person], None, LEVELS):
            for other in self._members[key][: 2 * self.people + 1]:
                if other != person and other not in mates:
                    mates.append(other)
                if len(mates) == self.people:
                    return mates
        return mates

    def activity(self, person: str, sequence: list[str]) -> float:
        mates = self._mates(person)
        known = self._overlap.setdefault(tuple(sequence), {})
        for other in mates:
            if other not in known:
                known[other] = weighted_overlap_reward(sequence, *self.days[other])
        return sum(known[other] for other in mates) / len(mates) if mates else 0.0

    def location(self, person: str, activity: str, location: dict[str, Any]) -> float:
        own = self._own_destinations.get((person, activity), Counter())
        for group in (self.home[person].get("gu"), None):
            places = self._destinations.get((group, activity), Counter())
            others = sum(places.values()) - sum(own.values())
            if others >= MIN_DESTINATIONS or (group is None and others > 0):
                break
        else:
            return 0.0
        home = self.home[person]
        matches = self._match.setdefault(_place(location), {})

        def match(place) -> float:
            if place == HOME_DONG:
                return location_match(location, home)
            if place not in matches:
                matches[place] = location_match(location, dict(place))
            return matches[place]

        return sum((count - own[place]) * match(place) for place, count in places.items()) / others

    def mode(self, person: str, activity: str, mode: str) -> float:
        demo = {**self.demographics[person], "trip_purpose": activity}
        return self._modes.prob(demo, mode, exclude_by_key=self._modes.own_counts_by_key(self._own_trips[person]))
