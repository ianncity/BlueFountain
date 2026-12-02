"""Compare an aim replay CSV with Warburton et al.'s Experiment 2 mouse data."""

import argparse
import csv
import itertools
import json
import lzma
from pathlib import Path
import re

import numpy as np


SAMPLE_MS = 10
METRICS = (
    "Time to 95% progress (ms)",
    "Peak time as fraction of movement",
    "Path length / displacement",
    "Peak % of displacement per 10 ms",
)


def measure(points):
    relative = points - points[0]
    endpoint = relative[-1]
    distance = np.linalg.norm(endpoint)
    if distance < 25:
        return None
    progress = relative @ endpoint / distance**2
    start = np.flatnonzero(progress >= 0.02)[0] - 1
    end = np.flatnonzero(progress >= 0.95)[0]
    if end - start < 3:
        return None
    movement = relative[start : end + 1]
    steps = np.linalg.norm(np.diff(movement, axis=0), axis=1)
    displacement = np.linalg.norm(movement[-1] - movement[0])
    return (
        SAMPLE_MS * len(steps),
        (np.argmax(steps) + 0.5) / len(steps),
        steps.sum() / displacement,
        steps.max() / displacement * 100,
    )


def study_movements(directory):
    with lzma.open(directory / "trials.csv.xz", "rt", encoding="utf-8-sig") as file:
        hit_times = {
            (int(row["ppid"]), int(row["session_num"]), int(row["trial_num"])):
                json.loads(row["hit_times"])
            for row in csv.DictReader(file)
            if row["type"] == "main" and row["outcome"] == "SequenceFinished"
        }
    participants = set()
    measurements = []
    csv.field_size_limit(10_000_000)
    with lzma.open(directory / "trackers.csv.xz", "rt", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            key = re.fullmatch(r"(\d+)_s(\d+)_cursor_position", row["ppid_session_dataname"])
            if key is None:
                continue
            participant, session = map(int, key.groups())
            hits = hit_times.get((participant, session, int(row["trial_num"])))
            if hits is None:
                continue
            time = np.asarray(json.loads(row["time"]))
            x = np.asarray(json.loads(row["raw_pos_x"]))
            y = np.asarray(json.loads(row["raw_pos_y"]))
            if len(time) != len(x) or len(time) != len(y) or np.any(np.diff(time) < 0):
                raise ValueError("Invalid study timeline")
            for left, right in itertools.pairwise(hits):
                if left < time[0] or right > time[-1] or not 0.15 <= right - left <= 2.0:
                    continue
                n_samples = int((right - left) * 1000 / SAMPLE_MS) + 1
                grid = left + np.arange(n_samples) * (SAMPLE_MS / 1000)
                points = np.column_stack((np.interp(grid, time, x), np.interp(grid, time, y)))
                summary = measure(points)
                if summary is not None:
                    measurements.append(summary)
                    participants.add(participant)
    return measurements, len(participants)


def replay_movements(path):
    def scenario(row):
        return row["seed"], row["target_x_px"], row["target_y_px"]

    measurements = []
    with path.open(newline="", encoding="utf-8") as file:
        for key, rows in itertools.groupby(csv.DictReader(file), key=scenario):
            points = []
            for index, row in enumerate(rows):
                if int(row["time_ms"]) != index * SAMPLE_MS:
                    raise ValueError(f"Invalid replay sample interval in {key}")
                points.append((int(row["x_counts"]), int(row["y_counts"])))
            summary = measure(np.asarray(points))
            if summary is None:
                raise ValueError(f"Replay {key} did not produce a measurable movement")
            measurements.append(summary)
    return measurements


def print_summary(label, values):
    print(f"{label}, {len(values)} movements (p10 / p50 / p90)")
    for name, column in zip(METRICS, np.quantile(values, [0.1, 0.5, 0.9], axis=0).T):
        print(f"  {name:36} " + " / ".join(f"{value:.3f}" for value in column))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_directory", type=Path)
    parser.add_argument("replay_csv", nargs="+", type=Path)
    args = parser.parse_args()
    values, participants = study_movements(args.study_directory)
    print_summary(f"Study, {participants} participants", values)
    for path in args.replay_csv:
        print_summary(path.name, replay_movements(path))


if __name__ == "__main__":
    main()
