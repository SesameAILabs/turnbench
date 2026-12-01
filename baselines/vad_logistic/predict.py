"""VAD-only floor for TurnBench v2: logistic regression over the Silero voice
activity of both channels, with no turn-taking model.

Every frame gets a feature vector computed causally from the two VAD tracks
(frame i uses frames 0..i only): for the speaker and for the other channel, how
long the latest voiced run lasted, how long ago it ended, the voiced share of the
last 2 / 5 / 10 s, the mean speech probability over the last 0.2 s and over the
latest run, the number of runs in the last 5 s, and the silence before the
latest run. One model per task is fitted on the public DEV decision points
(turnbench.v2.points, every offset of the task), at the frame the v2 scorer
reads, and applied to every frame of dev and test.

    python -m baselines.vad_logistic.vad --split dev     # Silero tracks, see vad.py
    python -m baselines.vad_logistic.vad --split test
    uv run python -m baselines.vad_logistic.predict [--dev-dataset <local dev copy>]

Writes probs-{eot,int}.json (dev), probs-test-{eot,int}.json (test) and the
fitted coefficients, model.json.
"""

import json
import math
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from turnbench.data import DEV_DATASET, conversation, resolve_dataset
from turnbench.durations import load_durations
from turnbench.sweep import ConversationProbs, ProbsFile, SpeakerProbs, frame_count
from turnbench.v2.points import EOT_OFFSETS_S, INT_OFFSETS_S, conversation_gold, eot_points, int_points

HERE = Path(__file__).parent
CACHE_DIR = HERE / ".vad_cache"
HOP_S = 512 / 16000  # one Silero frame
FRAME_RATE_HZ = 1 / HOP_S
VOICED = 0.5
CAP_S = 30.0
L2 = 1.0
TASKS = {"eot": (eot_points, EOT_OFFSETS_S), "int": (int_points, INT_OFFSETS_S)}
CHANNEL_FEATURES = (
    "log_last_run_s",
    "log_since_voiced_s",
    "voiced_share_2s",
    "voiced_share_5s",
    "voiced_share_10s",
    "mean_prob_200ms",
    "runs_5s",
    "mean_prob_last_run",
    "log_gap_before_last_run_s",
)
FEATURES = tuple(f"self_{name}" for name in CHANNEL_FEATURES) + tuple(f"other_{name}" for name in CHANNEL_FEATURES)


def tracks_path(split: str) -> Path:
    return CACHE_DIR / f"silero-{split}.npz"


def trailing_mean(values: np.ndarray, n: int) -> np.ndarray:
    """Mean over the last `n` frames up to and including every frame."""
    cumsum = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    end = np.arange(1, len(values) + 1)
    return (cumsum[end] - cumsum[np.maximum(end - n, 0)]) / np.minimum(end, n)


def channel_features(prob: np.ndarray) -> np.ndarray:
    """(frames, len(CHANNEL_FEATURES)) causal features of one channel."""
    index = np.arange(len(prob))
    voiced = prob > VOICED
    rising = voiced & ~np.concatenate(([False], voiced[:-1]))
    last_voiced = np.maximum.accumulate(np.where(voiced, index, -1))
    run_start = np.maximum.accumulate(np.where(rising, index, -1))
    heard = last_voiced >= 0
    start = np.where(heard, run_start[np.maximum(last_voiced, 0)], 0)
    since_voiced = np.where(heard, (index - last_voiced) * HOP_S, CAP_S)
    last_run = np.where(heard, (np.maximum(last_voiced, 0) + 1 - start) * HOP_S, 0.0)
    before = start - 1
    gap_before = np.where(heard & (before >= 0), since_voiced[np.maximum(before, 0)], CAP_S)
    cumprob = np.concatenate(([0.0], np.cumsum(prob, dtype=np.float64)))
    run_mean = np.where(heard, (cumprob[index + 1] - cumprob[start]) / (index + 1 - start), 0.0)
    window_5s = int(5 / HOP_S)
    cumrising = np.concatenate(([0], np.cumsum(rising)))
    window_start = np.maximum(index - window_5s + 1, 0)
    runs = cumrising[index + 1] - cumrising[window_start + 1] + voiced[window_start]
    return np.column_stack(
        [
            np.log1p(last_run),
            np.log1p(np.minimum(since_voiced, CAP_S)),
            trailing_mean(voiced, int(2 / HOP_S)),
            trailing_mean(voiced, int(5 / HOP_S)),
            trailing_mean(voiced, int(10 / HOP_S)),
            trailing_mean(prob, int(0.2 / HOP_S)),
            runs,
            run_mean,
            np.log1p(np.minimum(gap_before, CAP_S)),
        ]
    )


def conversation_features(tracks, conversation_id: str, duration_s: float) -> dict[int, np.ndarray]:
    """Per speaker: (frames, len(FEATURES)) on the canonical grid of `duration_s`."""
    n = frame_count(duration_s, FRAME_RATE_HZ)
    channels = {}
    for speaker in (1, 2):
        prob = tracks[f"{conversation_id}_{speaker}"].astype(np.float64)[:n]
        channels[speaker] = channel_features(np.pad(prob, (0, n - len(prob)), mode="edge"))
    return {speaker: np.hstack([channels[speaker], channels[3 - speaker]]) for speaker in (1, 2)}


def frame_index(time_s: float, n: int) -> int:
    """The frame turnbench.v2.score.prob_at reads at `time_s`."""
    return min(max(math.floor(time_s * FRAME_RATE_HZ + 1e-9) - 1, 0), n - 1)


def fit_logistic(features: np.ndarray, labels: np.ndarray, iterations: int = 50) -> dict:
    """L2-regularised logistic regression (Newton) on standardised features."""
    mean, scale = features.mean(0), features.std(0) + 1e-9
    design = np.hstack([np.ones((len(features), 1)), (features - mean) / scale])
    penalty = L2 * np.diag(np.r_[0.0, np.ones(design.shape[1] - 1)])
    weights = np.zeros(design.shape[1])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-design @ weights))
        gradient = design.T @ (p - labels) + penalty @ weights
        hessian = (design * (p * (1 - p))[:, None]).T @ design + penalty
        weights -= np.linalg.solve(hessian, gradient)
    return {"mean": mean.tolist(), "scale": scale.tolist(), "weights": weights.tolist()}


def apply_logistic(model: dict, features: np.ndarray) -> np.ndarray:
    standardised = (features - np.asarray(model["mean"])) / np.asarray(model["scale"])
    weights = np.asarray(model["weights"])
    return 1 / (1 + np.exp(-(weights[0] + standardised @ weights[1:])))


def probs_file(task: str, model: dict, features: dict[str, dict[int, np.ndarray]]) -> ProbsFile:
    entries = [
        ConversationProbs(
            conversation_id=conversation_id,
            speaker_1=SpeakerProbs(prob=np.round(apply_logistic(model, by_speaker[1]), 4).tolist()),
            speaker_2=SpeakerProbs(prob=np.round(apply_logistic(model, by_speaker[2]), 4).tolist()),
        )
        for conversation_id, by_speaker in features.items()
    ]
    return ProbsFile(schema_version=1, task=task, frame_rate_hz=FRAME_RATE_HZ, probs=entries)


def main(
    dev_source: Annotated[str, typer.Option("--dev-dataset", help="dev repo id, or a local copy of it")] = DEV_DATASET,
) -> None:
    features = {}
    for split in ("dev", "test"):
        tracks = np.load(tracks_path(split))
        features[split] = {
            conversation_id: conversation_features(tracks, conversation_id, duration_s)
            for conversation_id, duration_s in load_durations(split).items()
        }
    dev = resolve_dataset(source=dev_source, skip_audio=True)
    golds = {conversation_id: conversation_gold(conversation(dev, conversation_id)) for conversation_id in features["dev"]}

    models = {}
    for task, (make_points, offsets) in TASKS.items():
        rows, labels = [], []
        for conversation_id, gold in golds.items():
            for offset_s in offsets:
                for point in make_points(gold, offset_s):
                    by_frame = features["dev"][conversation_id][point.speaker]
                    rows.append(by_frame[frame_index(point.time_s, len(by_frame))])
                    labels.append(point.label)
        models[task] = fit_logistic(np.asarray(rows), np.asarray(labels, dtype=np.float64))
        typer.echo(f"{task}: fitted on {len(labels)} dev items ({int(sum(labels))} positive)")
        for split, name in (("dev", f"probs-{task}.json"), ("test", f"probs-test-{task}.json")):
            (HERE / name).write_text(probs_file(task, models[task], features[split]).model_dump_json() + "\n")
            typer.echo(f"wrote {HERE / name}")
    (HERE / "model.json").write_text(
        json.dumps({"features": FEATURES, "frame_rate_hz": FRAME_RATE_HZ, "l2": L2, "tasks": models}, indent=2) + "\n"
    )


if __name__ == "__main__":
    typer.run(main)
