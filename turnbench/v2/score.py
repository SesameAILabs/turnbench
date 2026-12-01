"""TurnBench v2 scoring: per-frame probabilities read at hidden decision points.

A v2 submission is a model's per-frame probability files, in the schema of
turnbench/sweep.py (`probs-eot.json`, `probs-int.json`), for dev AND test, plus
optionally one threshold per task chosen on dev (the operating point the
submitter would deploy). There are no committed event times and no
false-positive ceiling to tune towards: the scorer reads each speaker's
probability at every decision point of turnbench/v2/points.py and reports
threshold-free discrimination.

The value read at decision time T is the last frame that ends by T (frame i
covers [i / fps, (i + 1) / fps)), so a causal model is scored on audio it has
heard. Causality is a term of submission, as in v1.

Metrics per task and decision offset:

    auc                AUC of shift vs hold (EOT) or interruption vs
                       backchannel / non-content (INT). The rank is the AUC at
                       PRIMARY_OFFSET_S.
    balanced_accuracy  at the declared threshold (prob > threshold = positive):
                       calibration, separate from discrimination.
    mid_sentence_rate  EOT only, at the declared threshold: the share of the
                       speaker's Turn segments (longer than MID_SENTENCE_MARGIN_S)
                       with a commit-rule fire at least MID_SENTENCE_MARGIN_S
                       before the segment ends. Decision points sit in mutual
                       silence, so they cannot see a model that talks over the
                       user; this column does. Shown, not ranked.

Usage:
    python -m turnbench.v2.score --eot probs-eot.json --int probs-int.json
    python -m turnbench.v2.score --eot probs-test-eot.json --dataset mundo-ai/turn-benchmark-test-golden \\
        --eot-threshold 0.3
"""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from turnbench.data import DEV_DATASET, Dataset, conversation, conversation_ids, resolve_dataset
from turnbench.sweep import ProbsFile, commit_events, load_probs, validate_probs
from turnbench.v2.points import (
    EOT_OFFSETS_S,
    INT_OFFSETS_S,
    PRIMARY_OFFSET_S,
    ConversationGold,
    DecisionPoint,
    conversation_gold,
    eot_points,
    int_points,
)

MID_SENTENCE_MARGIN_S = 0.5
OFFSETS_S = {"eot": EOT_OFFSETS_S, "int": INT_OFFSETS_S}


def prob_at(prob: np.ndarray, frame_rate_hz: float, time_s: float) -> float:
    """The probability of the last frame that ends by `time_s`."""
    index = math.floor(time_s * frame_rate_hz + 1e-9) - 1
    return float(prob[min(max(index, 0), len(prob) - 1)])


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney U, ties counted half)."""
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    _, first, counts = np.unique(scores[order], return_index=True, return_counts=True)
    for start, count in zip(first, counts):
        ranks[order[start : start + count]] = start + (count + 1) / 2
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def balanced_accuracy(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """Mean of the positive and negative class accuracies, prob > threshold = positive
    (the same strict comparison as the commit rule)."""
    if labels.all() or not labels.any():
        return float("nan")
    return float(0.5 * ((scores[labels == 1] > threshold).mean() + (scores[labels == 0] <= threshold).mean()))


def best_threshold(labels: np.ndarray, scores: np.ndarray, n: int = 401) -> float:
    """The threshold maximising balanced accuracy, over `n` quantiles of the scores.
    How the baselines' declared thresholds are chosen on dev."""
    candidates = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, n)))
    return float(max(candidates, key=lambda threshold: balanced_accuracy(labels, scores, threshold)))


def mid_sentence_counts(
    prob: np.ndarray, frame_rate_hz: float, threshold: float, segments: list[tuple[float, float]]
) -> tuple[int, int]:
    """(segments with a fire at least MID_SENTENCE_MARGIN_S before their end, segments long enough to count)."""
    fires = np.asarray(commit_events(prob.tolist(), frame_rate_hz, threshold))
    fired = counted = 0
    for start, end in segments:
        if end - start <= MID_SENTENCE_MARGIN_S:
            continue
        counted += 1
        fired += bool(((fires >= start) & (fires <= end - MID_SENTENCE_MARGIN_S)).any())
    return fired, counted


@dataclass
class TaskItems:
    """Labels and scores of one task at one offset, pooled over conversations."""

    labels: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)

    def add(self, points: list[DecisionPoint], probs: dict[int, np.ndarray], frame_rate_hz: float) -> None:
        for point in points:
            self.labels.append(point.label)
            self.scores.append(prob_at(probs[point.speaker], frame_rate_hz, point.time_s))


@dataclass(frozen=True)
class TaskResult:
    task: str
    offset_s: float
    n_positive: int
    n_negative: int
    auc: float
    balanced_accuracy: float  # nan without a declared threshold


@dataclass(frozen=True)
class V2Scores:
    results: list[TaskResult]
    mid_sentence_rate: float  # EOT, nan without a declared EOT threshold

    def rank_auc(self, task: str) -> float:
        return next(r.auc for r in self.results if r.task == task and r.offset_s == PRIMARY_OFFSET_S)


def speaker_arrays(probs: ProbsFile) -> dict[str, dict[int, np.ndarray]]:
    return {
        entry.conversation_id: {
            1: np.asarray(entry.speaker_1.prob, dtype=np.float64),
            2: np.asarray(entry.speaker_2.prob, dtype=np.float64),
        }
        for entry in probs.probs
    }


def score_probs(
    dataset: Dataset,
    eot: ProbsFile | None,
    int_: ProbsFile | None,
    eot_threshold: float | None = None,
    int_threshold: float | None = None,
    golds: dict[str, ConversationGold] | None = None,
) -> V2Scores:
    """Score validated probability files against the dataset's gold. `golds`
    (conversation_id -> ConversationGold) can be passed to reuse gold across
    several models."""
    files = {"eot": eot, "int": int_}
    thresholds = {"eot": eot_threshold, "int": int_threshold}
    arrays = {task: speaker_arrays(probs) for task, probs in files.items() if probs is not None}
    items = {(task, offset_s): TaskItems() for task in arrays for offset_s in OFFSETS_S[task]}
    fired = counted = 0
    for conversation_id in conversation_ids(dataset):
        gold = golds[conversation_id] if golds is not None else conversation_gold(conversation(dataset, conversation_id))
        for task, by_conversation in arrays.items():
            probs = by_conversation[conversation_id]
            frame_rate_hz = files[task].frame_rate_hz
            make = eot_points if task == "eot" else int_points
            for offset_s in OFFSETS_S[task]:
                items[(task, offset_s)].add(make(gold, offset_s), probs, frame_rate_hz)
            if task == "eot" and eot_threshold is not None:
                for speaker in (1, 2):
                    f, c = mid_sentence_counts(probs[speaker], frame_rate_hz, eot_threshold, gold.turn_segments[speaker])
                    fired += f
                    counted += c
    results = []
    for (task, offset_s), task_items in items.items():
        labels = np.asarray(task_items.labels, dtype=np.int64)
        scores = np.asarray(task_items.scores, dtype=np.float64)
        threshold = thresholds[task]
        results.append(
            TaskResult(
                task=task,
                offset_s=offset_s,
                n_positive=int(labels.sum()),
                n_negative=int(len(labels) - labels.sum()),
                auc=auc(labels, scores),
                balanced_accuracy=balanced_accuracy(labels, scores, threshold) if threshold is not None else float("nan"),
            )
        )
    return V2Scores(results, fired / counted if counted else float("nan"))


def load_validated(path: Path, task: str, dataset: Dataset) -> ProbsFile:
    probs = load_probs(path)
    if probs.task != task:
        raise ValueError(f"{path}: task is {probs.task!r}, expected {task!r}")
    validate_probs(probs, {cid: conversation(dataset, cid).duration_s for cid in conversation_ids(dataset)})
    return probs


def cell(value: float, fmt: str = ".3f") -> str:
    return "—" if math.isnan(value) else format(value, fmt)


def main(
    eot: Annotated[Path | None, typer.Option(help="per-frame EOT probabilities (probs-eot.json schema)")] = None,
    int_: Annotated[Path | None, typer.Option("--int", help="per-frame INT probabilities")] = None,
    eot_threshold: Annotated[float | None, typer.Option(help="declared EOT threshold, chosen on dev")] = None,
    int_threshold: Annotated[float | None, typer.Option(help="declared INT threshold, chosen on dev")] = None,
    source: Annotated[
        str, typer.Option("--dataset", help="HF dataset repo id, or a local directory of parquet shards")
    ] = DEV_DATASET,
    revision: Annotated[str | None, typer.Option(help="HF dataset revision (defaults to the pinned one)")] = None,
) -> None:
    if eot is None and int_ is None:
        raise typer.BadParameter("pass --eot and/or --int")
    dataset = resolve_dataset(source=source, revision=revision, skip_audio=True)
    scores = score_probs(
        dataset,
        load_validated(eot, "eot", dataset) if eot else None,
        load_validated(int_, "int", dataset) if int_ else None,
        eot_threshold,
        int_threshold,
    )
    table = Table(title=f"TurnBench v2 — {source} — rank: AUC at +{PRIMARY_OFFSET_S * 1000:.0f} ms", title_justify="left")
    for column in ("task", "offset", "positive", "negative", "AUC", "balanced acc"):
        table.add_column(column, justify="right")
    for r in scores.results:
        primary = r.offset_s == PRIMARY_OFFSET_S
        table.add_row(
            f"[bold]{r.task.upper()}[/]",
            f"+{r.offset_s * 1000:.0f} ms" + (" *" if primary else ""),
            str(r.n_positive),
            str(r.n_negative),
            f"[bold]{cell(r.auc)}[/]" if primary else cell(r.auc),
            cell(r.balanced_accuracy),
        )
    console = Console()
    console.print(table)
    if eot is not None:
        console.print(f"EOT mid-sentence fire rate at the declared threshold: {cell(scores.mid_sentence_rate, '.1%')}")


if __name__ == "__main__":
    typer.run(main)
