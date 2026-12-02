"""The TurnBench v2 leaderboard over every baseline with per-frame probabilities.

For each baseline directory holding all four probs files (dev + test, EOT + INT):
the declared threshold per task is the one maximising balanced accuracy on the
DEV decision points at PRIMARY_OFFSET_S (best_threshold); the test files are
then scored at the hidden test points with that threshold. Ranked by EOT AUC at
PRIMARY_OFFSET_S. Needs the test gold (GOLD_DATASET, gated: HF token).

    uv run python -m turnbench.v2.leaderboard [--dev-dataset <local dev copy>] [--json out.json]
"""

import json
import math
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from turnbench.data import DEV_DATASET, GOLD_DATASET, Dataset, conversation, conversation_ids, resolve_dataset
from turnbench.durations import load_durations
from turnbench.probs import BASELINES_DIR
from turnbench.sweep import ProbsFile, load_probs, validate_probs
from turnbench.v2.points import PRIMARY_OFFSET_S, ConversationGold, conversation_gold, eot_points, int_points
from turnbench.v2.score import OFFSETS_S, TaskItems, best_threshold, score_probs, speaker_arrays

TASKS = ("eot", "int")
# v2 reads, on the onset speaker's channel, how likely that speaker is to take the
# floor. These baselines' INT files hold the complement: wavlm_large_anchor's is
# 1 - P(C), a drop in the speaker's continuation probability (its v1 trigger), so
# v2 scores P(C) = 1 - value.
INT_COMPLEMENT = ("wavlm_large_anchor",)


def golds_for(dataset: Dataset) -> dict[str, ConversationGold]:
    return {cid: conversation_gold(conversation(dataset, cid)) for cid in conversation_ids(dataset)}


def load_v2_probs(name: str, path: Path, task: str) -> ProbsFile:
    probs = load_probs(path)
    if task == "int" and name in INT_COMPLEMENT:
        for entry in probs.probs:
            for speaker in (entry.speaker_1, entry.speaker_2):
                speaker.prob = [1.0 - value for value in speaker.prob]
    return probs


def dev_threshold(golds: dict[str, ConversationGold], name: str, task: str) -> float:
    """The baseline's declared threshold: best balanced accuracy on the dev points."""
    probs = load_v2_probs(name, BASELINES_DIR / name / f"probs-{task}.json", task)
    validate_probs(probs, load_durations("dev"))
    arrays = speaker_arrays(probs)
    make = eot_points if task == "eot" else int_points
    items = TaskItems()
    for cid, gold in golds.items():
        items.add(make(gold, PRIMARY_OFFSET_S), arrays[cid], probs.frame_rate_hz)
    return best_threshold(np.asarray(items.labels), np.asarray(items.scores))


def baselines_with_probs() -> list[str]:
    files = ("probs-eot.json", "probs-int.json", "probs-test-eot.json", "probs-test-int.json")
    return sorted(d.name for d in BASELINES_DIR.iterdir() if d.is_dir() and all((d / f).exists() for f in files))


def entry(dev_golds, test_golds, test_dataset, name: str) -> dict:
    directory = BASELINES_DIR / name
    thresholds = {task: dev_threshold(dev_golds, name, task) for task in TASKS}
    test = {task: load_v2_probs(name, directory / f"probs-test-{task}.json", task) for task in TASKS}
    for probs in test.values():
        validate_probs(probs, load_durations("test"))
    scores = score_probs(test_dataset, test["eot"], test["int"], thresholds["eot"], thresholds["int"], golds=test_golds)
    out: dict = {"model": name}
    for task in TASKS:
        results = [r for r in scores.results if r.task == task]
        primary = next(r for r in results if r.offset_s == PRIMARY_OFFSET_S)
        out[task] = {
            "auc": {f"{r.offset_s * 1000:.0f}": round(r.auc, 6) for r in results},
            "threshold": round(thresholds[task], 6),
            "balanced_accuracy": round(primary.balanced_accuracy, 6),
            "n_positive": primary.n_positive,
            "n_negative": primary.n_negative,
        }
    out["eot"]["mid_sentence_rate"] = round(scores.mid_sentence_rate, 6)
    return out


def main(
    dev_source: Annotated[str, typer.Option("--dev-dataset", help="dev repo id, or a local copy of it")] = DEV_DATASET,
    output: Annotated[Path | None, typer.Option("--json", help="write the leaderboard JSON here")] = None,
) -> None:
    dev_golds = golds_for(resolve_dataset(source=dev_source, skip_audio=True))
    test_dataset = resolve_dataset(source=GOLD_DATASET, skip_audio=True)
    test_golds = golds_for(test_dataset)
    console = Console()
    models = []
    for name in baselines_with_probs():
        console.print(f"scoring {name}")
        models.append(entry(dev_golds, test_golds, test_dataset, name))
    models.sort(key=lambda m: -m["eot"]["auc"][f"{PRIMARY_OFFSET_S * 1000:.0f}"])

    primary = f"{PRIMARY_OFFSET_S * 1000:.0f}"
    table = Table(title=f"TurnBench v2 — test — rank: EOT AUC at +{primary} ms", title_justify="left")
    for column in ("model", "EOT AUC +0", f"EOT AUC +{primary}", "EOT AUC +500", "EOT bal acc", "EOT mid-sentence",
                   "INT AUC +0", f"INT AUC +{primary}", "INT AUC +500", "INT bal acc"):
        table.add_column(column, justify="right")
    for m in models:
        e, i = m["eot"], m["int"]
        table.add_row(
            m["model"], f"{e['auc']['0']:.3f}", f"[bold]{e['auc'][primary]:.3f}[/]", f"{e['auc']['500']:.3f}",
            f"{e['balanced_accuracy']:.3f}", f"{e['mid_sentence_rate']:.0%}" if not math.isnan(e["mid_sentence_rate"]) else "—",
            f"{i['auc']['0']:.3f}", f"{i['auc'][primary]:.3f}", f"{i['auc']['500']:.3f}", f"{i['balanced_accuracy']:.3f}",
        )
    console.print(table)
    if output:
        payload = {
            "split": "test",
            "dataset": GOLD_DATASET,
            "primary_offset_s": PRIMARY_OFFSET_S,
            "offsets_s": {task: list(OFFSETS_S[task]) for task in TASKS},
            "threshold_rule": "best balanced accuracy on the dev decision points at the primary offset",
            "models": models,
        }
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        console.print(f"wrote {output}")


if __name__ == "__main__":
    typer.run(main)
