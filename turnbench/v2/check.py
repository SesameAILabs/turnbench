"""Pre-submission check for v2: validate the four probabilities files in one command.

    python -m turnbench.v2.check <dir>

`<dir>` holds `probs-eot.json` and `probs-int.json` (dev) and `probs-test-eot.json`
and `probs-test-int.json` (test). Each must be a probabilities file of its task
covering every conversation of its split on the exact frame grid. Needs no audio
and no download, only the committed durations. Validation only: dev scores are
turnbench.v2.score; test is scored by the maintainers, since its labels are withheld.
"""

from pathlib import Path
from typing import Annotated

import typer

from turnbench.durations import load_durations
from turnbench.sweep import load_probs, validate_probs

# (filename, task, split)
FILES = (
    ("probs-eot.json", "eot", "dev"),
    ("probs-int.json", "int", "dev"),
    ("probs-test-eot.json", "eot", "test"),
    ("probs-test-int.json", "int", "test"),
)


def check_file(path: Path, task: str, split: str) -> None:
    probs = load_probs(path)
    if probs.task != task:
        raise ValueError(f"task is {probs.task!r}, expected {task!r}")
    validate_probs(probs, load_durations(split))


def main(directory: Annotated[Path, typer.Argument(help="directory holding the four probabilities files")]) -> None:
    failures = 0
    for name, task, split in FILES:
        try:
            check_file(directory / name, task, split)
            typer.secho(f"✓ {name}", fg="green")
        except Exception as error:  # report every file rather than stop at the first
            typer.secho(f"✗ {name}: {error}", fg="red")
            failures += 1
    if failures:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    typer.run(main)
