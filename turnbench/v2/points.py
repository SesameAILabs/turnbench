"""TurnBench v2 decision points: the fixed moments at which a model's per-frame
probabilities are read and scored (turnbench/v2/score.py).

v2 follows the decision-point protocol proposed by Gabriel Skantze (KTH), in the
spirit of the evaluation in the original VAP paper. Instead of matching committed
event times against windows (v1, turnbench/score.py), every candidate moment is a
binary item and both classes pass through the SAME filter, so cues such as
"the other speaker is making a sound" or "the pause is short" carry no
information on their own:

    EOT  — d seconds after a speaker's offset (the end of a Turn segment), kept
           only if BOTH speakers are silent over [t, t + max(d, MIN_SILENCE_S)].
           Shift (the floor passes: a v1 EOT positive) vs hold (the speaker
           resumes: a v1 mid-turn pause).
    INT  — d seconds after a listener onset, kept only if BOTH speakers are
           vocal at t + d. Interruption (a v1 INT positive) vs backchannel /
           non-content (a v1 INT negative).

"Vocal" is any majority-agreed annotated sound of that speaker: label-view
events (Turn, Interruption, Backchannel, NonContent, Laughter, ...) plus the
turn-view Turn segments. The candidate shifts, holds, interruptions and
backchannels are exactly the v1 event sets from turnbench/gold.py, so v2 reuses
the v1 gold unchanged, and the filter is the mutual-silence / both-vocal check
alone, as in Skantze's protocol.

The test points are hidden: they are derived from the private test gold at
scoring time, so a submission must provide probabilities for every frame.

CLI:
    python -m turnbench.v2.points stats    # item counts per task and offset
    python -m turnbench.v2.points export   # the dev decision points as JSON, to stdout
"""

import json
from dataclasses import asdict, dataclass

import typer

from turnbench.data import (
    DEV_DATASET,
    SPEAKERS,
    Conversation,
    conversation,
    conversation_ids,
    resolve_dataset,
)
from turnbench.gold import (
    TURN_CANONICAL,
    ConsensusViews,
    ConversationEvents,
    build_conversation_events,
    collect_turns,
    consensus_for_conversation,
    merge_intervals,
)

# Decision offsets (s) after the offset / onset. PRIMARY_OFFSET_S ranks; the
# others report anticipation (EOT +0) and later decisions (+0.5).
EOT_OFFSETS_S = (0.0, 0.2, 0.5)
INT_OFFSETS_S = (0.2, 0.5)
PRIMARY_OFFSET_S = 0.2
# An EOT item needs at least this much mutual silence after the offset, whatever
# the decision offset, so +0 and +0.2 score the same items.
MIN_SILENCE_S = 0.2
# Labels that are not a sound of the speaker.
NON_VOCAL_LABELS = ("AwkwardSilence",)


@dataclass(frozen=True)
class DecisionPoint:
    """One scored item: read `speaker`'s probability at `time_s + offset_s`.

    `anchor_s` is the speaker's offset (EOT) or onset (INT); `label` is 1 for a
    shift / interruption and 0 for a hold / backchannel."""

    task: str  # "eot" | "int"
    speaker: int
    anchor_s: float
    offset_s: float
    label: int

    @property
    def time_s(self) -> float:
        return self.anchor_s + self.offset_s


@dataclass(frozen=True)
class ConversationGold:
    """What v2 needs from one conversation's gold: the v1 event sets and each
    speaker's merged vocal intervals and Turn segments."""

    events: ConversationEvents
    vocal: dict[int, list[tuple[float, float]]]
    turn_segments: dict[int, list[tuple[float, float]]]


def conversation_gold(conv: Conversation) -> ConversationGold:
    """Build the consensus views once and derive everything v2 reads from them.
    The v1 event sets come from turnbench.gold.build_conversation_events, so v2
    and v1 score the same annotated events."""
    events, excluded = consensus_for_conversation(conv)
    turn_events, turn_excluded = consensus_for_conversation(conv, canonical=TURN_CANONICAL)
    views = ConsensusViews(turn_events, turn_excluded, events, excluded)
    turn_segments = {
        speaker: [(segment.start, segment.end) for segment in collect_turns(turn_events, speaker).segments]
        for speaker in SPEAKERS
    }
    vocal = {
        speaker: merge_intervals(
            [
                (event.start, event.end)
                for event in events
                if event.speaker == speaker and event.label not in NON_VOCAL_LABELS
            ]
            + turn_segments[speaker]
        )
        for speaker in SPEAKERS
    }
    return ConversationGold(
        events=build_conversation_events(views),
        vocal=vocal,
        turn_segments=turn_segments,
    )


def sounds_in(intervals: list[tuple[float, float]], start: float, end: float) -> bool:
    """Any interval overlapping the open span (start, end)."""
    return any(lo < end and hi > start for lo, hi in intervals)


def vocal_at(intervals: list[tuple[float, float]], time_s: float) -> bool:
    return any(lo <= time_s < hi for lo, hi in intervals)


def eot_points(gold: ConversationGold, offset_s: float) -> list[DecisionPoint]:
    """Shift vs hold items at `offset_s` after each offset, under the shared
    mutual-silence filter."""
    silence_s = max(offset_s, MIN_SILENCE_S)
    candidates = [(anchor.speaker, anchor.time_s, 1) for anchor in gold.events.eot_positive_events] + [
        (span.speaker, span.start, 0) for span in gold.events.eot_negative_spans
    ]
    points = []
    for speaker, anchor_s, label in sorted(set(candidates)):
        end = anchor_s + silence_s
        if sounds_in(gold.vocal[speaker], anchor_s, end) or sounds_in(gold.vocal[3 - speaker], anchor_s, end):
            continue
        points.append(DecisionPoint("eot", speaker, anchor_s, offset_s, label))
    return points


def int_points(gold: ConversationGold, offset_s: float) -> list[DecisionPoint]:
    """Interruption vs backchannel / non-content items at `offset_s` after each
    listener onset, kept when both speakers are vocal at the decision point."""
    candidates = [(anchor.speaker, anchor.time_s, 1) for anchor in gold.events.int_positive_events] + [
        (span.speaker, span.start, 0) for span in gold.events.int_negative_spans
    ]
    points = []
    for speaker, anchor_s, label in sorted(set(candidates)):
        time_s = anchor_s + offset_s
        if not (vocal_at(gold.vocal[speaker], time_s) and vocal_at(gold.vocal[3 - speaker], time_s)):
            continue
        points.append(DecisionPoint("int", speaker, anchor_s, offset_s, label))
    return points


def points_for_conversation(gold: ConversationGold) -> list[DecisionPoint]:
    """Every decision point of one conversation, all tasks and offsets."""
    return [point for offset_s in EOT_OFFSETS_S for point in eot_points(gold, offset_s)] + [
        point for offset_s in INT_OFFSETS_S for point in int_points(gold, offset_s)
    ]


# ---- CLI ---------------------------------------------------------------------

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def stats(source: str = typer.Option(DEV_DATASET, "--dataset", help="HF dataset repo id")) -> None:
    """Positive / negative item counts per task and offset."""
    dataset = resolve_dataset(source=source, skip_audio=True)
    counts: dict[tuple[str, float, int], int] = {}
    for conversation_id in conversation_ids(dataset):
        for point in points_for_conversation(conversation_gold(conversation(dataset, conversation_id))):
            key = (point.task, point.offset_s, point.label)
            counts[key] = counts.get(key, 0) + 1
    for task, offsets in (("eot", EOT_OFFSETS_S), ("int", INT_OFFSETS_S)):
        for offset_s in offsets:
            typer.echo(
                f"{task} +{offset_s * 1000:.0f} ms: {counts.get((task, offset_s, 1), 0)} positive, "
                f"{counts.get((task, offset_s, 0), 0)} negative"
            )


@app.command()
def export(source: str = typer.Option(DEV_DATASET, "--dataset", help="dev repo id, or a local copy of it")) -> None:
    """The dev decision points as one JSON artifact, to stdout. Test points are
    never exported: they stay hidden in the private test gold."""
    dataset = resolve_dataset(source=source, skip_audio=True)
    payload = {
        "dataset": DEV_DATASET,
        "min_silence_s": MIN_SILENCE_S,
        "conversations": {
            conversation_id: [
                asdict(point) for point in points_for_conversation(conversation_gold(conversation(dataset, conversation_id)))
            ]
            for conversation_id in conversation_ids(dataset)
        },
    }
    typer.echo(json.dumps(payload))


if __name__ == "__main__":
    app()
