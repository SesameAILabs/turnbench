"""TurnBench v2 decision points: the fixed moments at which a model's per-frame
probabilities are read and scored (turnbench/v2/score.py).

v2 follows the decision-point protocol proposed by Gabriel Skantze (KTH), in the
spirit of the evaluation in the original VAP paper. Instead of matching committed
event times against windows (v1, turnbench/score.py), every candidate moment is a
binary item and both classes pass through the SAME filter, so cues such as
"the other speaker is making a sound" or "the pause is short" carry no
information on their own:

    EOT  — d seconds after a speaker's offset t, kept only if NO annotated
           sound of either speaker overlaps (t + 10 ms, t + max(d, MIN_SILENCE_S)).
           Shift (the floor passes: a v1 EOT positive) vs hold (the speaker
           resumes: a v1 mid-turn pause).
    INT  — d seconds after a listener's onset o during the other speaker's Turn
           segment, kept only if BOTH are still vocal through o + d: the
           speaker's sound that spans o, and the listener's sound that starts
           at o (within 20 ms), both last until o + d. Interruption (a v1 INT
           positive) vs backchannel / non-content (a v1 INT negative).

A sound is any majority-agreed annotated event of either view: label-view
events (Turn, Interruption, Backchannel, NonContent, Laughter, ...) and
turn-view events. The candidate shifts, holds, interruptions and backchannels
are exactly the v1 event sets from turnbench/gold.py, so v2 reuses the v1 gold
unchanged. Items whose decision falls past the end of the recording are
dropped. These are the definitions of Skantze's decision_table.py
(github.com/gabriel-skantze/turnbench-shortcuts), and the dev counts match his
Table 2.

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
)

# Decision offsets (s) after the offset / onset. PRIMARY_OFFSET_S ranks; the
# others report anticipation (+0) and later decisions (+0.5).
EOT_OFFSETS_S = (0.0, 0.2, 0.5)
INT_OFFSETS_S = (0.0, 0.2, 0.5)
PRIMARY_OFFSET_S = 0.2
# An EOT item needs at least this much mutual silence after the offset, whatever
# the decision offset, so +0 and +0.2 score the same items.
MIN_SILENCE_S = 0.2
# Annotated boundaries are only exact to the annotation: a sound ending within
# this long after an EOT offset does not break the silence, and a listener sound
# starting within this long after an INT onset is the onset's own sound.
EOT_OFFSET_TOLERANCE_S = 0.01
INT_ONSET_TOLERANCE_S = 0.02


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
    """What v2 needs from one conversation's gold: the v1 event sets, each
    speaker's annotated sounds (one interval per consensus event of either view,
    unmerged) and Turn segments, and the recording's duration."""

    events: ConversationEvents
    vocal: dict[int, list[tuple[float, float]]]
    turn_segments: dict[int, list[tuple[float, float]]]
    duration_s: float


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
        speaker: [(event.start, event.end) for event in events + turn_events if event.speaker == speaker]
        for speaker in SPEAKERS
    }
    return ConversationGold(
        events=build_conversation_events(views),
        vocal=vocal,
        turn_segments=turn_segments,
        duration_s=conv.duration_s,
    )


def sounds_in(intervals: list[tuple[float, float]], start: float, end: float) -> bool:
    """Any interval overlapping the open span (start, end)."""
    return any(lo < end and hi > start for lo, hi in intervals)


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
        if end > gold.duration_s or sounds_in(gold.vocal[1] + gold.vocal[2], anchor_s + EOT_OFFSET_TOLERANCE_S, end):
            continue
        points.append(DecisionPoint("eot", speaker, anchor_s, offset_s, label))
    return points


def int_points(gold: ConversationGold, offset_s: float) -> list[DecisionPoint]:
    """Interruption vs backchannel / non-content items at `offset_s` after each
    listener onset during the other speaker's Turn segment, kept when both are
    still vocal through the decision point."""
    candidates = [(anchor.speaker, anchor.time_s, 1) for anchor in gold.events.int_positive_events] + [
        (span.speaker, span.start, 0) for span in gold.events.int_negative_spans
    ]
    points = []
    for speaker, anchor_s, label in sorted(set(candidates)):
        other = 3 - speaker
        if anchor_s + offset_s > gold.duration_s or not any(lo < anchor_s < hi for lo, hi in gold.turn_segments[other]):
            continue
        other_until = max((hi for lo, hi in gold.vocal[other] if lo < anchor_s < hi), default=anchor_s)
        own_until = max(
            (hi for lo, hi in gold.vocal[speaker] if lo <= anchor_s + INT_ONSET_TOLERANCE_S and hi > anchor_s),
            default=anchor_s,
        )
        if other_until - anchor_s < offset_s or own_until - anchor_s < offset_s:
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
