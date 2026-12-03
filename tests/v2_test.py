"""TurnBench v2 tests: decision-point construction (both classes through the same
filter) and probability scoring at the points.
Run: uv run pytest tests/v2_test.py"""

import math

import numpy as np
import pytest

from turnbench.data import Dataset
from turnbench.gold import AnchorEvent, ConversationEvents, Interval
from turnbench.durations import load_durations
from turnbench.sweep import ProbsFile, frame_count
from turnbench.v2.check import check_file
from turnbench.v2.points import ConversationGold, DecisionPoint, eot_points, int_points
from turnbench.v2.score import (
    auc,
    balanced_accuracy,
    prob_at,
    score_probs,
)


def gold(
    *,
    eot_pos=(),
    eot_neg=(),
    int_pos=(),
    int_neg=(),
    vocal1=(),
    vocal2=(),
    turns1=(),
    duration_s=100.0,
) -> ConversationGold:
    events = ConversationEvents(
        eot_positive_events=[AnchorEvent(s, t) for s, t in eot_pos],
        eot_negative_spans=[Interval(s, a, b) for s, a, b in eot_neg],
        int_positive_events=[AnchorEvent(s, t) for s, t in int_pos],
        int_negative_spans=[Interval(s, a, b) for s, a, b in int_neg],
        eot_excluded=[],
        int_excluded=[],
    )
    return ConversationGold(
        events=events,
        vocal={1: list(vocal1), 2: list(vocal2)},
        turn_segments={1: list(turns1), 2: []},
        duration_s=duration_s,
    )


# ---- decision points ---------------------------------------------------------


def test_eot_shift_and_hold_kept_in_mutual_silence():
    # Speaker 1 talks 0-2 s, pauses, resumes at 3 s, stops at 5 s; speaker 2 replies at 6 s.
    g = gold(eot_pos=[(1, 5.0)], eot_neg=[(1, 2.0, 3.0)], vocal1=[(0.0, 2.0), (3.0, 5.0)], vocal2=[(6.0, 8.0)])

    points = eot_points(g, 0.2)

    assert points == [DecisionPoint("eot", 1, 2.0, 0.2, 0), DecisionPoint("eot", 1, 5.0, 0.2, 1)]
    assert points[0].time_s == pytest.approx(2.2)


def test_eot_other_speaker_sound_drops_shifts_and_holds_alike():
    # A backchannel from speaker 2 inside the first 0.2 s removes the hold, and
    # a reply starting 0.1 s after the offset removes the shift: same filter.
    g = gold(
        eot_pos=[(1, 5.0)],
        eot_neg=[(1, 2.0, 3.0)],
        vocal1=[(0.0, 2.0), (3.0, 5.0)],
        vocal2=[(2.05, 2.3), (5.1, 7.0)],
    )

    assert eot_points(g, 0.2) == []


def test_eot_short_pause_dropped_and_offset_widens_filter():
    # A 0.15 s pause is too short for the 0.2 s minimum; a 0.4 s one survives at
    # +0.2 but not at +0.5, which needs 0.5 s of silence.
    g = gold(eot_neg=[(1, 1.0, 1.15), (1, 2.0, 2.4)], vocal1=[(0.0, 1.0), (1.15, 2.0), (2.4, 3.0)])

    assert [p.anchor_s for p in eot_points(g, 0.0)] == [2.0]
    assert [p.anchor_s for p in eot_points(g, 0.2)] == [2.0]
    assert eot_points(g, 0.5) == []


def test_eot_hold_cut_short_by_v1_kept_while_silent():
    # v1 ends this pause span at 2.1 s (e.g. at a disputed stretch), but nobody
    # makes a sound until 3 s: only the mutual-silence check decides.
    g = gold(eot_neg=[(1, 2.0, 2.1)], vocal1=[(0.0, 2.0), (3.0, 5.0)])

    assert eot_points(g, 0.2) == [DecisionPoint("eot", 1, 2.0, 0.2, 0)]


def test_eot_sound_ending_just_after_offset_tolerated():
    # Speaker 2's sound ends 5 ms after speaker 1's offset: within the boundary
    # tolerance, so the silence holds. One ending 50 ms after does not.
    g = gold(eot_neg=[(1, 2.0, 3.0), (1, 6.0, 7.0)], vocal1=[(0.0, 2.0), (3.0, 6.0)], vocal2=[(1.5, 2.005), (5.5, 6.05)])

    assert [p.anchor_s for p in eot_points(g, 0.2)] == [2.0]


def test_eot_silence_past_end_of_recording_dropped():
    # The last turn end of a recording that stops 0.1 s later cannot be read at
    # +0.2, and nobody can take the floor; at +0 it still needs the 0.2 s silence.
    g = gold(eot_pos=[(1, 9.9)], vocal1=[(0.0, 9.9)], duration_s=10.0)

    assert eot_points(g, 0.0) == []
    assert eot_points(g, 0.2) == []


def test_int_kept_only_when_both_vocal_through_decision_point():
    # Speaker 1 holds the floor 0-10 s. Speaker 2: an interruption at 2 s (still
    # talking at +0.2), a backchannel at 5 s (still vocal at +0.2), and a 0.1 s
    # backchannel at 8 s (silent again by +0.2) which is dropped. All three count
    # at +0.
    g = gold(
        int_pos=[(2, 2.0)],
        int_neg=[(2, 5.0, 5.4), (2, 8.0, 8.1)],
        vocal1=[(0.0, 10.0)],
        vocal2=[(2.0, 4.0), (5.0, 5.4), (8.0, 8.1)],
        turns1=[(0.0, 10.0)],
    )

    assert [p.anchor_s for p in int_points(g, 0.0)] == [2.0, 5.0, 8.0]
    assert int_points(g, 0.2) == [DecisionPoint("int", 2, 2.0, 0.2, 1), DecisionPoint("int", 2, 5.0, 0.2, 0)]
    assert int_points(g, 0.5) == [DecisionPoint("int", 2, 2.0, 0.5, 1)]


def test_int_onset_outside_other_speakers_turn_dropped():
    # Speaker 1 is vocal at 2 s and 6 s, but only 5-8 s is a Turn segment (the
    # 1-3 s sound is, e.g., laughter): the onset at 2 s is not during their turn.
    g = gold(
        int_neg=[(2, 2.0, 2.5), (2, 6.0, 6.5)],
        vocal1=[(1.0, 3.0), (5.0, 8.0)],
        vocal2=[(2.0, 2.5), (6.0, 6.5)],
        turns1=[(5.0, 8.0)],
    )

    assert [p.anchor_s for p in int_points(g, 0.2)] == [6.0]


def test_int_speaker_sound_spanning_onset_must_last():
    # Speaker 1's sound around the onset ends at 2.1 s; another starts right
    # after, but the decision needs the sound that spans the onset to last until
    # +0.2, so the speaker's reaction cannot leak through a new sound.
    g = gold(
        int_neg=[(2, 2.0, 2.5)],
        vocal1=[(0.0, 2.1), (2.1, 5.0)],
        vocal2=[(2.0, 2.5)],
        turns1=[(0.0, 5.0)],
    )

    assert int_points(g, 0.0) == [DecisionPoint("int", 2, 2.0, 0.0, 0)]
    assert int_points(g, 0.2) == []


# ---- scoring -----------------------------------------------------------------


def test_prob_at_reads_last_frame_ending_by_decision_time():
    prob = np.arange(10) / 10  # 10 Hz: frame i covers [i/10, (i+1)/10)

    assert prob_at(prob, 10.0, 0.5) == pytest.approx(0.4)  # frame 4 ends at 0.5
    assert prob_at(prob, 10.0, 0.55) == pytest.approx(0.4)
    assert prob_at(prob, 10.0, 0.0) == pytest.approx(0.0)  # clamped
    assert prob_at(prob, 10.0, 99.0) == pytest.approx(0.9)  # clamped


def test_auc_matches_pairwise_definition_with_ties():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    scores = rng.integers(0, 5, 200) / 4  # many ties
    pos, neg = scores[labels == 1], scores[labels == 0]
    expected = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])

    assert auc(labels, scores) == pytest.approx(expected)
    assert auc(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1])) == 1.0
    assert auc(np.array([1, 1, 0, 0]), np.array([0.1, 0.2, 0.8, 0.9])) == 0.0
    assert math.isnan(auc(np.array([1, 1]), np.array([0.1, 0.2])))


def test_balanced_accuracy_uses_strict_threshold():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.5, 0.5, 0.1])

    assert balanced_accuracy(labels, scores, 0.5) == pytest.approx(0.75)
    assert balanced_accuracy(labels, scores, 0.4) == pytest.approx(0.75)
    assert balanced_accuracy(labels, scores, 0.95) == pytest.approx(0.5)


def test_score_probs_end_to_end():
    g = gold(
        eot_pos=[(1, 5.0)],
        eot_neg=[(1, 2.0, 3.0)],
        int_pos=[(2, 3.5)],
        int_neg=[(2, 4.2, 4.8)],
        vocal1=[(0.0, 2.0), (3.0, 5.0)],
        vocal2=[(3.5, 3.9), (4.2, 4.8), (6.0, 8.0)],
        turns1=[(0.0, 2.0), (3.0, 5.0)],
    )
    # 10 Hz, 9 s. EOT: high at the shift point (5.2 s), low at the hold point (2.2 s).
    eot = np.zeros(90)
    eot[45:60] = 0.9
    inter = np.zeros(90)
    inter[35:40] = 0.8  # the interruption at 3.5 s
    payload = lambda task, s1, s2: ProbsFile.model_validate(
        {
            "schema_version": 1,
            "task": task,
            "frame_rate_hz": 10.0,
            "probs": [{"conversation_id": "1", "speaker_1": {"prob": s1.tolist()}, "speaker_2": {"prob": s2.tolist()}}],
        }
    )
    dataset = Dataset(rows=None, index={"1": 0}, durations={"1": 9.0})

    scores = score_probs(
        dataset,
        payload("eot", eot, np.zeros(90)),
        payload("int", np.zeros(90), inter),
        eot_threshold=0.5,
        int_threshold=0.5,
        golds={"1": g},
    )

    assert scores.rank_auc("eot") == 1.0
    assert scores.rank_auc("int") == 1.0
    primary = {(r.task, r.offset_s): r for r in scores.results}
    assert (primary[("eot", 0.2)].n_positive, primary[("eot", 0.2)].n_negative) == (1, 1)
    assert primary[("eot", 0.2)].balanced_accuracy == 1.0


# ---- pre-submission check ----------------------------------------------------


def write_probs(path, task: str, split: str, drop: int = 0) -> None:
    """A valid probabilities file for every conversation of `split` at 1 Hz, minus `drop` frames on one array."""
    entries = []
    for cid, duration_s in load_durations(split).items():
        prob = [0.5] * frame_count(duration_s, 1.0)
        entries.append({"conversation_id": cid, "speaker_1": {"prob": prob}, "speaker_2": {"prob": prob}})
    entries[0]["speaker_1"] = {"prob": entries[0]["speaker_1"]["prob"][drop:]}
    payload = {"schema_version": 1, "task": task, "frame_rate_hz": 1.0, "probs": entries}
    path.write_text(ProbsFile.model_validate(payload).model_dump_json())


def test_check_accepts_valid_file_and_rejects_wrong_task_split_or_grid(tmp_path):
    write_probs(tmp_path / "eot.json", "eot", "test")
    write_probs(tmp_path / "short.json", "eot", "test", drop=1)

    check_file(tmp_path / "eot.json", "eot", "test")
    with pytest.raises(ValueError, match="task"):
        check_file(tmp_path / "eot.json", "int", "test")
    with pytest.raises(ValueError):
        check_file(tmp_path / "eot.json", "eot", "dev")  # test conversations do not cover dev
    with pytest.raises(ValueError):
        check_file(tmp_path / "short.json", "eot", "test")
