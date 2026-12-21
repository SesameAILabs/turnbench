"""WavLM scores should land on the frames the v2 scorer reads."""

import numpy as np
import pytest

from baselines.wavlm_grid import FRAME_HZ, snap
from turnbench.sweep import commit_events
from turnbench.v2.score import prob_at


def test_score_stays_on_its_frame():
    # A 2 s clip has 50 frames. The adapter omits the first five.
    scores = np.zeros(45, dtype=np.float32)
    scores[25] = 1.0  # last sample of [1.20, 1.24) triggers the score
    exported = np.asarray(snap(scores, 50))

    assert len(exported) == 50
    assert np.flatnonzero(exported).tolist() == [30]
    assert prob_at(exported, FRAME_HZ, 1.04) == 0.0
    assert prob_at(exported, FRAME_HZ, 1.20) == 0.0
    assert prob_at(exported, FRAME_HZ, 1.24) == 1.0
    np.testing.assert_array_equal(exported[5:], scores)
    assert commit_events(exported.tolist(), FRAME_HZ, 0.5) == [1.24]


@pytest.mark.parametrize(
    "scores, expected, result",
    [
        ([], 0, []),
        ([], 3, [0.0] * 3),
        ([0.5], 5, [0.0] * 5),
        ([0.5, 1.0], 6, [0.0] * 5 + [0.5]),
        ([0.5], 8, [0.0] * 5 + [0.5, 0.0, 0.0]),
    ],
)
def test_snap_preserves_duration(scores, expected, result):
    assert snap(np.asarray(scores), expected) == result
