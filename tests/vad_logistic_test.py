"""VAD-only v2 baseline: the per-frame features are causal and land on the frame
the v2 scorer reads.
Run: uv run pytest tests/vad_logistic_test.py"""

import numpy as np
import pytest

from baselines.vad_logistic.predict import FRAME_RATE_HZ, HOP_S, channel_features, frame_index
from turnbench.v2.score import prob_at


def test_features_use_no_future_frames():
    rng = np.random.default_rng(0)
    prob = rng.random(2000)
    changed = prob.copy()
    changed[1200:] = rng.random(800)

    np.testing.assert_allclose(channel_features(prob)[:1200], channel_features(changed)[:1200])


def test_run_features_after_two_runs():
    prob = np.zeros(100)
    prob[10:40] = 0.9  # a 30-frame run
    prob[50:60] = 0.9  # a 10-frame run after 10 silent frames

    features = channel_features(prob)

    at = 79  # 20 frames after the second run ended
    assert features[at, 0] == pytest.approx(np.log1p(10 * HOP_S))  # latest run length
    assert features[at, 1] == pytest.approx(np.log1p(20 * HOP_S))  # since voiced
    assert features[at, 6] == 2  # runs in the last 5 s
    assert features[at, 8] == pytest.approx(np.log1p(10 * HOP_S))  # silence before the latest run


def test_frame_index_matches_scorer():
    values = np.arange(500, dtype=np.float64)
    for time_s in (0.0, 0.2, 1.0, 3.7, 15.9, 99.0):
        assert values[frame_index(time_s, len(values))] == prob_at(values, FRAME_RATE_HZ, time_s)
