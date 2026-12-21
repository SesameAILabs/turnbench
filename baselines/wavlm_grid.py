"""Frame alignment shared by the three WavLM baselines."""

import numpy as np

FRAME_HZ = 25.0
FIRST_FRAME_S = 0.20  # duration skipped by _probs_for_signal


def snap(score: np.ndarray, expected: int) -> list[float]:
    """Place post-warm-up scores back on the full conversation timeline."""
    # Frame 0 ends at 40 ms. The first score ends at 240 ms and belongs in slot 5.
    start = round(FIRST_FRAME_S * FRAME_HZ)
    tail = max(0, expected - start - len(score))
    return np.pad(score, (start, tail))[:expected].tolist()
