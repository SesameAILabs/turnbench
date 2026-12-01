# vad_logistic

A floor for the [v2 track](../../docs/V2.md): logistic regression over the
[Silero VAD](https://github.com/snakers4/silero-vad) speech probabilities of both
channels, with no turn-taking model. It shows how far simple voice-activity cues
get at the v2 decision points; any entry should beat it.

**Features** (per frame, causal: frame `i` uses VAD frames `0..i` only), for the
speaker and for the other channel: how long the latest voiced run lasted and how
long ago it ended, the voiced share of the last 2 / 5 / 10 s, the mean speech
probability over the last 0.2 s and over the latest run, the number of runs in
the last 5 s, and the silence before the latest run. Voiced = Silero probability
above 0.5.

**Fit:** one model per task (EOT, INT), L2-regularised, on the public dev
decision points of every offset of the task (`turnbench.v2.points`), at the
frame the v2 scorer reads. The fitted coefficients are in `model.json`. The
model is then applied to every frame of dev and test, at Silero's 32 ms hop
(31.25 Hz).

v2 only: it has no v1 `predictions-*.json`.

## Run

```bash
pip install -r baselines/vad_logistic/requirements.txt   # torch + silero-vad, for vad.py
python -m baselines.vad_logistic.vad --split dev          # Silero tracks -> .vad_cache/
python -m baselines.vad_logistic.vad --split test
uv run python -m baselines.vad_logistic.predict           # fit on dev, write probs files
```

`predict.py` needs only the turnbench environment. Outputs:

- `probs-eot.json`, `probs-int.json`: per-frame probabilities on dev;
- `probs-test-eot.json`, `probs-test-int.json`: the same on test;
- `model.json`: feature names, standardisation and weights per task.

Scores: `uv run python -m turnbench.v2.leaderboard`.
