"""Per-channel Silero VAD speech probabilities for every conversation of a split,
one value per 32 ms frame (512 samples at 16 kHz), cached for predict.py.

    pip install -r baselines/vad_logistic/requirements.txt
    python -m baselines.vad_logistic.vad --split dev
    python -m baselines.vad_logistic.vad --split test
"""

from typing import Annotated

import numpy as np
import torch
import torchaudio.functional as AF
import typer
from silero_vad import load_silero_vad

from baselines.vad_logistic.predict import CACHE_DIR, tracks_path
from turnbench.data import SPEAKERS, conversation, conversation_ids, resolve_dataset
from turnbench.durations import SPLITS

SAMPLE_RATE = 16000


def main(
    split: Annotated[str, typer.Option(help="dev | test")],
    source: Annotated[str | None, typer.Option("--dataset", help="repo id or local copy; default: the split's")] = None,
) -> None:
    model = load_silero_vad()
    dataset = resolve_dataset(source=source or SPLITS[split])
    tracks = {}
    for conversation_id in conversation_ids(dataset):
        conv = conversation(dataset, conversation_id)
        for speaker in SPEAKERS:
            samples, sample_rate = conv.audio(speaker)
            audio = torch.from_numpy(np.asarray(samples if samples.ndim == 1 else samples.mean(axis=1), np.float32))
            model.reset_states()
            with torch.no_grad():
                prob = model.audio_forward(AF.resample(audio, sample_rate, SAMPLE_RATE), SAMPLE_RATE)[0]
            tracks[f"{conversation_id}_{speaker}"] = prob.numpy().astype(np.float16)
        typer.echo(conversation_id)
    CACHE_DIR.mkdir(exist_ok=True)
    np.savez_compressed(tracks_path(split), **tracks)
    typer.echo(f"wrote {tracks_path(split)}")


if __name__ == "__main__":
    typer.run(main)
