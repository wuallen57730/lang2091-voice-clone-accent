#!/usr/bin/env python
"""Contact sheets for visual creak labelling of sentence-final Tone 3 rhymes.

For each token: waveform of the rhyme (+/- 60 ms) and a wideband spectrogram (0-3 kHz,
5 ms window), with the rhyme interval from the TextGrid and the trimmed end from
t3_voice.csv. Creak is judged by eye as irregular and/or widely spaced glottal pulses
(irregular vertical striations), following the course advice to check pitch tracks against
wideband spectrograms. A second sheet, {condition}_wave.png, shows each rhyme's waveform at
high resolution (10 ms gridlines) so that pulse intervals can be read off.
Labels (analysis/results/t3_creak_labels.csv) were made by eye from both sheets; the labeller
was NOT blind to condition. "clear" = irregular and/or widely spaced pulses over a stretch of
the rhyme; "possible" = isolated or ambiguous irregularity; "no" = regular pulses to the fade-out.
Output: analysis/creak_sheets/{condition}.png, {condition}_wave.png
Usage: python analysis/creak_sheets.py [condition ...]   (default: reference clone)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import parselmouth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3_voice import target_interval  # noqa: E402

OUT = ROOT / "analysis" / "creak_sheets"


def sheet(cond):
    tv = pd.read_csv(ROOT / "analysis" / "results" / "t3_voice.csv")
    tv = tv[tv.condition == cond].set_index("id")
    ids = sorted(p.stem for p in (ROOT / "audio" / "24k" / cond).glob("t3_*.wav"))
    fig, axes = plt.subplots(4, 5, figsize=(20, 10), gridspec_kw={"height_ratios": [1, 1.3, 1, 1.3]})
    for k, i in enumerate(ids):
        r, c = 2 * (k // 5), k % 5
        snd = parselmouth.Sound(str(ROOT / "audio" / "24k" / cond / f"{i}.wav"))
        a, b = target_interval(ROOT / "analysis" / "textgrids" / cond / f"{i}.TextGrid")
        t0, t1 = max(0, a - 0.06), min(snd.xmax, b + 0.06)
        part = snd.extract_part(t0, t1)
        x = part.values[0]
        t = np.linspace(t0, t1, len(x))
        ax = axes[r, c]
        ax.plot(t, x, lw=0.5, color="k")
        ax.axvline(a, color="tab:blue")
        ax.axvline(b, color="tab:blue")
        if i in tv.index:
            ax.axvline(tv.loc[i, "rime_end"], color="tab:red", ls="--")
            ax.set_title(f"{i}  gap {tv.loc[i, 'untrackable_pct']:.0f}%", fontsize=9)
        ax.set_xlim(t0, t1)
        ax.set_yticks([])
        sg = part.to_spectrogram(window_length=0.005, maximum_frequency=3000)
        db = 10 * np.log10(np.maximum(sg.values, 1e-12))
        ax2 = axes[r + 1, c]
        ax2.pcolormesh(sg.xs() + t0, sg.ys(), db, vmin=db.max() - 50, cmap="Greys", shading="auto")
        ax2.axvline(a, color="tab:blue")
        ax2.axvline(b, color="tab:blue")
        ax2.set_xlim(t0, t1)
    fig.suptitle(f"{cond}: final Tone 3 rhymes (blue = rhyme, red dashed = intensity-trimmed end)")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{cond}.png", dpi=110)
    print(OUT / f"{cond}.png")


def wave_strips(cond):
    tv = pd.read_csv(ROOT / "analysis" / "results" / "t3_voice.csv")
    ids = sorted(p.stem for p in (ROOT / "audio" / "24k" / cond).glob("t3_*.wav"))
    fig, axes = plt.subplots(len(ids), 1, figsize=(20, 2.2 * len(ids)))
    for ax, i in zip(axes, ids):
        snd = parselmouth.Sound(str(ROOT / "audio" / "24k" / cond / f"{i}.wav"))
        a, b = target_interval(ROOT / "analysis" / "textgrids" / cond / f"{i}.TextGrid")
        e = tv[(tv.condition == cond) & (tv.id == i)].rime_end.iloc[0]
        x = snd.extract_part(a - 0.02, b + 0.02).values[0]
        t = np.linspace(a - 0.02, b + 0.02, len(x))
        ax.plot(t, x / np.abs(x).max(), lw=0.6, color="k")
        ax.axvline(a, color="b")
        ax.axvline(e, color="r", ls="--")
        ax.axvline(b, color="b")
        ax.set_xlim(a - 0.02, b + 0.02)
        ax.set_yticks([])
        ax.set_ylabel(i, rotation=0, ha="right", fontsize=11)
        ax.set_xticks(np.arange(np.ceil((a - 0.02) * 100) / 100, b + 0.02, 0.01))
        ax.tick_params(labelsize=7)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"{cond} rhymes, waveform (gridlines every 10 ms)")
    fig.tight_layout()
    fig.savefig(OUT / f"{cond}_wave.png", dpi=90)
    print(OUT / f"{cond}_wave.png")


if __name__ == "__main__":
    for cond in sys.argv[1:] or ["reference", "clone"]:
        sheet(cond)
        wave_strips(cond)
