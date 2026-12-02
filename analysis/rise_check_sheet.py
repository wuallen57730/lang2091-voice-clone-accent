#!/usr/bin/env python
"""Visual check of every final rise counted by t3_relaxed.py.

For each token with final == "rise" in analysis/results/t3_contour_relaxed.csv, plots the rhyme
waveform (10 ms gridlines) with the standard (dots, 50-300 Hz, voicing 0.45) and relaxed
(crosses, 40-300 Hz, voicing 0.25) F0 tracks. A rise built from values near 40-55 Hz next to
values about twice as high, during irregular or widely spaced pulses, is treated as halved F0
in creak. Verdicts (plausible / halving / uncertain) are stored by hand in
analysis/results/t3_rise_check.csv. Post hoc; not blind to condition.
Output: analysis/creak_sheets/rises_check.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import parselmouth  # noqa: E402
from parselmouth.praat import call  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3_voice import target_interval  # noqa: E402


def main():
    tv = pd.read_csv(ROOT / "analysis/results/t3_voice.csv")
    rl = pd.read_csv(ROOT / "analysis/results/t3_contour_relaxed.csv")
    rises = rl[rl.final == "rise"][["cond", "id"]].values.tolist()
    fig, axes = plt.subplots(len(rises), 1, figsize=(18, 2.6 * len(rises)))
    for ax, (c, i) in zip(np.atleast_1d(axes), rises):
        snd = parselmouth.Sound(str(ROOT / "audio/24k" / c / f"{i}.wav"))
        a, b = target_interval(ROOT / "analysis/textgrids" / c / f"{i}.TextGrid")
        e = tv[(tv.condition == c) & (tv.id == i)].rime_end.iloc[0]
        t0, t1 = a - 0.05, b + 0.02
        x = snd.extract_part(t0, t1).values[0]
        ax.plot(np.linspace(t0, t1, len(x)), x / np.abs(x).max(), lw=0.5, color="0.4")
        ax.set_yticks([])
        ax.set_xlim(t0, t1)
        ax.axvline(a, color="b")
        ax.axvline(e, color="r", ls="--")
        ax.set_xticks(np.arange(np.ceil(t0 * 100) / 100, t1, 0.01))
        ax.tick_params(labelsize=6)
        ax.grid(axis="x", alpha=0.3)
        ax2 = ax.twinx()
        ts = np.arange(t0, t1, 0.005)
        for floor, vt, mk, col in ((50, 0.45, "o", "C3"), (40, 0.25, "x", "C0")):
            p = call(snd, "To Pitch (ac)", 0.005, floor, 15, "no", 0.03, vt, 0.01, 0.35, 0.14, 300)
            ax2.plot(ts, [p.get_value_at_time(t) for t in ts], mk, ms=4, color=col)
        ax2.set_ylim(30, 200)
        ax.set_ylabel(f"{c[:8]}\n{i}", rotation=0, ha="right", fontsize=9)
    fig.tight_layout()
    out = ROOT / "analysis/creak_sheets/rises_check.png"
    fig.savefig(out, dpi=80)
    print(out)


if __name__ == "__main__":
    main()
