#!/usr/bin/env python
"""Sensitivity check for the F0-gap index: creak or fade-out?

The F0-gap index (t3_voice.py) counts rhyme frames without F0 under the standard tracker
(To Pitch (ac), 50-300 Hz, voicing threshold 0.45) up to the last frame within 25 dB of the
rhyme's peak intensity. Untracked frames could reflect creak or simply the utterance-final
amplitude fade. Here the index is recomputed using only frames within 10, 15 and 20 dB of the
rhyme peak. If the reference-clone difference survives in loud frames, fade-out alone does not
explain it. (Creak itself is often quieter, so the strict thresholds are conservative.)
Post hoc. Output: analysis/results/t3_gap_sensitivity.csv; summary printed.
Usage: python analysis/t3_gap_sensitivity.py [clone_dir_name ...]   (default: clone)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "analysis" / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3_voice import target_interval  # noqa: E402

THRESHOLDS = (10, 15, 20, 25)


def gaps(wav, tg):
    snd = parselmouth.Sound(str(wav))
    start, end = target_interval(tg)
    inten = snd.to_intensity(minimum_pitch=40, time_step=0.005)
    pitch = call(snd, "To Pitch (ac)", 0.005, 50, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 300)
    tt = np.arange(start, end, 0.005)
    db = np.array([inten.get_value(t) for t in tt])
    undef = np.array([np.isnan(pitch.get_value_at_time(t)) for t in tt])
    out = {}
    for th in THRESHOLDS:
        loud = db >= np.nanmax(db) - th
        out[f"gap_pct_{th}dB"] = round(100 * float(undef[loud].mean()), 1)
        out[f"n_frames_{th}dB"] = int(loud.sum())
    return out


def main():
    conds = ["reference"] + (sys.argv[1:] or ["clone"])
    rows = []
    for cond in conds:
        for wav in sorted((ROOT / "audio" / "24k" / cond).glob("t3_*.wav")):
            tg = ROOT / "analysis" / "textgrids" / cond / f"{wav.stem}.TextGrid"
            if not tg.exists():
                continue
            rows.append({"condition": cond, "id": wav.stem, **gaps(wav, tg)})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "t3_gap_sensitivity.csv", index=False)
    cols = [f"gap_pct_{t}dB" for t in THRESHOLDS]
    print("Median F0-gap % by intensity window (frames within N dB of rhyme peak):")
    print(d.groupby("condition")[cols].median().to_string())
    ref = d[d.condition == "reference"].set_index("id")
    for c in conds[1:]:
        cl = d[d.condition == c].set_index("id")
        for col in cols:
            n = int((cl[col] < ref[col].reindex(cl.index)).sum())
            print(f"{c} {col}: clone lower in {n} of {len(cl)}")


if __name__ == "__main__":
    main()
