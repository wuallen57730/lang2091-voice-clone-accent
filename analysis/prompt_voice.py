#!/usr/bin/env python
"""Is prompt 2 itself creakier than prompt 1? (tests "phonation is copied from the prompt")

Same trackers as the Tone 3 measures:
  standard  = To Pitch (ac) 50-300 Hz, voicing threshold 0.45   (t3_voice.py, F0-gap index)
  relaxed   = To Pitch (ac) 40-300 Hz, voicing threshold 0.25   (t3_relaxed.py)
Frames: 5 ms, only frames within 25 dB of the file's peak intensity AND voiced under the relaxed
tracker (so voiceless consonants and pauses are excluded).
  gap_pct   = share of those frames with no F0 under the standard tracker
              (the utterance-level analogue of the F0-gap index)
  low_pct   = share of those frames with relaxed F0 below 65 Hz (low-rate vibration)
Computed for the two prompt recordings and, for comparison, for all 26 sentences of each
condition (pooled). Post hoc. Output: analysis/results/prompt_voice.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

ROOT = Path(__file__).resolve().parents[1]


def frames(snd):
    inten = snd.to_intensity(minimum_pitch=40, time_step=0.005)
    std = call(snd, "To Pitch (ac)", 0.005, 50, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 300)
    rel = call(snd, "To Pitch (ac)", 0.005, 40, 15, "no", 0.03, 0.25, 0.01, 0.35, 0.14, 300)
    ts = np.arange(snd.xmin + 0.03, snd.xmax - 0.03, 0.005)
    db = np.array([inten.get_value(t) for t in ts])
    fs = np.array([std.get_value_at_time(t) for t in ts])
    fr = np.array([rel.get_value_at_time(t) for t in ts])
    keep = (db >= np.nanmax(db) - 25) & ~np.isnan(fr)
    return fs[keep], fr[keep]


def summarise(name, files):
    fs, fr = [], []
    for f in files:
        a, b = frames(parselmouth.Sound(str(f)))
        fs.append(a)
        fr.append(b)
    fs, fr = np.concatenate(fs), np.concatenate(fr)
    return {"source": name, "n_frames": len(fr),
            "gap_pct": round(100 * float(np.isnan(fs).mean()), 1),
            "low_pct": round(100 * float((fr < 65).mean()), 1),
            "median_f0_relaxed": round(float(np.median(fr)), 1)}


def main():
    rows = [summarise("prompt 1", [ROOT / "audio/prompt/prompt.wav"]),
            summarise("prompt 2", [ROOT / "audio/prompt/prompt2.wav"])]
    for cond in ("reference", "clone", "clone_prompt2"):
        rows.append(summarise(f"{cond} (26 sentences)", sorted((ROOT / "audio/24k" / cond).glob("*.wav"))))
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "analysis/results/prompt_voice.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
