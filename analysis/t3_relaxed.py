#!/usr/bin/env python
"""Post hoc final-rise check for sentence-final Tone 3 with a relaxed pitch tracker.

Defined AFTER the clones had been analysed (the paper reports it as post hoc).
Input : analysis/results/t3_voice.csv (rhyme boundaries from t3_voice.py), audio/24k/{cond}/{id}.wav
Output: analysis/results/t3_contour_relaxed.csv

Rules
- To Pitch (ac): floor 40 Hz, ceiling 300 Hz, voicing threshold 0.25, 5 ms step, sampled over the rhyme.
- Octave-error rule: drop F0 values more than 9 semitones from the median of all defined values.
- < 6 remaining values -> 'n/a'.
- 3-point running median; 'rise' = at least 3 frames >= 1.5 st above the minimum, after the minimum.
- fall_st / rise_st: size of the fall to the minimum and of the largest rise after it (st).
- max_step_st (diagnostic only, does not change the classification): largest jump between
  consecutive retained F0 values. Jumps of ~10-12 st are octave-sized, so rises in such tokens
  may be tracking errors rather than real rises.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth as pm
from parselmouth.praat import call

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "analysis" / "results"


def main():
    tv = pd.read_csv(RES / "t3_voice.csv")
    out = []
    for _, r in tv.iterrows():
        s = pm.Sound(str(ROOT / "audio" / "24k" / r.condition / f"{r.id}.wav"))
        p = call(s, "To Pitch (ac)", 0.005, 40, 15, "no", 0.03, 0.25, 0.01, 0.35, 0.14, 300)
        ts = np.arange(r.rime_start, r.rime_end, 0.005)
        f = np.array([p.get_value_at_time(t) for t in ts])
        fv = f[~np.isnan(f)]
        med = np.median(fv)
        fv2 = fv[np.abs(12 * np.log2(fv / med)) <= 9]
        if len(fv2) < 6:
            out.append((r.condition, r.id, len(fv), "n/a", np.nan, np.nan, np.nan))
            continue
        step = float(np.max(np.abs(np.diff(12 * np.log2(fv2))))) if len(fv2) > 1 else 0.0
        run = np.array([np.median(fv2[max(0, i - 1):i + 2]) for i in range(len(fv2))])
        imin = int(np.argmin(run))
        after = run[imin:]
        rise = 12 * np.log2(after.max() / run[imin]) if len(after) >= 3 else 0
        sustained = np.sum(12 * np.log2(after / run[imin]) >= 1.5) >= 3
        fall = 12 * np.log2(run[:3].max() / run[imin])
        out.append((r.condition, r.id, len(fv2), "rise" if sustained else "no rise",
                    round(fall, 1), round(rise, 1), round(step, 1)))
    d = pd.DataFrame(out, columns=["cond", "id", "n_f0", "final", "fall_st", "rise_st", "max_step_st"])
    d.to_csv(RES / "t3_contour_relaxed.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
