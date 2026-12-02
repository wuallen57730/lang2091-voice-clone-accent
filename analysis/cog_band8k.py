#!/usr/bin/env python
"""Supplementary CoG check restricted to 100-8000 Hz.

Why: CosyVoice 2 predicts 80-band mel spectra with fmax = 8000 Hz
(feat_extractor in cosyvoice2.yaml), so energy above 8 kHz in the clones is produced by the
HiFT vocoder alone. Re-measuring CoG below 8 kHz shows which reference-clone differences exist
in the band the language model and flow-matching stages actually model.
Post hoc: added after the main results, prompted by a review.

Same windows as analysis/results/cog.csv (seg_start/seg_end, Hamming, power 2); the only change
is the filter: Filter (pass Hann band) 100-8000 Hz, smoothing 100 Hz, instead of 100 Hz high-pass.
Output: analysis/results/cog_band8k.csv and a printed summary of mean /s/ - /ʂ/ distances.
"""
import sys
from pathlib import Path

import pandas as pd
import parselmouth as pm
from parselmouth.praat import call

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COG_HIGHPASS_HZ, COG_HIGHPASS_SMOOTH_HZ, COG_POWER, COG_WINDOW_SHAPE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "analysis" / "results"
LOWPASS_HZ = 8000.0


def main():
    cog = pd.read_csv(RES / "cog.csv")
    rows = []
    for _, r in cog.iterrows():
        snd = pm.Sound(str(ROOT / "audio" / "24k" / r.condition / f"{r.id}.wav"))
        bp = call(snd, "Filter (pass Hann band)", COG_HIGHPASS_HZ, LOWPASS_HZ, COG_HIGHPASS_SMOOTH_HZ)
        part = call(bp, "Extract part", r.seg_start, r.seg_end, COG_WINDOW_SHAPE, 1.0, "no")
        spec = call(part, "To Spectrum", "yes")
        rows.append({"condition": r.condition, "id": r.id, "target": r.target,
                     "repetition": r.repetition, "cog_full_hz": r.cog_hz,
                     "cog_8k_hz": call(spec, "Get centre of gravity", COG_POWER)})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "cog_band8k.csv", index=False, float_format="%.1f")

    d["fric"] = d.target.str.split("_").str[0]     # sh / s
    d["vowel"] = d.target.str.split("_").str[1]    # a / u
    m = d.groupby(["vowel", "fric", "condition"])[["cog_full_hz", "cog_8k_hz"]].mean().round(0)
    print(m.to_string())
    print("\nMean /s/ - /ʂ/ distance (Hz)")
    for v in ("a", "u"):
        for c in [c for c in ("reference", "clone", "clone_prompt2") if c in set(d.condition)]:
            full = m.loc[(v, "s", c), "cog_full_hz"] - m.loc[(v, "sh", c), "cog_full_hz"]
            low = m.loc[(v, "s", c), "cog_8k_hz"] - m.loc[(v, "sh", c), "cog_8k_hz"]
            print(f"  before /{v}/ {c:9s}: full band {full:6.0f}   below 8 kHz {low:6.0f}")


if __name__ == "__main__":
    main()
