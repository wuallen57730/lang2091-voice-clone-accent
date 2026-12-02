#!/usr/bin/env python
"""High-band energy check: is the clone's /s/ difference above 8 kHz a vocoder effect?

CosyVoice 2's flow-matching stage predicts mel spectra only up to 8 kHz (fmax 8000 in
cosyvoice2.yaml); the HiFT vocoder fills 8-12 kHz on its own. If the vocoder is responsible,
the clone should have relatively less 8-12 kHz energy not only in /s/ but across whole
utterances, independent of the sound being produced.

Measures (all files at 24 kHz, 100 Hz high-pass as in measure.py):
1. Per fricative (same middle-40-ms Hamming windows as cog.csv):
   hf_db = 10*log10(E[8-12 kHz] / E[0.1-8 kHz])
2. Per utterance LTAS: same ratio over all frames whose intensity is within 30 dB of the
   utterance peak (excludes silence), 20 ms Hamming frames, 10 ms hop.
Output: analysis/results/hf_energy_fricatives.csv, hf_energy_utterances.csv; summary printed.
Usage: python analysis/hf_energy.py [clone_dir_name ...]   (default: clone)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "analysis" / "results"
SR = 24000


def load(path):
    x, sr = sf.read(str(path))
    assert sr == SR, (path, sr)
    if x.ndim > 1:
        x = x.mean(axis=1)
    sos = butter(4, 100, btype="highpass", fs=SR, output="sos")
    return sosfiltfilt(sos, x)


def band_ratio_db(seg):
    w = np.hamming(len(seg))
    spec = np.abs(np.fft.rfft(seg * w)) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / SR)
    lo = spec[(f >= 100) & (f < 8000)].sum()
    hi = spec[(f >= 8000) & (f <= 12000)].sum()
    return 10 * np.log10(hi / lo)


def utterance_ratio_db(x):
    n, hop = int(0.02 * SR), int(0.01 * SR)
    frames = np.array([x[i:i + n] for i in range(0, len(x) - n, hop)])
    db = 10 * np.log10((frames ** 2).mean(axis=1) + 1e-12)
    keep = frames[db > db.max() - 30]
    w = np.hamming(n)
    spec = (np.abs(np.fft.rfft(keep * w, axis=1)) ** 2).mean(axis=0)
    f = np.fft.rfftfreq(n, 1 / SR)
    return 10 * np.log10(spec[(f >= 8000) & (f <= 12000)].sum() / spec[(f >= 100) & (f < 8000)].sum())


def main():
    clones = sys.argv[1:] or ["clone"]
    conds = ["reference"] + clones
    cog = pd.read_csv(RES / "cog.csv")
    cog = cog[cog.condition == "reference"]       # windows come from each condition's own row below
    allcog = pd.read_csv(RES / "cog.csv")
    fr, ut = [], []
    for cond in conds:
        d = ROOT / "audio" / "24k" / cond
        rows = allcog[allcog.condition == cond]
        if rows.empty:                              # e.g. a new clone set not yet in cog.csv
            continue
        for _, r in rows.iterrows():
            x = load(d / f"{r.id}.wav")
            seg = x[int(r.seg_start * SR):int(r.seg_end * SR)]
            fr.append({"condition": cond, "id": r.id, "target": r.target, "hf_db": band_ratio_db(seg)})
        for wav in sorted(d.glob("*.wav")):
            ut.append({"condition": cond, "id": wav.stem, "hf_db": utterance_ratio_db(load(wav))})
    fr, ut = pd.DataFrame(fr), pd.DataFrame(ut)
    fr.to_csv(RES / "hf_energy_fricatives.csv", index=False, float_format="%.2f")
    ut.to_csv(RES / "hf_energy_utterances.csv", index=False, float_format="%.2f")
    fr["fric"] = fr.target.str.split("_").str[0]
    print("Fricative 8-12 kHz vs 0.1-8 kHz energy (dB), mean [min, max]:")
    print(fr.groupby(["fric", "condition"]).hf_db.agg(["mean", "min", "max", "count"]).round(1).to_string())
    print("\nWhole-utterance LTAS 8-12 kHz vs 0.1-8 kHz (dB):")
    print(ut.groupby("condition").hf_db.agg(["mean", "min", "max", "count"]).round(1).to_string())
    for c in clones:
        if c not in set(fr.condition):
            continue
        a = fr[fr.condition == "reference"].set_index("id").hf_db
        b = fr[fr.condition == c].set_index("id").hf_db
        print(f"\n{c}: fricative pairs with less high-band energy than reference: "
              f"{int((b < a.reindex(b.index)).sum())} of {len(b)}")
        a = ut[ut.condition == "reference"].set_index("id").hf_db
        b = ut[ut.condition == c].set_index("id").hf_db
        print(f"{c}: utterances with less high-band energy than reference: "
              f"{int((b < a.reindex(b.index)).sum())} of {len(b)}")


if __name__ == "__main__":
    main()
