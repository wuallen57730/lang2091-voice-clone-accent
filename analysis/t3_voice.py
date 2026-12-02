#!/usr/bin/env python
"""Unit 2 voice-source measures for sentence-final Tone 3 (pulse-based, creak-aware).

Why: the reference speaker's final Tone 3 is mostly creaky. Praat's default pitch
settings return mostly undefined values, and relaxed settings jump between ~45 Hz
and ~100 Hz. So instead of one automatic "end rise" from a 10-point contour, this
script reports several measures that stay interpretable under creak.

Rules were fixed on 2026-11-28 BEFORE looking at any clone output.

Input : audio/24k/{condition}/{id}.wav, analysis/textgrids/{condition}/{id}.TextGrid
        (tier `target` = rhyme of the final syllable), sentence list TSV (unit == tone3)
Output: analysis/results/t3_voice.csv (one row per token)

Per token
  1. Rhyme = TextGrid `target` interval. Its end is trimmed to the last 5 ms frame whose
     intensity is within 25 dB of the rhyme's maximum (forced alignment often adds
     trailing near-silence; pulse detection is unreliable in creak, so intensity is used).
  2. Glottal pulses: To PointProcess (periodic, cc), 30-300 Hz. Pulse-to-pulse
     intervals <= 33.3 ms (>= 30 Hz) give per-period F0 = 1/interval; longer
     intervals count as gaps.
  3. untrackable_pct: share of 5 ms frames in the trimmed rhyme where the official
     tracker (To Pitch (ac), floor 50 Hz, ceiling 300 Hz, voicing threshold 0.45)
     returns undefined. High values = creaky / irregular phonation.
  4. jitter_local (Praat, 0.0001-0.033 s, factor 1.3) over the trimmed rhyme.
  5. f0_onset = median of the first 3 periods, f0_min = minimum of the 3-period
     running median, f0_end = median of the last 3 periods (Hz).
     fall_st = 12*log2(onset/min); end_rise_st = 12*log2(end/min).
  6. final_rise = end_rise_st >= 1.5 st AND the last 3 periods lie in the last 40 %
     of the trimmed rhyme. Contour label: "fall-rise" if final_rise else "fall"
     (or "level" if fall_st < 1.5 and no final rise; "n/a" if < 6 periods).
Every token should still be checked by eye (waveform + spectrogram); the figure
script marks pulses for that.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call

ROOT = Path(__file__).resolve().parent.parent


def target_interval(tg_path):
    tg = call("Read from file", str(tg_path))
    n_tiers = call(tg, "Get number of tiers")
    tier = next(t for t in range(1, n_tiers + 1) if call(tg, "Get tier name", t) == "target")
    for j in range(1, call(tg, "Get number of intervals", tier) + 1):
        if call(tg, "Get label of interval", tier, j).strip():
            return call(tg, "Get start time of interval", tier, j), call(tg, "Get end time of interval", tier, j)
    raise ValueError(f"no labelled target interval in {tg_path}")


def st(a, b):
    return float(12 * np.log2(a / b))


def measure(wav, tg):
    snd = parselmouth.Sound(str(wav))
    start, end = target_interval(tg)
    pp = call(snd, "To PointProcess (periodic, cc)", 30, 300)
    n = call(pp, "Get number of points")
    pulses = np.array([call(pp, "Get time from index", i) for i in range(1, n + 1)])
    pulses = pulses[(pulses >= start) & (pulses <= end)]
    inten = snd.to_intensity(minimum_pitch=40, time_step=0.005)
    tt = np.arange(start, end, 0.005)
    db = np.array([inten.get_value(t) for t in tt])
    loud = np.where(db >= np.nanmax(db) - 25)[0]
    end_trim = min(end, tt[loud[-1]] + 0.005) if len(loud) else end
    pulses = pulses[pulses <= end_trim]

    row = dict(rime_start=round(start, 3), rime_end_mfa=round(end, 3), rime_end=round(end_trim, 3),
               rime_ms=round((end_trim - start) * 1000), n_pulses=len(pulses))

    pitch = call(snd, "To Pitch (ac)", 0.005, 50, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 300)
    frames = np.arange(start, end_trim, 0.005)
    undef = [np.isnan(pitch.get_value_at_time(t)) for t in frames]
    row["untrackable_pct"] = round(100 * float(np.mean(undef)), 1) if len(frames) else np.nan
    row["jitter_local_pct"] = round(100 * call(pp, "Get jitter (local)", start, end_trim, 0.0001, 0.033, 1.3), 2) \
        if len(pulses) > 3 else np.nan

    iv = np.diff(pulses)
    ok = iv <= 1 / 30
    f0 = 1 / iv[ok]
    tmid = (pulses[:-1] + iv / 2)[ok]
    row["n_periods"] = int(ok.sum())
    row["n_gaps"] = int((~ok).sum())
    if len(f0) < 6:
        row.update(f0_onset=np.nan, f0_min=np.nan, f0_end=np.nan, fall_st=np.nan, end_rise_st=np.nan,
                   final_rise="", contour="n/a")
        return row
    run = np.array([np.median(f0[max(0, i - 1):i + 2]) for i in range(len(f0))])
    onset, fmin, fend = np.median(f0[:3]), run.min(), np.median(f0[-3:])
    late = (tmid[-3] - start) / (end_trim - start) >= 0.6
    fall, rise = st(onset, fmin), st(fend, fmin)
    final_rise = rise >= 1.5 and late
    contour = "fall-rise" if final_rise else ("level" if fall < 1.5 else "fall")
    row.update(f0_onset=round(onset, 1), f0_min=round(fmin, 1), f0_end=round(fend, 1),
               fall_st=round(fall, 1), end_rise_st=round(rise, 1), final_rise=int(final_rise), contour=contour)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sentences", default="stimuli/sentences_final.tsv")
    ap.add_argument("--conditions", nargs="+", default=["reference", "clone"])
    ap.add_argument("--audio-root", default="audio/24k")
    ap.add_argument("--tg-root", default="analysis/textgrids")
    ap.add_argument("--out", default="analysis/results/t3_voice.csv")
    a = ap.parse_args()
    with open(ROOT / a.sentences, encoding="utf-8") as f:
        ids = [r["id"] for r in csv.DictReader(f, delimiter="\t") if r["unit"] == "tone3"]
    rows = []
    for cond in a.conditions:
        for i in ids:
            r = dict(condition=cond, id=i)
            r.update(measure(ROOT / a.audio_root / cond / f"{i}.wav", ROOT / a.tg_root / cond / f"{i}.TextGrid"))
            rows.append(r)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[t3_voice] {len(rows)} tokens -> {out}")


if __name__ == "__main__":
    main()
