#!/usr/bin/env python
"""Measure CoG (Unit 1) and Tone 3 F0 contours (Unit 2) from 24 kHz audio + TextGrids.

Input : audio/24k/{condition}/{id}.wav, analysis/textgrids/{condition}/{id}.TextGrid (tier `target`)
Output: analysis/results/cog.csv, analysis/results/f0_tone3.csv

CoG (Praat definitions, run through parselmouth = Praat's own code):
  1. whole file: Filter (pass Hann band): 100, 0, 100        (100 Hz high-pass)
  2. Extract part: mid-20 ms .. mid+20 ms, "Hamming", 1, "no"   (middle 40 ms of the target interval)
  3. To Spectrum: "yes";  Get centre of gravity: 2               (also SD, skewness, kurtosis, power 2)
  Intervals shorter than 40 ms: the whole interval is used and `short_interval` = 1.

F0:
  To Pitch (ac): time step 0.005 s, floor 50 Hz, ceiling 300 Hz, other settings Praat defaults.
  10 time-normalised points at the centres of 10 equal slices of the rhyme
  (t_i = start + (i - 0.5)/10 * duration); value = Get value at time (linear interpolation).
  Unvoiced/undefined points stay NaN and are counted in n_undefined (typical of creak);
  n_jump counts steps > 6 st between successive defined points (octave errors), as in
  praat/f0_tone3.praat. All parameters match praat/cog.praat and praat/f0_tone3.praat.
  Semitones: st = 12 * log2(f0 / ref_hz). ref_hz (--st-ref):
     condition (default) median F0 of all voiced frames of all utterances of that condition
     reference           the reference speaker's median, used for both conditions
     <number>            a fixed value in Hz
  Optional per-token pitch settings: analysis/pitch_overrides.tsv
  (columns condition, id, pitch_floor, pitch_ceiling) for tokens with octave errors.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONDITIONS, COG_HIGHPASS_HZ, COG_HIGHPASS_SMOOTH_HZ, COG_POWER,  # noqa: E402
                    COG_WINDOW_S, COG_WINDOW_SHAPE, N_F0_POINTS, PITCH_CEILING_HZ, PITCH_FLOOR_HZ,
                    PITCH_TIME_STEP_S, PROJECT_ROOT, SAMPLE_RATE, end_rise, hz_columns, hz_to_st,
                    load_sentences, read_textgrid, st_columns, target_interval)


def load_sound(path: Path) -> parselmouth.Sound:
    snd = parselmouth.Sound(str(path))
    if snd.n_channels > 1:
        snd = snd.convert_to_mono()
    if round(snd.sampling_frequency) != SAMPLE_RATE:
        print(f"[measure] WARNING {path}: {snd.sampling_frequency:.0f} Hz, expected {SAMPLE_RATE}",
              file=sys.stderr)
    return snd


def measure_cog(snd: parselmouth.Sound, a: float, b: float) -> dict:
    hp = call(snd, "Filter (pass Hann band)", COG_HIGHPASS_HZ, 0.0, COG_HIGHPASS_SMOOTH_HZ)
    short = (b - a) < COG_WINDOW_S
    if short:
        s, e = a, b
    else:
        mid = 0.5 * (a + b)
        s, e = mid - COG_WINDOW_S / 2, mid + COG_WINDOW_S / 2
    part = call(hp, "Extract part", s, e, COG_WINDOW_SHAPE, 1.0, "no")
    spec = call(part, "To Spectrum", "yes")
    return {
        "seg_start": s, "seg_end": e, "short_interval": int(short),
        "cog_hz": call(spec, "Get centre of gravity", COG_POWER),
        "sd_hz": call(spec, "Get standard deviation", COG_POWER),
        "skewness": call(spec, "Get skewness", COG_POWER),
        "kurtosis": call(spec, "Get kurtosis", COG_POWER),
    }


def make_pitch(snd: parselmouth.Sound, floor: float, ceiling: float) -> parselmouth.Pitch:
    return snd.to_pitch_ac(time_step=PITCH_TIME_STEP_S, pitch_floor=floor, pitch_ceiling=ceiling)


def f0_points(pitch: parselmouth.Pitch, a: float, b: float, n: int = N_F0_POINTS) -> np.ndarray:
    ts = a + (np.arange(1, n + 1) - 0.5) / n * (b - a)
    return np.array([pitch.get_value_at_time(float(t)) for t in ts], dtype=float)


def voiced_frames(pitch: parselmouth.Pitch) -> np.ndarray:
    f = pitch.selected_array["frequency"]
    return f[f > 0]


def load_overrides(path: Path) -> dict:
    if not path.exists():
        return {}
    df = pd.read_csv(path, sep="\t", comment="#")
    return {(r.condition, str(r.id)): (float(r.pitch_floor), float(r.pitch_ceiling)) for r in df.itertuples()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sentences", default=str(PROJECT_ROOT / "stimuli" / "sentences.tsv"))
    ap.add_argument("--audio-root", default=str(PROJECT_ROOT / "audio" / "24k"))
    ap.add_argument("--tg-root", default=str(PROJECT_ROOT / "analysis" / "textgrids"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "analysis" / "results"))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--st-ref", default="condition", help="condition | reference | <Hz>")
    ap.add_argument("--pitch-floor", type=float, default=PITCH_FLOOR_HZ)
    ap.add_argument("--pitch-ceiling", type=float, default=PITCH_CEILING_HZ)
    ap.add_argument("--overrides", default=str(PROJECT_ROOT / "analysis" / "pitch_overrides.tsv"))
    args = ap.parse_args()

    rows = load_sentences(args.sentences)
    overrides = load_overrides(Path(args.overrides))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cog_rows, f0_rows, problems = [], [], []
    frames_by_cond: dict[str, list[np.ndarray]] = {c: [] for c in args.conditions}
    for cond in args.conditions:
        for row in rows:
            wav = Path(args.audio_root) / cond / f"{row['id']}.wav"
            tgp = Path(args.tg_root) / cond / f"{row['id']}.TextGrid"
            if not wav.exists() or not tgp.exists():
                problems.append(f"{cond}/{row['id']}: missing {'wav' if not wav.exists() else 'TextGrid'}")
                continue
            snd = load_sound(wav)
            floor, ceil = overrides.get((cond, row["id"]), (args.pitch_floor, args.pitch_ceiling))
            pitch = make_pitch(snd, floor, ceil)
            frames_by_cond[cond].append(voiced_frames(pitch))
            try:
                tgt = target_interval(read_textgrid(tgp), tgp)
            except ValueError as e:
                problems.append(str(e))
                continue
            if tgt.text != row["target"]:
                problems.append(f"{tgp}: target label {tgt.text!r} != sentences.tsv {row['target']!r} (used tsv)")
            base = {"condition": cond, "id": row["id"], "target": row["target"],
                    "repetition": row["repetition"], "start": tgt.xmin, "end": tgt.xmax,
                    "dur_ms": 1000 * (tgt.xmax - tgt.xmin)}
            if row["unit"] == "cog":
                cog_rows.append({**base, **measure_cog(snd, tgt.xmin, tgt.xmax)})
            else:
                hz = f0_points(pitch, tgt.xmin, tgt.xmax)
                f0_rows.append({**base, "pitch_floor": floor, "pitch_ceiling": ceil,
                                **dict(zip(hz_columns(), hz)),
                                "n_undefined": int(np.isnan(hz).sum())})

    # semitone reference
    med = {c: (float(np.median(np.concatenate(v))) if v and np.concatenate(v).size else math.nan)
           for c, v in frames_by_cond.items()}
    if args.st_ref == "condition":
        ref = med
    elif args.st_ref == "reference":
        if "reference" not in med:
            sys.exit("--st-ref reference needs the reference condition")
        ref = {c: med["reference"] for c in med}
    else:
        ref = {c: float(args.st_ref) for c in med}
    for r in f0_rows:
        r["ref_hz"] = ref[r["condition"]]
        r["st_ref_mode"] = args.st_ref
        st = hz_to_st(np.array([r[c] for c in hz_columns()]), r["ref_hz"])
        r.update(dict(zip(st_columns(), st)))
        er, last_ok = end_rise(st)
        defined = st[~np.isnan(st)]
        # same rule as praat/f0_tone3.praat: > 6 st from the previous defined point = likely octave error
        r["n_jump"] = int((np.abs(np.diff(defined)) > 6).sum()) if defined.size > 1 else 0
        r["end_rise_st"] = er
        r["last_point_defined"] = int(last_ok)

    cog_df = pd.DataFrame(cog_rows)
    f0_df = pd.DataFrame(f0_rows)
    if not f0_df.empty:
        lead = ["condition", "id", "target", "repetition", "start", "end", "dur_ms", "ref_hz", "st_ref_mode"]
        tail = ["n_undefined", "n_jump", "end_rise_st", "last_point_defined", "pitch_floor", "pitch_ceiling"]
        f0_df = f0_df[lead + st_columns() + hz_columns() + tail]
    cog_df.to_csv(out / "cog.csv", index=False, float_format="%.4f", quoting=csv.QUOTE_MINIMAL)
    f0_df.to_csv(out / "f0_tone3.csv", index=False, float_format="%.4f")
    (out / "median_f0.csv").write_text(
        "condition,median_f0_hz\n" + "".join(f"{c},{v:.2f}\n" for c, v in med.items()), encoding="utf-8")

    print(f"[measure] cog.csv: {len(cog_df)} tokens; f0_tone3.csv: {len(f0_df)} tokens; "
          f"median F0 " + ", ".join(f"{c}={v:.1f} Hz" for c, v in med.items()))
    if not f0_df.empty and f0_df["n_undefined"].gt(0).any():
        bad = f0_df[f0_df["n_undefined"] > 0]
        print(f"[measure] {len(bad)} Tone 3 tokens have undefined F0 points (creak?): "
              + ", ".join(f"{a}/{b}({n})" for a, b, n in bad[["condition", "id", "n_undefined"]].values))
    if not f0_df.empty and f0_df["n_jump"].gt(0).any():
        bad = f0_df[f0_df["n_jump"] > 0]
        print(f"[measure] {len(bad)} Tone 3 tokens have >6 st jumps (octave error? check, maybe add to "
              "pitch_overrides.tsv): " + ", ".join(f"{a}/{b}" for a, b in bad[["condition", "id"]].values))
    for p in problems:
        print(f"[measure] WARNING {p}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
