"""Shared helpers for the LANG2091 analysis pipeline.

Paths, the sentence table, TextGrid I/O, and small numeric helpers that more
than one script needs (end-rise, target parsing). Every script imports this.
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ANALYSIS_DIR.parent

CONDITIONS = ("reference", "clone")
CONDITION_COLORS = {"reference": "#2a78d6", "clone": "#eb6834"}  # blue / orange

# --- measurement parameters (cited in analysis/README.md; change here only) ---
SAMPLE_RATE = 24000
COG_WINDOW_S = 0.040          # middle 40 ms of the frication
COG_HIGHPASS_HZ = 100.0       # Praat "Filter (pass Hann band)": 100, 0 (Nyquist), smoothing 100
COG_HIGHPASS_SMOOTH_HZ = 100.0
COG_POWER = 2.0               # Praat "Get centre of gravity: 2"
COG_WINDOW_SHAPE = "Hamming"  # Praat "Extract part" window shape
PITCH_FLOOR_HZ = 50.0
PITCH_CEILING_HZ = 300.0
PITCH_TIME_STEP_S = 0.005
N_F0_POINTS = 10
END_RISE_THRESHOLD_ST = 1.5   # default boundary between [21] and [214]; student decision

HAN_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]")


# --------------------------------------------------------------------------
# Sentence table
# --------------------------------------------------------------------------
REQUIRED_COLUMNS = ("id", "text", "pinyin", "unit", "target", "target_char", "repetition")


def load_sentences(path: Path | str | None = None) -> list[dict]:
    path = Path(path) if path else PROJECT_ROOT / "stimuli" / "sentences.tsv"
    if not path.exists():
        raise FileNotFoundError(f"sentence table not found: {path}")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [
            {k.strip(): (v or "").strip() for k, v in r.items() if k is not None}
            for r in csv.DictReader((ln for ln in f if not ln.lstrip().startswith("#")), delimiter="\t")
        ]
    if not rows:
        raise ValueError(f"no rows in {path}")
    missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
    if missing:
        raise ValueError(f"{path} lacks columns {missing}; has {list(rows[0])}")
    ids = [r["id"] for r in rows]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"duplicate ids in {path}: {sorted(dup)}")
    for r in rows:
        if r["unit"] not in ("cog", "tone3"):
            raise ValueError(f"id {r['id']}: unit must be cog|tone3, got {r['unit']!r}")
    return rows


def han_chars(text: str) -> list[str]:
    """Han characters of a sentence, in order (punctuation, spaces, latin dropped)."""
    return HAN_RE.findall(text)


def target_char_index(row: dict) -> int:
    """0-based index (among Han characters) of the target syllable.

    cog   -> first occurrence of target_char (warns elsewhere if it occurs twice)
    tone3 -> the last Han character (utterance-final syllable)
    """
    chars = han_chars(row["text"])
    if row["unit"] == "tone3":
        idx = len(chars) - 1
        if row.get("target_char") and chars and chars[-1] != row["target_char"]:
            raise ValueError(
                f"id {row['id']}: tone3 target_char {row['target_char']!r} is not the final "
                f"character {chars[-1]!r} of {row['text']!r}")
        return idx
    tc = row["target_char"]
    if tc not in chars:
        raise ValueError(f"id {row['id']}: target_char {tc!r} not in text {row['text']!r}")
    return chars.index(tc)


def parse_target(target: str) -> tuple[str, str]:
    """'sh_a' -> ('sh', 'a'); 't3_final' -> ('t3', 'final')."""
    head, _, tail = target.partition("_")
    return head, tail


def fricative_ipa(head: str) -> str:
    return {"sh": "ʂ", "s": "s"}.get(head, head)


# --------------------------------------------------------------------------
# TextGrid I/O
# --------------------------------------------------------------------------
@dataclass
class Interval:
    xmin: float
    xmax: float
    text: str


def read_textgrid(path: Path | str) -> dict[str, list[Interval]]:
    """Read any TextGrid Praat can read (long/short text, UTF-8/UTF-16) via parselmouth.

    Returns {tier_name: [Interval, ...]} for interval tiers only.
    """
    import parselmouth
    from parselmouth.praat import call

    tg = parselmouth.read(str(path))
    tiers: dict[str, list[Interval]] = {}
    for t in range(1, int(call(tg, "Get number of tiers")) + 1):
        if not call(tg, "Is interval tier", t):
            continue
        name = call(tg, "Get tier name", t)
        n = int(call(tg, "Get number of intervals", t))
        tiers[name] = [
            Interval(call(tg, "Get start time of interval", t, i),
                     call(tg, "Get end time of interval", t, i),
                     call(tg, "Get label of interval", t, i))
            for i in range(1, n + 1)
        ]
    return tiers


def _fill_gaps(intervals: list[Interval], xmin: float, xmax: float) -> list[Interval]:
    """Sort, clip, and fill gaps with empty intervals so the tier tiles [xmin, xmax]."""
    out: list[Interval] = []
    t = xmin
    for iv in sorted(intervals, key=lambda i: i.xmin):
        a, b = max(iv.xmin, t), min(iv.xmax, xmax)
        if b - a <= 1e-9:
            continue
        if a - t > 1e-9:
            out.append(Interval(t, a, ""))
        out.append(Interval(a, b, iv.text))
        t = b
    if xmax - t > 1e-9:
        out.append(Interval(t, xmax, ""))
    return out


def write_textgrid(path: Path | str, tiers: dict[str, list[Interval]], xmin: float, xmax: float) -> None:
    """Write a UTF-8 long-format TextGrid (Praat reads it directly)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def q(s: str) -> str:
        return '"' + s.replace('"', '""') + '"'

    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "",
             f"xmin = {xmin}", f"xmax = {xmax}", "tiers? <exists> ", f"size = {len(tiers)}", "item []: "]
    for k, (name, ivs) in enumerate(tiers.items(), 1):
        ivs = _fill_gaps(ivs, xmin, xmax)
        lines += [f"    item [{k}]:", '        class = "IntervalTier" ', f"        name = {q(name)} ",
                  f"        xmin = {xmin} ", f"        xmax = {xmax} ",
                  f"        intervals: size = {len(ivs)} "]
        for j, iv in enumerate(ivs, 1):
            lines += [f"        intervals [{j}]:", f"            xmin = {iv.xmin} ",
                      f"            xmax = {iv.xmax} ", f"            text = {q(iv.text)} "]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def target_interval(tiers: dict[str, list[Interval]], path: Path | str = "") -> Interval:
    """The single labelled interval of the `target` tier (raises if not exactly one)."""
    if "target" not in tiers:
        raise ValueError(f"{path}: no 'target' tier (tiers: {list(tiers)})")
    labelled = [iv for iv in tiers["target"] if iv.text.strip()]
    if len(labelled) != 1:
        raise ValueError(f"{path}: target tier must have exactly one labelled interval, "
                         f"found {len(labelled)}: {[iv.text for iv in labelled]}")
    return labelled[0]


# --------------------------------------------------------------------------
# Numeric helpers
# --------------------------------------------------------------------------
def hz_to_st(f: np.ndarray | float, ref_hz: float) -> np.ndarray:
    return 12.0 * np.log2(np.asarray(f, dtype=float) / ref_hz)


def end_rise(st_values) -> tuple[float, bool]:
    """End-point rise of a Tone 3 contour, in semitones.

    end_rise = (last defined point) - (minimum over defined points).
    Returns (value, last_point_defined). value is NaN if < 2 defined points.
    A value near 0 = low-falling [21]; clearly positive = dipping [214].
    """
    v = np.asarray(st_values, dtype=float)
    ok = ~np.isnan(v)
    if ok.sum() < 2:
        return math.nan, bool(ok[-1]) if len(v) else False
    last = v[ok][-1]
    return float(last - np.nanmin(v)), bool(ok[-1])


def st_columns(n: int = N_F0_POINTS) -> list[str]:
    return [f"st_{i:02d}" for i in range(1, n + 1)]


def hz_columns(n: int = N_F0_POINTS) -> list[str]:
    return [f"f0_{i:02d}" for i in range(1, n + 1)]
