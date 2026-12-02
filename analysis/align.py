#!/usr/bin/env python
"""Forced alignment -> per-utterance TextGrids with a `target` tier.

Input : audio/24k/{condition}/{id}.wav  + stimuli/sentences.tsv
Output: analysis/textgrids/{condition}/{id}.TextGrid  (tiers: words, phones, target)
        analysis/textgrids/align_report.csv           (one row per utterance)

The `target` tier holds exactly one labelled interval (label = sentences.tsv `target`):
  unit=cog   -> the syllable-initial fricative (/ʂ/ or /s/) of the target syllable
  unit=tone3 -> the rhyme (final, incl. medial glide) of the utterance-final syllable

Two methods:
  mfa    (default) Montreal Forced Aligner 3.x, acoustic model `mandarin_mfa`,
         dictionary `mandarin_taiwan_mfa` (Han-character orthography, MFA IPA phone set).
         The transcript is written one Han character per "word", so word i = syllable i.
  manual fallback when MFA is unavailable: speech span from intensity, syllables split
         evenly. Boundaries are only a starting point; they MUST be corrected in Praat.

Existing TextGrids in the output folder are never overwritten (they may already be
hand-corrected) unless --overwrite is given.

Examples
  python analysis/align.py                      # both conditions, MFA
  python analysis/align.py --method manual      # no MFA
  python analysis/align.py --conditions clone --overwrite
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONDITIONS, PROJECT_ROOT, Interval, han_chars, load_sentences,  # noqa: E402
                    parse_target, read_textgrid, target_char_index, write_textgrid)

TONE_MARKS = set("˥˦˧˨˩")
GLIDES = {"j", "w", "ɥ"}
SILENCE = {"", "sil", "sp", "spn", "<eps>"}
EXPECTED_FRIC = {"sh": "ʂ", "s": "s"}


def is_initial_consonant(phone: str) -> bool:
    return not (set(phone) & TONE_MARKS) and phone not in GLIDES and phone not in SILENCE


# --------------------------------------------------------------------------
# target interval from word/phone tiers
# --------------------------------------------------------------------------
def find_target(row: dict, words: list[Interval], phones: list[Interval]) -> tuple[Interval, str, str]:
    """Return (target interval, phones used, warning)."""
    chars = han_chars(row["text"])
    k = target_char_index(row)
    spoken = [w for w in words if w.text.strip() and w.text not in SILENCE]
    warn = []
    if chars.count(row["target_char"]) > 1 and row["unit"] == "cog":
        warn.append(f"target_char occurs {chars.count(row['target_char'])}x; used first")
    if len(spoken) != len(chars):
        raise ValueError(f"{len(spoken)} aligned words vs {len(chars)} characters")
    w = spoken[k]
    if w.text != chars[k]:
        warn.append(f"word {w.text!r} != char {chars[k]!r}")
    ph = [p for p in phones if p.xmin >= w.xmin - 1e-6 and p.xmax <= w.xmax + 1e-6 and p.text not in SILENCE]
    if not ph:
        raise ValueError(f"no phones inside word {w.text!r} (OOV/spn?)")
    if row["unit"] == "cog":
        first = ph[0]
        exp = EXPECTED_FRIC.get(parse_target(row["target"])[0])
        if exp and first.text != exp:
            warn.append(f"first phone {first.text!r}, expected {exp!r}")
        return Interval(first.xmin, first.xmax, row["target"]), first.text, "; ".join(warn)
    # tone3: rhyme = everything after the initial consonant(s)
    j = 0
    while j < len(ph) - 1 and is_initial_consonant(ph[j].text):
        j += 1
    rhyme = ph[j:]
    return (Interval(rhyme[0].xmin, rhyme[-1].xmax, row["target"]),
            " ".join(p.text for p in rhyme), "; ".join(warn))


# --------------------------------------------------------------------------
# MFA
# --------------------------------------------------------------------------
def mfa_exe() -> str:
    exe = shutil.which("mfa")
    if not exe:
        raise RuntimeError("`mfa` not on PATH (activate the `phon` env, or use --method manual)")
    return exe


# Characters missing from (or ambiguous in) the MFA dictionaries, checked 2026-11-18 against
# mandarin_taiwan_mfa / mandarin_china_mfa (MFA 3.4.4). An entry here REPLACES dictionary entries.
# More can be added in analysis/extra_dict.tsv (char<TAB>phones, MFA phone set).
SUPPLEMENT = {
    "沙": ["ʂ a˥"],        # not in Taiwan dict; China dict also lists s w o˥ (莎 reading)
    "酥": ["s u˥"],        # missing from both
    "糯": ["n w o˥˩"],     # missing from both (cf. 诺 n w o˥˩)
    "鉛": ["tɕʰ e˥ n"],    # missing from both (cf. 千 / 铅)
}


def mfa_dict_path(name: str) -> Path | None:
    p = Path(name)
    if p.exists():
        return p
    root = Path(os.environ.get("MFA_ROOT_DIR", Path.home() / "Documents" / "MFA"))
    hits = sorted((root / "pretrained_models" / "dictionary").glob(f"{name}*.dict"))
    return hits[0] if hits else None


def load_lexicon(name: str, chars: set[str]) -> dict[str, list[str]]:
    lex: dict[str, list[str]] = {}
    if not name:
        return lex
    p = mfa_dict_path(name)
    if p is None:
        raise RuntimeError(f"MFA dictionary {name!r} not found (mfa model download dictionary {name})")
    for ln in open(p, encoding="utf-8"):
        f = ln.rstrip("\n").split("\t")
        if len(f) >= 2 and f[0] in chars and f[-1] not in lex.setdefault(f[0], []):
            lex[f[0]].append(f[-1])
    return lex


def build_dictionary(chars: set[str], args, out: Path) -> tuple[Path, list[str]]:
    """Per-character lexicon: overrides (SUPPLEMENT + extra_dict.tsv) > primary > fallback dict."""
    primary = load_lexicon(args.dictionary, chars)
    fallback = load_lexicon(args.fallback_dictionary, chars)
    override = {c: list(v) for c, v in SUPPLEMENT.items()}
    extra = PROJECT_ROOT / "analysis" / "extra_dict.tsv"
    if extra.exists():
        user: dict[str, list[str]] = {}
        for ln in open(extra, encoding="utf-8"):
            if ln.strip() and not ln.startswith("#"):
                c, ph = ln.rstrip("\n").split("\t", 1)
                user.setdefault(c, []).append(ph.strip())
        override.update(user)
    lex, rows, missing = {}, [], []
    for c in sorted(chars):
        for name, d in (("override", override), (args.dictionary, primary), (args.fallback_dictionary, fallback)):
            if c in d:
                lex[c] = d[c]
                rows.append(f"{c}\t{name}\t{' | '.join(d[c])}")
                break
        else:
            missing.append(c)
    if missing:
        raise RuntimeError(f"characters with no pronunciation: {missing}; add them to {extra} "
                           "(char<TAB>phones in the MFA phone set; see analysis/test/dict_lookup.py)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{c}\t{ph}\n" for c in sorted(lex) for ph in lex[c]), encoding="utf-8")
    n_other = sum("\t" + args.dictionary + "\t" not in r for r in rows)
    print(f"[align] lexicon: {len(lex)} characters, {n_other} from fallback/override -> {out}")
    return out, rows


def run_mfa(todo: list[tuple[str, dict, Path]], args) -> dict[tuple[str, str], Path]:
    """Align all (condition, row, wav) in one MFA run; speakers = conditions."""
    work = Path(args.work_dir)
    corpus, out = work / "corpus", work / "aligned"
    chars = {c for _, row, _ in todo for c in han_chars(row["text"])}
    lexicon, rows = build_dictionary(chars, args, work / "lang2091.dict")
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "lexicon_used.tsv").write_text("char\tsource\tpronunciations\n" + "\n".join(rows) + "\n",
                                               encoding="utf-8")
    shutil.rmtree(corpus, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)
    for cond, row, wav in todo:
        d = corpus / cond
        d.mkdir(parents=True, exist_ok=True)
        stem = f"{cond}__{row['id']}"
        dst = d / f"{stem}.wav"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(wav.resolve(), dst)
        (d / f"{stem}.lab").write_text(" ".join(han_chars(row["text"])) + "\n", encoding="utf-8")
    cfg = work / "align_config.yaml"  # MFA 3.4 takes beam settings from a config file, not CLI flags
    cfg.write_text(f"beam: {args.beam}\nretry_beam: {args.retry_beam}\n", encoding="utf-8")
    cmd = [mfa_exe(), "align", "--clean", "--overwrite", "--single_speaker" if args.single_speaker else None,
           "-j", str(args.jobs), "--config_path", str(cfg),
           "--no_tokenization",  # transcript is already one Han character per word

           "--output_format", "long_textgrid",
           str(corpus), str(lexicon), args.acoustic_model, str(out)]
    cmd = [c for c in cmd if c]
    print("[align] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    found = {p.stem: p for p in out.rglob("*.TextGrid")}
    res = {}
    for cond, row, _ in todo:
        p = found.get(f"{cond}__{row['id']}")
        if p:
            res[(cond, row["id"])] = p
    return res


# --------------------------------------------------------------------------
# manual fallback: intensity-based speech span, equal syllable split
# --------------------------------------------------------------------------
def manual_tiers(row: dict, wav: Path) -> tuple[list[Interval], list[Interval]]:
    import numpy as np
    import parselmouth

    snd = parselmouth.Sound(str(wav))
    inten = snd.to_intensity(minimum_pitch=75.0)
    v = inten.values[0]
    t = inten.xs()
    on = np.where(v > v.max() - 25.0)[0]
    a, b = (float(t[on[0]]), float(t[on[-1]])) if len(on) else (snd.xmin, snd.xmax)
    chars = han_chars(row["text"])
    edges = np.linspace(a, b, len(chars) + 1)
    words = [Interval(float(edges[i]), float(edges[i + 1]), c) for i, c in enumerate(chars)]
    phones = []
    for w in words:  # crude: 35 % initial + 65 % rhyme
        m = w.xmin + 0.35 * (w.xmax - w.xmin)
        phones += [Interval(w.xmin, m, "C?"), Interval(m, w.xmax, "V?˨˩˦")]
    return words, phones


def manual_target(row: dict, words: list[Interval]) -> Interval:
    w = words[target_char_index(row)]
    m = w.xmin + 0.35 * (w.xmax - w.xmin)
    if row["unit"] == "cog":
        return Interval(w.xmin, m, row["target"])
    return Interval(m, w.xmax, row["target"])


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sentences", default=str(PROJECT_ROOT / "stimuli" / "sentences.tsv"))
    ap.add_argument("--audio-root", default=str(PROJECT_ROOT / "audio" / "24k"),
                    help="folder containing {condition}/{id}.wav")
    ap.add_argument("--out-root", default=str(PROJECT_ROOT / "analysis" / "textgrids"))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--method", choices=["mfa", "manual"], default="mfa")
    ap.add_argument("--overwrite", action="store_true", help="replace existing (possibly hand-corrected) TextGrids")
    ap.add_argument("--dictionary", default="mandarin_taiwan_mfa")
    ap.add_argument("--fallback-dictionary", default="mandarin_china_mfa",
                    help="used for characters missing from --dictionary ('' to disable)")
    ap.add_argument("--acoustic-model", default="mandarin_mfa")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--beam", type=int, default=100)
    ap.add_argument("--retry-beam", type=int, default=400)
    ap.add_argument("--single-speaker", action="store_true", help="pass --single_speaker to MFA")
    ap.add_argument("--work-dir", default=None, help="MFA scratch dir (default: temp dir)")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--check-lexicon", action="store_true",
                    help="only build the lexicon for sentences.tsv, print non-primary entries, and exit")
    args = ap.parse_args()

    rows = load_sentences(args.sentences)
    for r in rows:
        target_char_index(r)  # fail early on target_char / text mismatches
    if args.check_lexicon:
        chars = {c for r in rows for c in han_chars(r["text"])}
        _, lrows = build_dictionary(chars, args, Path(tempfile.mkdtemp()) / "lexicon.dict")
        for r in lrows:
            if f"\t{args.dictionary}\t" not in r:
                print("  " + r)
        return 0
    out_root = Path(args.out_root)
    todo, skipped, missing = [], 0, []
    for cond in args.conditions:
        for row in rows:
            wav = Path(args.audio_root) / cond / f"{row['id']}.wav"
            dst = out_root / cond / f"{row['id']}.TextGrid"
            if not wav.exists():
                missing.append(str(wav))
                continue
            if dst.exists() and not args.overwrite:
                skipped += 1
                continue
            todo.append((cond, row, wav))
    if missing:
        print(f"[align] WARNING: {len(missing)} WAVs missing, e.g. {missing[:3]}", file=sys.stderr)
    print(f"[align] {len(todo)} to align, {skipped} existing TextGrids kept (use --overwrite to redo)")
    if not todo:
        return 0

    report_path = out_root / "align_report.csv"
    old = {}
    if report_path.exists():
        with open(report_path, encoding="utf-8") as f:
            old = {(r["condition"], r["id"]): r for r in csv.DictReader(f)}

    mfa_out: dict = {}
    tmp = None
    if args.method == "mfa":
        if args.work_dir is None:
            tmp = tempfile.mkdtemp(prefix="mfa_lang2091_")
            args.work_dir = tmp
        mfa_out = run_mfa(todo, args)

    n_ok = n_fail = 0
    for cond, row, wav in todo:
        import parselmouth
        dur = parselmouth.Sound(str(wav)).xmax
        rec = {"condition": cond, "id": row["id"], "unit": row["unit"], "target": row["target"],
               "method": args.method, "target_phones": "", "start": "", "end": "", "dur_ms": "",
               "status": "ok", "warning": ""}
        try:
            if args.method == "mfa":
                src = mfa_out.get((cond, row["id"]))
                if src is None:
                    raise ValueError("MFA produced no TextGrid (alignment failed; raise --beam or label manually)")
                tiers = read_textgrid(src)
                words, phones = tiers.get("words", []), tiers.get("phones", [])
                tgt, used, warn = find_target(row, words, phones)
            else:
                words, phones = manual_tiers(row, wav)
                tgt, used, warn = manual_target(row, words), "(manual guess)", "CHECK ALL BOUNDARIES"
            write_textgrid(out_root / cond / f"{row['id']}.TextGrid",
                           {"words": words, "phones": phones, "target": [tgt]}, 0.0, dur)
            rec.update(target_phones=used, start=f"{tgt.xmin:.4f}", end=f"{tgt.xmax:.4f}",
                       dur_ms=f"{1000 * (tgt.xmax - tgt.xmin):.1f}", warning=warn)
            if warn:
                rec["status"] = "check"
            n_ok += 1
        except Exception as e:  # keep going; report per utterance
            rec.update(status="FAILED", warning=str(e))
            n_fail += 1
            print(f"[align] {cond}/{row['id']}: FAILED: {e}", file=sys.stderr)
        old[(cond, row["id"])] = rec

    out_root.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8", newline="") as f:
        cols = list(next(iter(old.values())).keys())
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for k in sorted(old):
            wr.writerow(old[k])
    if tmp and not args.keep_work:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"[align] wrote {n_ok} TextGrids to {out_root}, {n_fail} failed; report: {report_path}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
