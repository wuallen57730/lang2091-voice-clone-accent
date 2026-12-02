#!/usr/bin/env python3
"""Resample every WAV in a folder to 24 kHz, mono, 16-bit PCM.

Usage
-----
    python3 scripts/resample.py audio/reference          # -> audio/24k/reference/<same names>.wav
    python3 scripts/resample.py audio/clone              # -> audio/24k/clone/<same names>.wav
    python3 scripts/resample.py audio/clone --out /some/dir
    python3 scripts/resample.py audio/24k/clone --check  # print sample rate / channels / duration only

Output layout
-------------
By default the output folder is  <project>/audio/24k/<name of the input folder>/,
so reference and clone files can share the same file names (e.g. cog_sha_01_r1.wav)
without overwriting each other. This matches analysis/measure.py, which reads
audio/24k/{condition}/{id}.wav. File names are kept unchanged.

Processing (identical for both conditions, so CoG is comparable)
-----------------------------------------------------------------
1. Down-mix to mono by averaging all channels with equal weights.
2. Resample to 24 000 Hz with a high-quality band-limited resampler
   (ffmpeg backend: SoX resampler "soxr", precision 28 bit;
    scipy backend: scipy.signal.resample_poly, Kaiser window, beta 5.0).
   Content above 12 kHz (the new Nyquist) is removed by the anti-aliasing filter.
3. Write 16-bit PCM WAV (triangular dither when reducing bit depth).
No loudness normalisation, no noise reduction, no trimming.

Backends
--------
* ffmpeg (default if `ffmpeg` and `ffprobe` are on PATH and ffmpeg was built with libsoxr).
  Needs no Python packages.
* scipy  (fallback, or --backend scipy): needs numpy, scipy, soundfile
  -> see scripts/requirements.txt. Install them in a virtual environment, not system-wide:
       python3 -m venv .venv && . .venv/bin/activate && pip install -r scripts/requirements.txt
--check uses ffprobe if available, otherwise soundfile, otherwise the stdlib `wave` module
(PCM WAV only).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

TARGET_SR = 24000
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- info
def probe(path: Path) -> dict:
    """Return {sr, channels, duration, fmt} for one audio file."""
    if shutil.which("ffprobe"):
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate,channels,codec_name,sample_fmt,bits_per_sample:format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, check=True)
        j = json.loads(r.stdout)
        s = j["streams"][0]
        return {"sr": int(s["sample_rate"]), "channels": int(s["channels"]),
                "duration": float(j["format"]["duration"]),
                "fmt": f'{s.get("codec_name", "?")}/{s.get("sample_fmt", "?")}'}
    try:
        import soundfile as sf
        i = sf.info(str(path))
        return {"sr": i.samplerate, "channels": i.channels, "duration": i.duration, "fmt": i.subtype}
    except ImportError:
        with wave.open(str(path), "rb") as w:
            return {"sr": w.getframerate(), "channels": w.getnchannels(),
                    "duration": w.getnframes() / w.getframerate(), "fmt": f"pcm{8 * w.getsampwidth()}"}


def check(folder: Path) -> int:
    wavs = sorted(folder.glob("*.wav"))
    if not wavs:
        print(f"no .wav files in {folder}", file=sys.stderr)
        return 1
    print(f"{'file':40s} {'sr_hz':>7s} {'ch':>3s} {'dur_s':>8s}  format")
    bad = 0
    for p in wavs:
        try:
            i = probe(p)
        except Exception as e:  # unreadable file
            print(f"{p.name:40s}  ERROR {e}")
            bad += 1
            continue
        flag = "" if (i["sr"] == TARGET_SR and i["channels"] == 1) else "   <-- not 24 kHz mono"
        print(f"{p.name:40s} {i['sr']:7d} {i['channels']:3d} {i['duration']:8.3f}  {i['fmt']}{flag}")
    print(f"{len(wavs)} files, {bad} unreadable")
    return 1 if bad else 0


# ------------------------------------------------------------------ resampling
def ffmpeg_has_soxr() -> bool:
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        return False
    r = subprocess.run(["ffmpeg", "-hide_banner", "-buildconf"], capture_output=True, text=True)
    return "--enable-libsoxr" in (r.stdout + r.stderr)


def resample_ffmpeg(src: Path, dst: Path) -> None:
    n_ch = probe(src)["channels"]
    # equal-weight average of all channels (explicit, so ffmpeg's default down-mix matrix is not used)
    w = 1.0 / n_ch
    pan = "pan=mono|c0=" + "+".join(f"{w:.6f}*c{k}" for k in range(n_ch))
    af = f"{pan},aresample={TARGET_SR}:resampler=soxr:precision=28:osf=s16:dither_method=triangular"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
         "-af", af, "-ar", str(TARGET_SR), "-ac", "1", "-c:a", "pcm_s16le",
         "-map_metadata", "-1", str(dst)],
        check=True)


def resample_scipy(src: Path, dst: Path) -> None:
    from math import gcd

    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(str(src), dtype="float64", always_2d=True)
    x = x.mean(axis=1)                                   # equal-weight mono down-mix
    if sr != TARGET_SR:
        g = gcd(sr, TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g, window=("kaiser", 5.0))
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        print(f"  WARNING {src.name}: peak {peak:.3f} > 1.0, will clip", file=sys.stderr)
    # triangular (TPDF) dither of +-1 LSB before 16-bit quantisation
    rng = np.random.default_rng(0)
    lsb = 1.0 / 32768.0
    x = x + (rng.random(x.size) - rng.random(x.size)) * lsb
    sf.write(str(dst), np.clip(x, -1.0, 1.0 - lsb), TARGET_SR, subtype="PCM_16")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir", type=Path, help="folder with .wav files (not recursive)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output folder (default: <project>/audio/24k/<input folder name>)")
    ap.add_argument("--backend", choices=("auto", "ffmpeg", "scipy"), default="auto")
    ap.add_argument("--check", action="store_true",
                    help="only print sample rate, channels and duration of every WAV in input_dir")
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing output files")
    args = ap.parse_args()

    src_dir = args.input_dir.resolve()
    if not src_dir.is_dir():
        print(f"not a folder: {src_dir}", file=sys.stderr)
        return 2
    if args.check:
        return check(src_dir)

    out_dir = (args.out or PROJECT_ROOT / "audio" / "24k" / src_dir.name).resolve()
    if out_dir == src_dir:
        print("output folder must differ from input folder", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    backend = args.backend
    if backend == "auto":
        backend = "ffmpeg" if ffmpeg_has_soxr() else "scipy"
    if backend == "ffmpeg" and not ffmpeg_has_soxr():
        print("ffmpeg/ffprobe with libsoxr not found; use --backend scipy", file=sys.stderr)
        return 2
    if backend == "scipy":
        try:
            import numpy, scipy, soundfile  # noqa: F401,E401
        except ImportError as e:
            print(f"scipy backend needs numpy, scipy, soundfile ({e}); "
                  f"see scripts/requirements.txt (install in a venv)", file=sys.stderr)
            return 2
    fn = resample_ffmpeg if backend == "ffmpeg" else resample_scipy

    wavs = sorted(src_dir.glob("*.wav"))
    if not wavs:
        print(f"no .wav files in {src_dir}", file=sys.stderr)
        return 1
    print(f"[resample] {len(wavs)} files  {src_dir} -> {out_dir}  (backend: {backend}, {TARGET_SR} Hz mono 16-bit)")
    n_done = n_skip = 0
    for p in wavs:
        dst = out_dir / p.name
        if dst.exists() and not args.overwrite:
            n_skip += 1
            continue
        fn(p, dst)
        n_done += 1
    print(f"[resample] wrote {n_done}, skipped {n_skip} existing (use --overwrite to redo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
