#!/usr/bin/env bash
# Create the `phon` conda env and download the MFA Mandarin models. Idempotent.
# Usage: nohup bash analysis/setup_env.sh > ~/phon_setup.log 2>&1 &
set -uo pipefail
CONDA_BASE="${CONDA_BASE:-$HOME/miniforge3}"
STATUS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/SETUP_STATUS.md"
note() { echo "- $(date '+%F %T') $*" | tee -a "$STATUS"; }
source "$CONDA_BASE/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx phon; then
  note "creating env phon (conda-forge)..."
  if conda create -n phon -c conda-forge -y python=3.11 montreal-forced-aligner \
       praat-parselmouth numpy pandas scipy pysoundfile matplotlib; then
    note "env phon created"
  else
    note "env phon create FAILED (see log)"; exit 1
  fi
else
  note "env phon already exists"
fi
conda activate phon
# MFA refuses Mandarin models without these (even with --no_tokenization); pip inside the env only
pip install -q spacy-pkuseg dragonmapper hanziconv && note "pip: spacy-pkuseg dragonmapper hanziconv OK"
python -c "import parselmouth, numpy, pandas, scipy, soundfile, matplotlib; print('parselmouth', parselmouth.__version__, 'Praat', parselmouth.PRAAT_VERSION)" \
  && note "python packages import OK: $(python -c 'import parselmouth;print(parselmouth.__version__, parselmouth.PRAAT_VERSION)')"
if command -v mfa >/dev/null; then
  note "mfa $(mfa version 2>/dev/null | tail -1)"
  mfa model download acoustic mandarin_mfa && note "MFA acoustic mandarin_mfa downloaded" || note "MFA acoustic download FAILED"
  mfa model download dictionary mandarin_taiwan_mfa && note "MFA dictionary mandarin_taiwan_mfa downloaded" || note "MFA dictionary download FAILED"
  # fallback for characters missing from the Taiwan dictionary (e.g. 沙 桑 奶), see align.py
  mfa model download dictionary mandarin_china_mfa && note "MFA dictionary mandarin_china_mfa downloaded" || note "MFA china dictionary download FAILED"
else
  note "mfa not on PATH"
fi
note "setup_env.sh finished"
