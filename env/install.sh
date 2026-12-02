#!/bin/bash
set -u
ENV=~/lang2091_final_project/env
PY=~/miniforge3/envs/cosyvoice/bin/python
echo "[$(date +%T)] conda sox"
[ -x ~/miniforge3/envs/cosyvoice/bin/sox ] || ~/miniforge3/bin/conda install -y -n cosyvoice -c conda-forge sox || echo "CONDA_SOX_FAILED"
echo "[$(date +%T)] pip upgrade"
$PY -m pip install -U "pip<25" setuptools wheel
echo "[$(date +%T)] torch cpu"
$PY -m pip install torch==2.3.1+cpu torchaudio==2.3.1+cpu --index-url https://download.pytorch.org/whl/cpu
echo "[$(date +%T)] requirements"
$PY -m pip install -r $ENV/requirements-cpu.txt
echo "PIP_EXIT=$?"
$PY -c "import torch,torchaudio;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'torchaudio',torchaudio.__version__)"
echo "INSTALL_DONE"
