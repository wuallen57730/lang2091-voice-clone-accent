# Does zero-shot voice cloning preserve Taiwan Mandarin accent features?

Final project for LANG 2091 *Phonetics and Speech Technology* (HKUST, Fall 2026).

The project compares one Taiwan Mandarin speaker's read speech (the **reference**) with a
zero-shot clone of the same voice made by **CosyVoice 2** (the **clone**). It asks whether the
clone keeps the speaker's own accent features or drifts toward Mainland (Beijing) norms.

| | Feature | Measure |
|---|---|---|
| Unit 1 | Word-initial /ʂ/ vs. /s/ before /a/ and /u/ | Spectral centre of gravity (CoG) of the fricative |
| Unit 2 | Sentence-final Tone 3 (no sandhi) | F0-gap index (share of the rhyme without F0), final rise |

Mainland norms come from published acoustic values, not from built-in TTS voices
(comparing a TTS clone with TTS output would be circular).

## Audio is not in this repository

The recordings and the clones are **not published**. Together they would let anyone clone the
speaker's voice. They were submitted to the course instructor separately via Canvas. Everything derived from them is included: alignment TextGrids, measurement
CSVs, figures, and the generation manifests (model revision, code commit, seeds, prompt hash).

## Data

- **Reference:** 26 sentences read by the author (`stimuli/sentences_final.tsv`).
  - Unit 1: 4 rhyme-matched word pairs in the frame 我把＿＿念給你聽 'I'll read ＿＿ to you':
    沙漠/撒野, 山坡/三杯, 書本/酥餅, 輸贏/蘇聯.
  - Unit 2: 5 words in the frame 媽媽叫我去買＿＿ 'Mum asked me to buy ＿＿':
    牛奶, 糯米, 飯碗, 鉛筆, 雞腿.
  - Each sentence read twice, in a fixed order.
- **Recording:** vivo V2050 smartphone, RecForge II app, uncompressed WAV, 48 kHz, 16-bit, mono,
  quiet room, 15–20 cm, no noise suppression.
- **Clone prompts:** the author reading `stimuli/prompt_text.txt` (prompt 1, 17.9 s) and, to test
  prompt dependence, `stimuli/prompt2_text.txt` (prompt 2, 20.5 s, recorded 29 Nov). Neither contains
  any target syllable. Clones from prompt 1 are condition `clone`, from prompt 2 `clone_prompt2`.

## Clone generation

| Setting | Value |
|---|---|
| Model | CosyVoice2-0.5B, Hugging Face `FunAudioLLM/CosyVoice2-0.5B`, revision `eec1ae6c79877dbd9379285cf8789c9e0879293d` |
| Code | `FunAudioLLM/CosyVoice`, commit `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc` |
| Mode | `inference_zero_shot`, non-streaming, speed 1.0, default sampling |
| Seed | 2091 + repetition (column `seed` in the sentence list) |
| Text | Converted to **Simplified** characters (`stimuli/*_simplified.*`), see below |
| Hardware | CPU only, PyTorch 2.3.1+cpu |

**Why Simplified characters:** with Traditional-character input, the clones were badly misread
(syllables dropped or replaced, checked with Whisper transcription). In this setup the text
normaliser was inactive, so Traditional characters went straight to the model. Converting the
same sentences to Simplified characters fixed the readings. The failed Traditional-input run is
kept as `audio/clone_traditional/manifest.json` (audio withheld).

## Repository layout

| Path | Contents |
|---|---|
| `stimuli/` | Sentence list (`sentences_final.tsv`, Simplified version for cloning) and prompt texts |
| `tts/run_clone.py` | Zero-shot cloning script (writes `{id}.wav` + `manifest.json`) |
| `scripts/resample.py` | Resample to 24 kHz mono 16-bit (both conditions) |
| `analysis/align.py` | Forced alignment (Montreal Forced Aligner, Taiwan Mandarin dictionary) → TextGrids with a `target` tier |
| `analysis/measure.py` | CoG (middle 40 ms, Hamming, 100 Hz high-pass, power 2) and 10-point F0 contours |
| `analysis/t3_voice.py` | Creak-aware Tone 3 measures (rules fixed before the clones were analysed) |
| `analysis/t3_relaxed.py` | Post hoc final-rise check with a relaxed pitch tracker (flags octave-sized jumps) |
| `analysis/cog_band8k.py` | Post hoc CoG below 8 kHz (CosyVoice 2 models mel spectra only up to 8 kHz; above that is vocoder output) |
| `analysis/report_figures.py` | Figures 1–4 of the report |
| `analysis/hf_energy.py` | 8–12 kHz vs 0.1–8 kHz energy per fricative and per utterance |
| `analysis/t3_gap_sensitivity.py` | F0-gap index restricted to frames within 10/15/20/25 dB of the rhyme peak |
| `analysis/creak_sheets.py` | Waveform/spectrogram sheets used for visual creak labels (`results/t3_creak_labels.csv`, not blind to condition) |
| `analysis/prompt_voice.py` | F0 gaps and low-rate voicing in the two prompts and in each condition (tests whether creak follows the prompt) |
| `analysis/rise_check_sheet.py` | Waveform + F0 sheet for every counted final rise; verdicts in `results/t3_rise_check.csv` |
| `analysis/textgrids/`, `analysis/results/` | Alignments and measurements |
| `praat/` | Equivalent Praat scripts for CoG and F0 (set the folders in the form before running) |
| `figures/` | Figures used in the report |
| `env/` | Install and model-download scripts |

## Reproduce

Requirements: Linux or WSL, conda (Miniforge), ffmpeg. CPU is enough
(about 2 minutes per sentence for cloning).

```bash
# 1. Environments (the scripts assume the repo is at ~/lang2091_final_project and conda at ~/miniforge3)
conda create -n cosyvoice -y python=3.10
git clone https://github.com/FunAudioLLM/CosyVoice tts/CosyVoice
git -C tts/CosyVoice checkout 074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc
git -C tts/CosyVoice submodule update --init --recursive
bash env/install.sh                     # PyTorch 2.3.1 (CPU) + CosyVoice requirements into `cosyvoice`
(cd tts && bash ../env/dl_model.sh)     # CosyVoice2-0.5B weights from Hugging Face (add --all for every file)
bash analysis/setup_env.sh              # conda env `phon`: MFA, Parselmouth, analysis packages

# 2. Your own recordings: audio/reference/{id}.wav (ids from stimuli/sentences_final.tsv)
#    and a prompt recording audio/prompt/prompt.wav reading stimuli/prompt_text.txt

# 3. Clone
conda activate cosyvoice
python tts/run_clone.py --prompt-wav audio/prompt/prompt.wav \
  --prompt-text stimuli/prompt_text_simplified.txt \
  --sentences stimuli/sentences_final_simplified.tsv --out audio/clone
python tts/run_clone.py --prompt-wav audio/prompt/prompt2.wav \
  --prompt-text stimuli/prompt2_text_simplified.txt \
  --sentences stimuli/sentences_final_simplified.tsv --out audio/clone_prompt2

# 4. Resample, align, measure
conda activate phon
python scripts/resample.py audio/reference
python scripts/resample.py audio/clone
python scripts/resample.py audio/clone_prompt2 --out audio/24k/clone_prompt2
C="reference clone clone_prompt2"
python analysis/align.py --sentences stimuli/sentences_final.tsv --conditions $C
python analysis/measure.py --sentences stimuli/sentences_final.tsv --conditions $C
python analysis/t3_voice.py --conditions $C
python analysis/t3_relaxed.py
python analysis/cog_band8k.py
python analysis/hf_energy.py clone clone_prompt2
python analysis/t3_gap_sensitivity.py clone clone_prompt2
python analysis/creak_sheets.py reference clone clone_prompt2
python analysis/prompt_voice.py
python analysis/rise_check_sheet.py
python analysis/report_figures.py
```

Forced-alignment boundaries are only a starting point. For the report they were inspected on
wideband spectrograms but not hand-corrected.

## Known issues

- **24 kHz ceiling:** CosyVoice 2 outputs 24 kHz, so all audio is analysed at 24 kHz. This removes
  energy above 12 kHz and lowers the CoG of /s/. Reference–clone comparisons are unaffected;
  absolute values cannot be compared directly with published full-band values.
- **8 kHz mel ceiling:** CosyVoice 2's flow-matching stage predicts 80-band mel spectra up to 8 kHz
  (`fmax: 8000` in `cosyvoice2.yaml`); energy above 8 kHz in the clones comes from the HiFT vocoder alone.
  `analysis/cog_band8k.py` re-measures CoG below 8 kHz to separate the two.
- **Creaky Tone 3:** the speaker's final Tone 3 is mostly creaky. Standard pitch tracking leaves
  most of the rhyme undefined, which is why `analysis/t3_voice.py` reports an F0-gap index
  instead of relying on a 10-point contour alone. Pulse-based F0 was tried but failed in creak.
- **Prompt length:** CosyVoice 2 warns when the target text is less than half the length of the
  prompt text. All targets here are much shorter than the prompts.
- **Transcription check** (`analysis/results/whisper_check.tsv`, Whisper small, same settings for all
  conditions): carrier frame correct in 25 (reference), 21 (prompt 1) and 20 (prompt 2) of 26
  sentences; target word correct in 17, 16 and 15 of 26. Errors are similar in kind across
  conditions (mostly /ʂ/–/s/ confusions and near-homophones such as 念→練, 叫→教), so Whisper is
  a rough check only. The author listened to doubtful clones (prompt 1: one rhyme sounded between
  杯 and 邊; it was kept. Prompt 2: the four oddest transcriptions, cog_sa_01_r2, cog_sa_02_r2,
  cog_shu_02_r2 and t3_03_r2, were all intelligible).
- Local paths in manifests are written as `~/`.

## References

- Du, Z., et al. (2024). *CosyVoice 2: Scalable streaming speech synthesis with large language models* (arXiv:2412.10117).
- McAuliffe, M., et al. (2017). Montreal Forced Aligner: Trainable text-speech alignment using Kaldi. *Proc. Interspeech 2017*.
- Jadoul, Y., Thompson, B., & de Boer, B. (2018). Introducing Parselmouth: A Python interface to Praat. *Journal of Phonetics, 71*, 1–15.
- Boersma, P., & Weenink, D. *Praat: Doing phonetics by computer* [Computer software]. https://www.praat.org
