#!/usr/bin/env python
"""CosyVoice 2 zero-shot voice cloning for the LANG2091 final project (CPU friendly).

Run inside the `cosyvoice` conda env, from the project root:

    python tts/run_clone.py --prompt-wav audio/prompt/prompt.wav \
        --prompt-text stimuli/prompt_text.txt --sentences stimuli/sentences.tsv \
        --out audio/clone --seed 1234 [--ids id1,id2] [--overwrite]

For every row of the TSV (header must contain `id` and `text`) this calls
CosyVoice2.inference_zero_shot (non-streaming), resets all RNGs to --seed right
before each utterance (an optional TSV column `seed` overrides --seed per row,
e.g. one seed per repetition), and writes {out}/{id}.wav at the model's native sample
rate. Existing files are skipped unless --overwrite. {out}/manifest.json records
model, code commit, torch version, device, seed, prompt (path, sha256, text) and
per-utterance duration / generation time.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time

TTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.join(TTS_DIR, 'CosyVoice')
DEFAULT_MODEL_DIR = os.path.join(TTS_DIR, 'pretrained_models', 'CosyVoice2-0.5B')
MODEL_NAME = 'CosyVoice2-0.5B (FunAudioLLM/CosyVoice2-0.5B, a.k.a. iic/CosyVoice2-0.5B)'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--prompt-wav', required=True, help='reference recording, 3-10 s clean speech')
    p.add_argument('--prompt-text', required=True,
                   help='UTF-8 text file with the exact transcript of --prompt-wav')
    p.add_argument('--sentences', required=True, help='UTF-8 TSV with header containing id and text')
    p.add_argument('--out', required=True, help='output directory for {id}.wav and manifest.json')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--ids', default='', help='comma-separated subset of ids to synthesise')
    p.add_argument('--overwrite', action='store_true', help='re-synthesise even if {id}.wav exists')
    p.add_argument('--model-dir', default=DEFAULT_MODEL_DIR)
    p.add_argument('--no-text-frontend', action='store_true',
                   help='skip wetext text normalisation (default: official frontend on)')
    p.add_argument('--threads', type=int, default=0, help='torch CPU threads (0 = torch default)')
    return p.parse_args()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_commit(path):
    try:
        return subprocess.check_output(['git', '-C', path, 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        return 'unknown'


def read_sentences(path, ids):
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    if not rows or 'id' not in rows[0] or 'text' not in rows[0]:
        sys.exit(f'{path}: TSV header must contain "id" and "text"')
    rows = [r for r in rows if (r.get('id') or '').strip() and (r.get('text') or '').strip()]
    seen = set()
    for r in rows:
        r['id'], r['text'] = r['id'].strip(), r['text'].strip()
        if r['id'] in seen:
            sys.exit(f'{path}: duplicate id {r["id"]}')
        seen.add(r['id'])
    if ids:
        want = [i.strip() for i in ids.split(',') if i.strip()]
        missing = [i for i in want if i not in seen]
        if missing:
            sys.exit(f'ids not found in {path}: {", ".join(missing)}')
        rows = [r for r in rows if r['id'] in set(want)]
    return rows


def patch_qwen_init_if_needed(model_dir):
    """The Qwen2 init checkpoint (CosyVoice-BlankEN/model.safetensors, 988 MB) is only used to
    initialise the LLM backbone; CosyVoice2Model.load() then overwrites every parameter from
    llm.pt with load_state_dict(strict=True). If the file was not downloaded, build the same
    module from its config.json instead (fp32, same as from_pretrained's default). Output is
    identical because all weights come from llm.pt either way."""
    st = os.path.join(model_dir, 'CosyVoice-BlankEN', 'model.safetensors')
    if os.path.exists(st):
        return False
    import torch
    import cosyvoice.llm.llm as llm_mod
    from transformers import Qwen2Config, Qwen2ForCausalLM

    class _Qwen2FromConfig:
        @staticmethod
        def from_pretrained(path, *a, **k):
            cfg = Qwen2Config.from_pretrained(path)
            return Qwen2ForCausalLM._from_config(cfg, torch_dtype=torch.float32)

    llm_mod.Qwen2ForCausalLM = _Qwen2FromConfig
    return True


WETEXT_DIR = os.path.join(TTS_DIR, 'wetext_fst')


def use_local_wetext_if_available():
    """CosyVoice's text frontend builds wetext.Normalizer(), which calls
    modelscope.snapshot_download('pengzhendong/wetext') on every start. Anonymous ModelScope
    access is rate-limited here, and when it fails CosyVoice silently runs with NO text
    normalisation. If the needed FSTs were fetched once into tts/wetext_fst/ (same repo,
    same file layout), point wetext at that directory instead of the network."""
    need = ['zh/tn/tagger.fst', 'zh/tn/verbalizer.fst', 'en/tn/tagger.fst', 'en/tn/verbalizer.fst']
    if not all(os.path.exists(os.path.join(WETEXT_DIR, f)) for f in need):
        return False
    import wetext.wetext as wt
    wt.snapshot_download = lambda *a, **k: WETEXT_DIR
    return True


def main():
    args = parse_args()
    sys.path[:0] = [REPO_DIR, os.path.join(REPO_DIR, 'third_party', 'Matcha-TTS')]
    logging.basicConfig(level=logging.WARNING)

    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    prompt_wav = os.path.abspath(args.prompt_wav)
    with open(args.prompt_text, encoding='utf-8-sig') as f:
        lines = [line.strip() for line in f if line.strip()]
    prompt_text = ''
    for line in lines:  # join lines; space only between two ASCII characters
        if prompt_text and prompt_text[-1].isascii() and line[0].isascii():
            prompt_text += ' '
        prompt_text += line
    if not prompt_text:
        sys.exit(f'{args.prompt_text} is empty')
    prompt_sha = sha256(prompt_wav)
    info = torchaudio.info(prompt_wav)
    prompt_dur = info.num_frames / info.sample_rate
    if prompt_dur > 30.0:
        sys.exit(f'prompt is {prompt_dur:.2f} s; CosyVoice asserts prompt audio <= 30 s')
    if info.sample_rate < 16000:
        sys.exit(f'prompt sample rate {info.sample_rate} Hz < 16 kHz')
    if prompt_dur < 3.0:
        print(f'WARNING: prompt is only {prompt_dur:.2f} s; use >= 3 s of clean speech', file=sys.stderr)

    rows = read_sentences(args.sentences, args.ids)
    os.makedirs(args.out, exist_ok=True)
    todo = [r for r in rows if args.overwrite or not os.path.exists(os.path.join(args.out, r['id'] + '.wav'))]
    print(f'{len(rows)} sentence(s) selected, {len(todo)} to synthesise, {len(rows) - len(todo)} skipped (exist)')

    manifest_path = os.path.join(args.out, 'manifest.json')
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding='utf-8') as f:
            manifest = json.load(f)
    utts = manifest.get('utterances', {})

    from cosyvoice.utils.common import set_all_random_seed
    patched = patch_qwen_init_if_needed(args.model_dir)
    local_wetext = use_local_wetext_if_available()
    from cosyvoice.cli.cosyvoice import CosyVoice2

    sr = None
    load_s = None
    frontend = None
    if todo:
        t0 = time.time()
        model = CosyVoice2(args.model_dir, load_jit=False, load_trt=False, load_vllm=False, fp16=False)
        load_s = round(time.time() - t0, 2)
        sr = model.sample_rate
        frontend = model.frontend.text_frontend or 'none'
        print(f'model loaded in {load_s} s, sample rate {sr} Hz, device cpu, torch threads {torch.get_num_threads()}, '
              f'text normaliser: {frontend}' + (' (local FSTs in tts/wetext_fst)' if local_wetext else ''))
        if frontend == 'none' and not args.no_text_frontend:
            print('WARNING: no text normaliser could be loaded (wetext FSTs unavailable); text is passed to the '
                  'model without normalisation. See tts/README.md section 5.', file=sys.stderr)

    for n, r in enumerate(todo, 1):
        seed = int(r['seed']) if (r.get('seed') or '').strip() else args.seed
        set_all_random_seed(seed)
        t0 = time.time()
        chunks = [out['tts_speech'] for out in model.inference_zero_shot(
            r['text'], prompt_text, prompt_wav, stream=False, text_frontend=not args.no_text_frontend)]
        gen_s = time.time() - t0
        speech = torch.cat(chunks, dim=1).squeeze(0).cpu().numpy().astype(np.float32)
        wav_path = os.path.join(args.out, r['id'] + '.wav')
        sf.write(wav_path, speech, sr, subtype='PCM_16')
        dur = len(speech) / sr
        utts[r['id']] = {
            'text': r['text'],
            'wav': os.path.relpath(wav_path, args.out),
            'duration_s': round(dur, 3),
            'generation_time_s': round(gen_s, 2),
            'rtf': round(gen_s / dur, 3) if dur > 0 else None,
            'segments': len(chunks),
            'text_normaliser': 'disabled (--no-text-frontend)' if args.no_text_frontend else frontend,
            'seed': seed,
            'prompt_wav_sha256': prompt_sha,
            'generated_at': dt.datetime.now().isoformat(timespec='seconds'),
        }
        print(f'[{n}/{len(todo)}] {r["id"]}: {dur:.2f} s audio in {gen_s:.1f} s (RTF {gen_s / dur:.2f})')

    if todo:
        manifest.update({
            'model_name': MODEL_NAME,
            'model_path': os.path.abspath(args.model_dir),
            'model_hf_revision': open(os.path.join(args.model_dir, '.hf_revision')).read().split()[-1]
            if os.path.exists(os.path.join(args.model_dir, '.hf_revision')) else 'unknown',
            'cosyvoice_repo': 'https://github.com/FunAudioLLM/CosyVoice',
            'cosyvoice_commit': git_commit(REPO_DIR),
            'inference': 'CosyVoice2.inference_zero_shot, stream=False, speed=1.0, '
                         f'text_frontend={not args.no_text_frontend}, fp16=False, no JIT/TensorRT/vLLM',
            'text_normaliser': 'disabled (--no-text-frontend)' if args.no_text_frontend else frontend,
            'wetext_fst_source': (WETEXT_DIR + ' (local copy of ModelScope pengzhendong/wetext)') if local_wetext
                                 else 'modelscope pengzhendong/wetext (downloaded at runtime, if reachable)',
            'qwen_init_from_config': patched,
            'torch_version': torch.__version__,
            'torchaudio_version': torchaudio.__version__,
            'python_version': platform.python_version(),
            'device': 'cpu',
            'torch_threads': torch.get_num_threads(),
            'cpu': platform.processor() or platform.machine(),
            'seed': args.seed,
            'seed_policy': 'cosyvoice.utils.common.set_all_random_seed(seed) before every utterance; '
                           'seed = TSV column "seed" if present and non-empty, else --seed',
            'sample_rate': sr,
            'output_format': 'WAV, mono, 16-bit PCM',
            'prompt_wav': prompt_wav,
            'prompt_wav_sha256': prompt_sha,
            'prompt_wav_duration_s': round(prompt_dur, 3),
            'prompt_wav_sample_rate': info.sample_rate,
            'prompt_text': prompt_text,
            'sentences_tsv': os.path.abspath(args.sentences),
            'model_load_time_s': load_s,
        })
    manifest['utterances'] = dict(sorted(utts.items()))
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f'manifest: {manifest_path}')


if __name__ == '__main__':
    main()
