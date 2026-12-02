#!/bin/bash
# Public download of FunAudioLLM/CosyVoice2-0.5B from Hugging Face (no login, no token).
# Network here is ~100 KB/s, so only the files needed for CPU (PyTorch) inference are fetched,
# smallest first. Skipped on purpose (see tts/README.md):
#   CosyVoice-BlankEN/model.safetensors  (988 MB; Qwen init weights, fully overwritten by llm.pt;
#                                          run_clone.py builds the Qwen2 module from config instead)
#   flow.decoder.estimator.fp32.onnx     (286 MB; TensorRT only)
#   speech_tokenizer_v2.batch.onnx       (496 MB; training / batch extraction only)
# Pass --all to fetch those too.
set -u
DEST=~/lang2091_final_project/tts/pretrained_models/CosyVoice2-0.5B
REPO=FunAudioLLM/CosyVoice2-0.5B
SHA=eec1ae6c79877dbd9379285cf8789c9e0879293d   # HF revision pinned on 2026-11-18
mkdir -p "$DEST/CosyVoice-BlankEN" "$DEST/asset"
echo "revision $SHA" > "$DEST/.hf_revision"
FILES="config.json configuration.json cosyvoice2.yaml README.md
CosyVoice-BlankEN/config.json CosyVoice-BlankEN/generation_config.json
CosyVoice-BlankEN/tokenizer_config.json CosyVoice-BlankEN/vocab.json CosyVoice-BlankEN/merges.txt
campplus.onnx hift.pt flow.pt speech_tokenizer_v2.onnx llm.pt"
if [ "${1:-}" = "--all" ]; then
  FILES="$FILES CosyVoice-BlankEN/model.safetensors flow.decoder.estimator.fp32.onnx speech_tokenizer_v2.batch.onnx"
fi
SIZES=$(curl -s -m 60 "https://huggingface.co/api/models/$REPO/tree/$SHA?recursive=true" | python3 -c '
import json,sys
for f in json.load(sys.stdin):
    if f["type"]=="file": print(f["path"], f.get("lfs",{}).get("size",f.get("size",0)))
')
for f in $FILES; do
  want=$(echo "$SIZES" | awk -v p="$f" '$1==p{print $2}')
  stall=0
  while :; do
    have=$(stat -c %s "$DEST/$f" 2>/dev/null || echo 0)
    if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "[$(date +%T)] OK $f ($have)"; break; fi
    # the HF CDN often resets the stream every ~10 MiB; keep resuming while bytes keep arriving
    [ "$stall" -ge 20 ] && { echo "[$(date +%T)] FAILED $f (no progress after 20 tries)"; break; }
    echo "[$(date +%T)] GET $f have=$have want=$want"
    curl -L -s -S -C - --speed-limit 1000 --speed-time 120 -o "$DEST/$f" "https://huggingface.co/$REPO/resolve/$SHA/$f"
    now=$(stat -c %s "$DEST/$f" 2>/dev/null || echo 0)
    if [ "$now" = "$have" ]; then stall=$((stall+1)); sleep 10; else stall=0; fi
  done
done
echo "DOWNLOAD_DONE"
du -sh "$DEST"
