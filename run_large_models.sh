#!/bin/bash
# Gender-bias experiment (Section 7.2) on large open models, with the same 100 prompts as GPT-2.
# Usage:  bash run_large_models.sh            # 7-8B models (one GPU with >= 24 GB)
#         bash run_large_models.sh --with-70b  # also Llama-3.1-70B (2 x 80 GB, or 1 x 48-80 GB in 4 bits)
set -e
COMMON="--prompts random --n-prompts 100 --prompt-seed 0 --top-k 5 10 15 20 30"

python3 -c "import torch; n = torch.cuda.device_count(); print('GPUs:', n, [torch.cuda.get_device_name(i) + f' ({torch.cuda.get_device_properties(i).total_memory / 2**30:.0f} GB)' for i in range(n)])"

run () {  # run MODEL OUTDIR [extra options]
  model=$1; out=$2; shift 2
  echo "=== $model -> $out"
  start=$(date +%s)
  python3 llm_experiment.py --model "$model" $COMMON --out "$out" "$@" 2>&1 | tee "$out.log"
  echo "=== $model finished in $(( $(date +%s) - start )) s"
}

run Qwen/Qwen2.5-7B          results_qwen7b_random
run meta-llama/Llama-3.1-8B  results_llama8b_random   # gated: accept the license on Hugging Face and log in first

if [ "$1" == "--with-70b" ]; then
  ngpu=$(python3 -c "import torch; print(torch.cuda.device_count())")
  if [ "$ngpu" -ge 2 ]; then
    run meta-llama/Llama-3.1-70B results_llama70b_random
  else
    run meta-llama/Llama-3.1-70B results_llama70b_random --quantize 4bit
  fi
fi
