# Running on GPUs

## Cloud GPUs (Lambda, Runpod)

`configs/cuda_aya8b.yaml`: aya-expanse-8b, LoRA, bf16, `max_length` 3072, effective batch 64 on any
number of GPUs. `configs/cuda_llama8b.yaml`: the same for Llama-3.1-8B-Instruct; it sets only the model, pairs and
output dir and takes everything else from `cuda_aya8b.yaml` (`base:`), so a change there applies to both. The configs are the same on every NVIDIA provider; only the SkyPilot task differs.

### With SkyPilot

| Task | Provider | Notes |
|---|---|---|
| `sky/train_lambda.yaml` | Lambda | H100 / A100-80GB; instances can only be terminated |
| `sky/train_runpod.yaml` | Runpod | NVIDIA GPU with >= 48 GB, tried in a fixed order, faster cards first (H100, L40S, RTX6000-Ada, A100-80GB, RTX A6000, A40); 48 GB cards use 1 pair/device. Secure Cloud only, launched with `--retry-until-up` via `sky/guarded_launch.sh` (deletes pods that never get SSH; Ctrl+C before the pod is up cancels + deletes); 60 GB pod disk; `sky stop` not supported, only `sky down`. Pilot: `bash sky/launch_pilot.sh` |
| `sky/eval_runpod.yaml` | Runpod | test-split eval of one adapter vs its base model (`scripts/eval_pipeline.sh`), one NVIDIA GPU with >= 80 GB, 150 GB pod disk. See [Test-split eval on Runpod](#test-split-eval-on-runpod) |

The two training tasks sync the repo, copy the git-ignored data (`data/dpo_pairs/onpolicy/`, `data/eu_guard_v1/`), run
`uv sync`, check CUDA, and train. Usage is in each file's header. In short:

```bash
uv tool install "skypilot[lambda,runpod]" && sky check lambda runpod
sky launch -c dpo sky/train_runpod.yaml --secret HF_TOKEN --secret WANDB_API_KEY \
    --env TRAIN_ARGS="--set dpo.max_steps=20 dpo.eval_steps=10 data.max_eval_samples=64 dpo.output_dir=runs/pilot"
rsync -avz --exclude 'merged/' dpo:~/sky_workdir/runs/ ./runs/   # before tearing down
sky down dpo
```

The instance disk is lost on teardown on both providers. The `hub:` section of the config uploads the
adapter, tokenizer, `run_info.json`, `trainer_state.json`, `samples.jsonl` and eval results to a private
HF repo (`kerkathy/eug-dpo-<run_name>`) at the end, and each checkpoint to its `last-checkpoint/` during
training (`HF_TOKEN` needs write access). Not uploaded: `merged/` (~16 GB; rebuild from the adapter),
`checkpoint-*/`, `wandb/`. If an instance dies, relaunch with `--resume hub`; `--resume last` continues
from the newest local checkpoint. A resumed run starts a new W&B run. Copy `merged/` or anything else
you need back before `sky down` (or, on Runpod, keep `runs/` on a network volume; see the commented
`volumes:` block in `sky/train_runpod.yaml`).

### Test-split eval on Runpod

`scripts/eval_pipeline.sh` runs generate -> judge -> score for one DPO adapter and its base model on a
single 80 GB GPU, with vLLM installed as a separate uv tool (it pins its own torch):

1. Serve the base model with the adapter as LoRA module `dpo` (no merged model needed) and generate the
   test split for both at once, greedy, max 1024 new tokens, from the same server
   (`generate --backend server`). The judge weights download in the background meanwhile.
2. Serve gemma-4-31B-it (bf16, thinking off) and judge, all passes at once: the judge agreement check on 600 validation rows
   with leaderboard labels (`data/judge_agreement/generations.jsonl`, built with
   `uv run python -m eug_dpo.judge_agreement --n 600 --out data/judge_agreement/generations.jsonl`), then
   both models with the leaderboard prompt and the 4-label prompt.
3. Score the base model, and DPO vs base.

Each generations/judged file goes to the adapter's hub repo under `eval/test/` (`eval/pilot/` with
`LIMIT`) as soon as it is finished, and everything except the adapter weights at the end. `generate` and
`judge` resume from partial files, and a relaunch downloads `eval/test/` first, so a lost pod costs only
the files still in progress.

```bash
bash sky/guarded_launch.sh eval-aya sky/eval_runpod.yaml --secret HF_TOKEN --env LIMIT=200 \
    --down --retry-until-up                                                              # pilot
bash sky/guarded_launch.sh eval-aya sky/eval_runpod.yaml --secret HF_TOKEN --down --retry-until-up
# llama: --env BASE_MODEL=meta-llama/Llama-3.1-8B-Instruct --env ADAPTER_REPO=kerkathy/eug-dpo-llama8b_dpo_onpolicy
```

### By hand

1. Accept the model licenses on Hugging Face (aya-expanse-8b, Llama-3.1-8B-Instruct are gated), then on
   the instance: `export HF_TOKEN=...`, `uv run wandb login --host=https://api.forge.coreweave.com`.
2. Copy the code and the (git-ignored) data: `data/dpo_pairs/onpolicy/` and `data/eu_guard_v1/`. Keep
   `runs/` on persistent storage (Lambda filesystem, Runpod `/workspace` volume), since instance disks
   are lost on terminate.
3. `uv sync && uv run pytest -q`
4. Pilot (~30 min): check peak memory, s/step, W&B metrics, and that `merged/` is written.
   ```bash
   uv run python -m eug_dpo.train --config configs/cuda_aya8b.yaml \
       --set dpo.max_steps=20 dpo.eval_steps=10 data.max_eval_samples=64 dpo.output_dir=runs/pilot
   ```
   If memory is tight at 3072 tokens, use `dpo.per_device_train_batch_size=1` (accumulation adjusts).
5. Full run, 1 GPU: `uv run python -m eug_dpo.train --config configs/cuda_aya8b.yaml`.
   N GPUs: `uv run accelerate launch --num_processes N --config_file configs/accelerate/ddp.yaml -m eug_dpo.train --config configs/cuda_aya8b.yaml`
6. Eval: `scripts/eval_pipeline.sh` (see "Test-split eval on Runpod"); it installs vLLM with
   `uv tool install vllm` because vLLM is not in `pyproject.toml` (it pins its own torch).

## LUMI

### Slurm templates (AMD MI250X): untested

| File | Purpose |
|---|---|
| `configs/lumi_aya8b.yaml` | aya-expanse-8b, LoRA, bf16, `max_length` 2048, effective batch 64 per node |
| `configs/accelerate/ddp.yaml` | data parallel; an 8B bf16 copy per GCD fits in 64 GB |
| `configs/accelerate/fsdp.yaml` | sharded, for full fine-tuning |
| `slurm/train_lumi.sbatch` | multi-node `accelerate launch` inside a ROCm container |
| `slurm/eval_lumi.sbatch` | steps 3–5: vLLM generation → vLLM-served judge (both prompts) → score |

Before the first run:
1. Set `--account` and choose a container (`SIF`). The LUMI ROCm PyTorch containers live under
   `/appl/local/containers/sif-images/`; see the [LUMI AI guide](https://github.com/Lumi-supercomputer/LUMI-AI-Guide).
2. Create a venv **on top of the container** with `--system-site-packages` and run
   `pip install -e .`. Keep the container's ROCm torch. `uv.lock` is for laptops and x86 CUDA
   machines; don't use it to install torch on LUMI.
3. Put `HF_HOME` and the data on `/scratch` or `/flash`, not `$HOME`.
4. Debug on `dev-g` with a short run:
   `sbatch slurm/train_lumi.sbatch configs/lumi_aya8b.yaml dpo.max_steps=10`
5. Scale up: `sbatch --partition=standard-g --nodes=4 --time=... slurm/train_lumi.sbatch configs/lumi_aya8b.yaml`

### Training with OpenEuroLLM/post-training (planned)

[OpenEuroLLM/post-training](https://github.com/OpenEuroLLM/post-training) (TRL-based) already
handles LUMI: it renders and submits Slurm jobs, uses a prebuilt ROCm container with TRL,
prefetches models and data on the login node, and requeues before the wall time runs out. It has a
DPO method. Gaps compared to this repo (checked at commit `995925b`, Nov 5 2026):

- **No LoRA/PEFT.** DPO is full fine-tuning only, with an implicit second copy as the reference
  model. This needs DeepSpeed ZeRO-3 or FSDP and a much lower learning rate (their example: 5e-7).
- **Chat template is forced from their registry** (chatml, olmo3, tulu3, qwen3, apertus). There is
  no aya or Llama-3 template, so one has to be added, or the model's own template gets overwritten.
- **No eval dataset** is passed to DPO, so there are no validation DPO metrics. Checkpoint selection
  goes through our generate → judge → score on the validation split.
- **No generation or eval.** Keep this repo's steps 3–5.
- Their container pins TRL 1.7.0; this repo is developed against 1.17.

Our pair files load there as local `.jsonl` with `prompt` / `chosen` / `rejected` columns. Strip the
metadata columns first.
