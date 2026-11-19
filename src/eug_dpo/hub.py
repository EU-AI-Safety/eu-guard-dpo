"""Upload training outputs to a private Hugging Face model repo, so nothing is lost when a cloud
instance is torn down.

Config (`hub:` section of the YAML; omit it or leave namespace/repo_id null to disable):
  namespace        : HF user/org; the repo is <namespace>/eug-dpo-<run_name> unless repo_id is set
  repo_id          : explicit repo id (overrides namespace)
  private          : create the repo private (default true)
  push_checkpoints : upload each saved checkpoint to `last-checkpoint/` in the background, so a run can
                     be resumed with `--resume hub` (default true)

What is uploaded at the end: the top level of output_dir (adapter or model weights, tokenizer,
run_info.json, trainer_state.json, samples.jsonl, eval/all_results.json) — NOT checkpoint-*/,
merged/ (rebuild it from the adapter), or wandb/. Needs HF_TOKEN with write access.

We do this ourselves instead of `push_to_hub=True` because Trainer uploads the whole output_dir,
which would include wandb/ and any merged/ left there.
"""
from __future__ import annotations

from pathlib import Path

from transformers import TrainerCallback

CHECKPOINT_DIR = "last-checkpoint"
IGNORE = ["checkpoint-*", "checkpoint-*/*", "merged/*", "wandb/*", "_*", f"{CHECKPOINT_DIR}/*"]


def resolve_repo_id(hub_cfg: dict | None, run_name: str) -> str | None:
    hub_cfg = hub_cfg or {}
    if hub_cfg.get("repo_id"):
        return hub_cfg["repo_id"]
    if hub_cfg.get("namespace"):
        return f"{hub_cfg['namespace']}/eug-dpo-{run_name}"
    return None


def create_repo(repo_id: str, private: bool = True) -> str:
    """Create the repo if missing (fails fast on a read-only token). Returns its URL."""
    from huggingface_hub import HfApi

    return str(HfApi().create_repo(repo_id, repo_type="model", private=private, exist_ok=True))


def download_last_checkpoint(repo_id: str, out_dir: Path) -> Path:
    """Fetch `last-checkpoint/` from the repo into <out_dir>/_hub/ and return its local path."""
    from huggingface_hub import snapshot_download

    local = Path(snapshot_download(repo_id, allow_patterns=f"{CHECKPOINT_DIR}/*",
                                   local_dir=out_dir / "_hub"))
    ckpt = local / CHECKPOINT_DIR
    if not (ckpt / "trainer_state.json").is_file():
        raise FileNotFoundError(f"no {CHECKPOINT_DIR}/ with trainer_state.json in {repo_id}")
    return ckpt


class HubUploadCallback(TrainerCallback):
    """Background upload of each checkpoint to `last-checkpoint/`; `upload_final` uploads the outputs."""

    def __init__(self, repo_id: str, out_dir: Path, push_checkpoints: bool = True, api=None):
        from huggingface_hub import HfApi

        self.api, self.repo_id, self.out_dir = api or HfApi(), repo_id, Path(out_dir)
        self.push_checkpoints = push_checkpoints
        self._pending = None

    def on_save(self, args, state, control, **kwargs):
        if not (self.push_checkpoints and state.is_world_process_zero):
            return
        if self._pending is not None and not self._pending.done():
            return   # previous upload still running; the next save will catch up
        ckpt = self.out_dir / f"checkpoint-{state.global_step}"
        if ckpt.is_dir():
            self._pending = self.api.upload_folder(
                repo_id=self.repo_id, folder_path=ckpt, path_in_repo=CHECKPOINT_DIR,
                commit_message=f"checkpoint step {state.global_step}", run_as_future=True)

    def upload_final(self) -> str:
        if self._pending is not None:
            self._pending.result()   # wait for the last checkpoint upload; re-raises its errors
        info = self.api.upload_folder(repo_id=self.repo_id, folder_path=self.out_dir,
                                      ignore_patterns=IGNORE, commit_message="end of training")
        return str(info)
