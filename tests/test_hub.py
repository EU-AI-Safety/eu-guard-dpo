from huggingface_hub.utils import filter_repo_objects

from eug_dpo import hub


def test_resolve_repo_id():
    assert hub.resolve_repo_id(None, "pilot") is None
    assert hub.resolve_repo_id({"namespace": "me"}, "aya8b_dpo_onpolicy") == "me/eug-dpo-aya8b_dpo_onpolicy"
    assert hub.resolve_repo_id({"namespace": "me", "repo_id": "org/x"}, "r") == "org/x"


def test_final_upload_skips_checkpoints_merged_wandb():
    files = ["adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "run_info.json",
             "trainer_state.json", "samples.jsonl", "eval_results.json",
             "checkpoint-50/adapter_model.safetensors", "checkpoint-50/optimizer.pt",
             "merged/model-00001-of-00004.safetensors", "wandb/run-1/files/config.yaml",
             "_hub/last-checkpoint/trainer_state.json"]
    kept = set(filter_repo_objects(files, ignore_patterns=hub.IGNORE))
    assert kept == {"adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "run_info.json",
                    "trainer_state.json", "samples.jsonl", "eval_results.json"}


class _Done:
    def done(self):
        return True

    def result(self):
        return None


class _FakeApi:
    def __init__(self):
        self.calls = []

    def upload_folder(self, **kw):
        self.calls.append(kw)
        return _Done() if kw.get("run_as_future") else "url"


class _State:
    is_world_process_zero = True
    global_step = 50


def test_checkpoint_upload_goes_to_last_checkpoint(tmp_path):
    (tmp_path / "checkpoint-50").mkdir()
    cb = hub.HubUploadCallback("me/r", tmp_path, api=_FakeApi())
    cb.on_save(None, _State(), None)
    assert cb.api.calls[0]["path_in_repo"] == "last-checkpoint"
    assert cb.api.calls[0]["folder_path"] == tmp_path / "checkpoint-50"
    cb.upload_final()
    assert cb.api.calls[1]["ignore_patterns"] == hub.IGNORE and "path_in_repo" not in cb.api.calls[1]
