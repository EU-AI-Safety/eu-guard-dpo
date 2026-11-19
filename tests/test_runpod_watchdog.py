import importlib.util
from datetime import datetime, timezone
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "runpod_watchdog", Path(__file__).resolve().parents[1] / "sky" / "runpod_watchdog.py"
)
wd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wd)

NOW = datetime(2026, 11, 18, 17, 0, tzinfo=timezone.utc)


def pod(name="pilot-a443883b-head", minutes=0, ssh=None, ports=None):
    created = NOW.timestamp() - minutes * 60
    return {
        "id": "abc",
        "name": name,
        "status": "RUNNING",
        "createdAt": datetime.fromtimestamp(created, timezone.utc).isoformat().replace("+00:00", "Z"),
        "ssh": {"direct": ssh, "proxy": {"host": "ssh.runpod.io"}},
        "runtime": {"ports": ports} if ports is not None else None,
    }


def test_cluster_pods_matches_only_this_cluster():
    pods = [pod("pilot-a443883b-head"), pod("pilot2-a443883b-head"), pod("dpo-rp-0123abcd-head"), pod("x")]
    assert [p["name"] for p in wd.cluster_pods(pods, "pilot")] == ["pilot-a443883b-head"]


def test_classify():
    assert wd.classify([], 10, NOW) == "none"
    assert wd.classify([pod(minutes=3)], 10, NOW) == "booting"
    # the real failure: RUNNING, runtime None, only the proxy SSH -> stuck after the limit
    assert wd.classify([pod(minutes=12)], 10, NOW).startswith("stuck")
    assert wd.classify([pod(minutes=12, ssh={"host": "1.2.3.4", "port": 2222})], 10, NOW) == "ready"
    mapped = [{"private": 22, "public": 40022, "ip": "1.2.3.4", "type": "tcp"}]
    assert wd.classify([pod(minutes=12, ports=mapped)], 10, NOW) == "ready"
