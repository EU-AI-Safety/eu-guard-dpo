"""Checks / deletes the Runpod pods of a SkyPilot cluster. Used by sky/guarded_launch.sh.

SkyPilot waits without a timeout for a Runpod pod to expose SSH; a pod whose container never starts
keeps billing until someone notices. This script lets the launcher spot that and delete the pod.

    python sky/runpod_watchdog.py check CLUSTER --stuck-min 10   # prints: none | booting | ready | stuck ...
    python sky/runpod_watchdog.py delete CLUSTER                 # deletes the cluster's pods

API key: RUNPOD_API_KEY, else ~/.runpod/config.toml ([default] api_key), as SkyPilot uses.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import tomllib
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.runpod.io/v2"


def _api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        cfg = tomllib.loads((Path.home() / ".runpod" / "config.toml").read_text())
        key = cfg["default"]["api_key"]
    return key


def _request(method: str, path: str):
    req = urllib.request.Request(
        API + path,
        method=method,
        headers={"Authorization": f"Bearer {_api_key()}", "User-Agent": "eug-dpo-watchdog"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read()
    return json.loads(body) if body else None


def cluster_pods(pods: list[dict], cluster: str) -> list[dict]:
    """SkyPilot names pods <cluster>-<8 hex>-head / -worker."""
    pat = re.compile(rf"^{re.escape(cluster)}-[0-9a-f]{{8}}-(head|worker)$")
    return [p for p in pods if pat.match(p.get("name") or "")]


def has_ssh(pod: dict) -> bool:
    """Same test as SkyPilot's provisioner: direct SSH, or a public TCP mapping for port 22."""
    if (pod.get("ssh") or {}).get("direct"):
        return True
    for port in (pod.get("runtime") or {}).get("ports") or []:
        if port.get("private") == 22 and port.get("ip") and port.get("public"):
            return True
    return False


def age_min(pod: dict, now: datetime) -> float:
    created = datetime.fromisoformat(pod["createdAt"].replace("Z", "+00:00"))
    return (now - created).total_seconds() / 60


def classify(pods: list[dict], stuck_min: float, now: datetime | None = None) -> str:
    """none: no pod yet. ready: every pod reachable. stuck: a pod older than stuck_min without SSH."""
    if not pods:
        return "none"
    now = now or datetime.now(timezone.utc)
    stuck = [p for p in pods if not has_ssh(p) and age_min(p, now) >= stuck_min]
    if stuck:
        desc = ", ".join(
            f"{p['id']} ({(p.get('gpu') or {}).get('id', '?')}, {p.get('dataCenterId', '?')}, "
            f"status {p.get('status')}, {age_min(p, now):.0f} min, no SSH)"
            for p in stuck
        )
        return f"stuck: {desc}"
    if all(has_ssh(p) for p in pods):
        return "ready"
    return "booting"


def list_pods() -> list[dict]:
    return (_request("GET", "/pods") or {}).get("pods", [])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["check", "delete"])
    ap.add_argument("cluster")
    ap.add_argument("--stuck-min", type=float, default=10)
    args = ap.parse_args()

    if args.action == "check":
        try:
            print(classify(cluster_pods(list_pods(), args.cluster), args.stuck_min))
        except Exception as e:  # a failed poll must not abort the launch; try again next poll
            print(f"unknown: {type(e).__name__}: {e}")
        return 0

    for _ in range(10):
        pods = cluster_pods(list_pods(), args.cluster)
        if not pods:
            print(f"no Runpod pods left for cluster {args.cluster}")
            return 0
        for p in pods:
            print(f"deleting pod {p['id']} ({p['name']})")
            try:
                _request("DELETE", f"/pods/{p['id']}")
            except Exception as e:
                print(f"  delete failed: {e}", file=sys.stderr)
        time.sleep(5)
    print(f"WARNING: pods for {args.cluster} still listed; delete them in the Runpod console", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
