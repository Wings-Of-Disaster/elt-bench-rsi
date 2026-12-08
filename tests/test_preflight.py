import json
from pathlib import Path
import subprocess
import sys

from elt_rlvr.preflight import REQUIRED, readiness


ROOT = Path(__file__).resolve().parents[1]


def test_preflight_reports_only_credential_presence_and_no_network(monkeypatch):
    import socket

    def forbidden(*args, **kwargs):
        raise AssertionError("Offline preflight attempted network access")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    secret = "preflight_secret_canary_761"
    report = readiness(ROOT / "missing_metadata", ROOT / "missing_gold", ["books"],
                       environ={key: secret for key in REQUIRED})
    serialized = json.dumps(report)
    assert secret not in serialized
    assert all(report["environment_present"].values())
    assert not report["local_prerequisites_present"]
    assert report["tasks"][0]["error_type"] == "FileNotFoundError"
    assert report["network_calls"] == 0
    assert report["acceptance"]["tinker_optimizer_step"] == "no result"


def test_preflight_missing_keys_and_task_validation():
    report = readiness(ROOT, ROOT, ["../../bad"], environ={})
    assert set(report["environment_present"]) == set(REQUIRED)
    assert not any(report["environment_present"].values())
    assert report["tasks"][0]["error_type"] == "ValueError"


def test_zero_update_train_rejected_before_loading_recipe():
    result = subprocess.run([sys.executable, "-m", "elt_rlvr.cli", "train",
                             "--fixture", str(ROOT / "fixtures/orders.json"),
                             "--model", "unused", "--steps", "0"],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "must be positive" in result.stderr
    assert "Missing environment" not in result.stderr


def test_doctor_writes_missing_prerequisites_and_exits_nonzero(tmp_path):
    path = tmp_path / "ready.json"
    result = subprocess.run([sys.executable, "-m", "elt_rlvr.cli", "doctor",
                             "--benchmark-root", str(tmp_path / "no_benchmark"),
                             "--gold-root", str(tmp_path), "--output", str(path)],
                            capture_output=True, text=True)
    assert result.returncode == 2
    report = json.loads(path.read_text())
    assert not report["local_prerequisites_present"]
    assert report["network_calls"] == 0
