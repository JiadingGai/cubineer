import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

WORKER = Path(__file__).resolve().parents[1] / "python/worker.py"


@pytest.mark.parametrize("version,operation", [(5, "metadata"), (1, "invalid")])
def test_protocol_rejects_invalid_request(tmp_path, version, operation):
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {"version": version, "id": "test", "operation": operation, "payload": {}}
        )
    )
    result = subprocess.run(
        [sys.executable, str(WORKER), str(request)],
        capture_output=True,
        text=True,
        check=True,
    )
    response = json.loads(result.stdout)
    assert response["id"] == "test"
    assert response["error"]["type"] == "ValueError"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_mismatch_is_a_worker_result(tmp_path, monkeypatch, capfd, bad):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(WORKER.parent))
    import worker
    import workload

    request = tmp_path / "request.json"
    request.write_text('{"version":1,"id":"n","operation":"workload","payload":{}}')
    monkeypatch.setattr(sys, "argv", [str(WORKER), str(request)])
    ref, opt = torch.zeros(1), torch.full((1,), bad)
    comparison = workload.compare_outputs(torch, ref, opt, 0.01, 0.1)
    monkeypatch.setattr(workload, "execute", lambda _: {"comparison": comparison})
    worker.main()
    response = json.loads(capfd.readouterr().out)
    assert "error" not in response, response.get("error")
    result = response["result"]["comparison"]
    assert result["correct"] is False
    assert result["details"] == {"max_idx": 0, "ref_val": 0.0, "nonfinite": True}


def test_worker_keeps_native_output_off_protocol_stdout(tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_bytes(WORKER.read_bytes())
    (tmp_path / "workload.py").write_text(
        "import atexit\n"
        "import os\n"
        "def execute(payload):\n"
        "    print('Python diagnostic')\n"
        "    os.write(1, b'native diagnostic\\n')\n"
        "    atexit.register(os.write, 1, b'late diagnostic\\n')\n"
        "    return {}\n"
    )
    request = tmp_path / "request.json"
    request.write_text('{"version":1,"id":"logs","operation":"workload","payload":{}}')
    result = subprocess.run(
        [sys.executable, str(worker), str(request)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == {"version": 1, "id": "logs", "result": {}}
    assert result.stderr.splitlines() == [
        "Python diagnostic",
        "native diagnostic",
        "late diagnostic",
    ]


def test_gpu_workload_never_falls_back_to_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("requires a CPU-only host")
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "version": 1,
                "id": "cpu",
                "operation": "workload",
                "payload": {"output_dir": str(tmp_path)},
            }
        )
    )
    result = subprocess.run(
        [sys.executable, str(WORKER), str(request)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == {
        "version": 1,
        "id": "cpu",
        "error": {
            "type": "RuntimeError",
            "message": "GPU evaluation requires CUDA; no CPU fallback",
        },
    }


def test_metadata_uses_selected_gpu(monkeypatch):
    monkeypatch.syspath_prepend(str(WORKER.parent))
    import worker

    capability = Mock(
        side_effect=lambda: (
            (9, 0) if os.environ["CUDA_VISIBLE_DEVICES"] == "5" else (8, 0)
        )
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=capability,
                get_device_name=lambda: "synthetic GPU",
            ),
            __version__="synthetic",
            version=SimpleNamespace(cuda="synthetic"),
        ),
    )
    with patch.dict(os.environ):
        result = worker.dispatch(
            {"version": 1, "operation": "metadata", "payload": {"gpu_id": 5}}
        )
    assert result["capability"] == [9, 0]
    capability.assert_called_once_with()
