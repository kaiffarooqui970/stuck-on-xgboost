import subprocess

import pytest

from common import PRIVATE, ROOT
from sandbox import run_script


def run(tmp_path, code, timeout=60):
    work, trace = tmp_path / "work", tmp_path / "trace"
    work.mkdir(exist_ok=True)
    trace.mkdir(exist_ok=True)
    (work / "s.py").write_text(code)
    return run_script(work / "s.py", work, trace, 10, timeout)


def test_no_network(tmp_path):
    # a server on this machine: without the sandbox the connection would succeed
    code = ("import socket\n"
            "try:\n    socket.create_connection(('127.0.0.1', PORT), 3); print('CONNECTED')\n"
            "except OSError as e: print('BLOCKED', e)\n")
    import socket
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        socket.create_connection(("127.0.0.1", port), 3).close()
        out, _ = run(tmp_path, code.replace("PORT", str(port)))
    assert "BLOCKED" in out and "CONNECTED" not in out


def test_no_writing_outside_run_folder(tmp_path):
    target = ROOT / "results" / "sandbox_probe.txt"
    out, _ = run(tmp_path, f"open('inside.txt','w').write('x'); print('inside ok')\n"
                           f"try:\n    open({str(target)!r},'w').write('x'); print('WROTE')\n"
                           f"except OSError as e: print('BLOCKED', e)\n")
    assert "inside ok" in out and "BLOCKED" in out and not target.exists()


@pytest.mark.parametrize("path", [PRIVATE / "t01_labels.csv", ROOT / "data" / "tables.json", ROOT / "PLAN.md"])
def test_no_reading_private(tmp_path, path):
    assert path.exists()
    out, _ = run(tmp_path, f"try:\n    print(open({str(path)!r}).read()); print('READ')\n"
                           f"except OSError as e: print('BLOCKED', e)\n")
    assert "BLOCKED" in out and "READ" not in out


def test_time_limit(tmp_path):
    out, code = run(tmp_path, "import time\ntime.sleep(30)\n", timeout=2)
    assert code is None
