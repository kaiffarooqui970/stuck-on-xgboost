"""Run untrusted Python with no network, no writing outside the run folder and no way to read the hidden labels.

macOS: sandbox-exec, as in the first version.
Linux (Kaggle): a throw-away copy of the run folder, used by a user account without rights to the project folder.
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from common import OFFLINE_ENV, PRIVATE, PYTHON, ROOT, STUDY_ENV, TRACER, WEIGHTS

AGENT_UID = 4242                     # Linux: an account that owns nothing
LINUX = sys.platform.startswith("linux")


def profile(work_dir):
    work = Path(work_dir).resolve()
    q = lambda p: f'"{p}"'
    # In this language the LAST matching rule wins.
    return "\n".join([
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
        f'(allow file-write* (subpath {q(work)}) (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/dev"))',
        '(deny file-read* (subpath "/Users"))',
        '(allow file-read-metadata (subpath "/Users"))',
        f"(allow file-read* (subpath {q(ROOT / '.venv')}) (subpath {q(WEIGHTS)}) (subpath {q(TRACER)}) (subpath {q(work)}))",
        f"(deny file-read* (subpath {q(PRIVATE)}))",
    ])


def _drop_rights():
    return ["setpriv", f"--reuid={AGENT_UID}", f"--regid={AGENT_UID}", "--clear-groups", "--no-new-privs", "--"]


_isolated = None


def network_isolation():
    """True if this Linux machine lets us give a script its own empty network."""
    global _isolated
    if _isolated is None:
        try:
            _isolated = subprocess.run(["unshare", "-n", "--", *_drop_rights(), "true"],
                                       capture_output=True, timeout=20).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _isolated = False
    return _isolated


def _execute(command, cwd, env, out_path, timeout):
    with open(out_path, "wb") as out:
        p = subprocess.Popen(command, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            code = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)     # also stops anything the script left behind
            except ProcessLookupError:
                pass
            if LINUX:
                subprocess.run(["pkill", "-9", "-U", str(AGENT_UID)], capture_output=True)
            p.wait()
    with open(out_path, "rb") as f:
        f.seek(max(0, Path(out_path).stat().st_size - 20000))
        return f.read().decode("utf-8", "replace"), code


def _env(python, home, tracer, trace_dir, n_test):
    return {"PATH": f"{python.parent}:/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(home), "LANG": "en_US.UTF-8",
            "MPLCONFIGDIR": str(home), "PYTHONPATH": str(tracer), "PYTHONDONTWRITEBYTECODE": "1",
            "TRACE_DIR": str(trace_dir), "TRACE_N_TEST": str(n_test), **STUDY_ENV, **OFFLINE_ENV}


def _chown(folder):
    for path in [folder, *folder.rglob("*")]:
        os.chown(path, AGENT_UID, AGENT_UID, follow_symlinks=False)


def _run_linux(script, work_dir, trace_dir, n_test, timeout):
    if os.geteuid() != 0:
        raise RuntimeError("The Linux protection needs root, as on Kaggle.")
    os.chmod(ROOT, 0o700)                            # other accounts cannot enter the project at all
    work_dir, trace_dir = Path(work_dir), Path(trace_dir)
    python = Path(os.path.realpath(ROOT / ".venv")) / "bin" / "python"
    weights = Path(os.path.realpath(WEIGHTS))
    box = Path(tempfile.mkdtemp(prefix="agent_"))
    try:
        os.chmod(box, 0o755)
        work, trace, home, tracer = box / "work", box / "trace", box / "home", box / "tracer"
        shutil.copytree(work_dir, work, symlinks=True)
        shutil.copytree(trace_dir, trace)
        shutil.copytree(TRACER, tracer, ignore=shutil.ignore_patterns("__pycache__"))
        home.mkdir()
        for folder in (work, trace, home):
            _chown(folder)
            os.chmod(folder, 0o700)
        env = _env(python, home, tracer, trace, n_test)
        env.update(HF_HOME=str(weights / "hf"), TABPFN_MODEL_CACHE_DIR=str(weights / "tabpfn"),
                   USER="agent", LOGNAME="agent", CUDA_VISIBLE_DEVICES=os.environ.get("AGENT_GPU", ""))
        command = [*_drop_rights(), str(python), str(work / Path(script).name)]
        if os.environ.get("LD_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]      # where Kaggle keeps the graphics card driver
        if network_isolation():
            command = ["unshare", "-n", "--", *command]
        else:
            env["BLOCK_NETWORK"] = "1"               # then the tracer refuses internet connections
        result = _execute(command, work, env, box / "output.txt", timeout)
        for source, target in ((work, work_dir), (trace, trace_dir)):
            shutil.rmtree(target)
            # links are left out: they could point at files the account itself may not read
            shutil.copytree(source, target, ignore=lambda d, names: [n for n in names if (Path(d) / n).is_symlink()])
        return result
    finally:
        shutil.rmtree(box, ignore_errors=True)


def run_script(script, work_dir, trace_dir, n_test, timeout):
    """Returns (output text, exit code or None if it timed out)."""
    if LINUX:
        return _run_linux(script, work_dir, trace_dir, n_test, timeout)
    with tempfile.TemporaryDirectory() as home:
        env = _env(PYTHON, home, TRACER, trace_dir, n_test)
        command = ["/usr/bin/sandbox-exec", "-p", profile(work_dir), str(PYTHON), str(script)]
        return _execute(command, work_dir, env, Path(home) / "output.txt", timeout)
