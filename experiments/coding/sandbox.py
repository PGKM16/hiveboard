"""Run a model's Python programs: text in, text out, with limits.

This guards against programs that hang, fill the memory or disk, or look around by accident. The
program gets an almost empty environment (no API keys), an empty working folder and, when we are
root as on Kaggle, an unprivileged user and, where the machine allows it, no network. It is not a
wall against a determined attacker: use it on a throwaway machine such as a Kaggle notebook.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from functools import lru_cache

_SLOTS = threading.Semaphore(max(1, os.cpu_count() or 1))  # one program per core, so time limits mean the same for all
_PYTHON = shutil.which("python3", path="/usr/local/bin:/usr/bin:/bin") or sys.executable
_NOBODY = 65534
# sets the limits inside the new process, then runs the program as __main__
_START = """
import resource as r, sys
for what, most in ((r.RLIMIT_CPU, int(sys.argv[2])), (r.RLIMIT_AS, 2 << 30), (r.RLIMIT_FSIZE, 10 << 20), (r.RLIMIT_NPROC, 256)):
    r.setrlimit(what, (most, most))
source = open(sys.argv[1]).read()
sys.argv = ["main.py"]
exec(compile(source, "main.py", "exec"), {"__name__": "__main__"})
"""


@lru_cache(maxsize=1)
def _wrapper() -> tuple[list, dict]:
    """How to start a program with as few rights as this machine allows: (command prefix, Popen options)."""
    if os.geteuid() != 0:
        return [], {}
    offline = ["unshare", "--net", f"--setgid={_NOBODY}", f"--setuid={_NOBODY}"]
    try:
        if subprocess.run([*offline, _PYTHON, "-c", ""], capture_output=True, timeout=20).returncode == 0:
            return offline, {}
    except (OSError, subprocess.TimeoutExpired):
        pass
    return [], {"user": _NOBODY, "group": _NOBODY, "extra_groups": []}


@lru_cache(maxsize=200_000)
def run(code: str, stdin: str, timeout: float = 6.0) -> tuple[str, str, str]:
    """(status, stdout, stderr); status is "ok", "error" or "timeout"."""
    prefix, options = _wrapper()
    with _SLOTS, tempfile.TemporaryDirectory() as folder:
        os.chmod(folder, 0o755)
        work = os.path.join(folder, "work")
        os.mkdir(work)
        os.chmod(work, 0o777)
        path = os.path.join(folder, "main.py")
        with open(path, "w", encoding="utf-8", errors="replace") as f:
            f.write(code)
        with open(os.path.join(folder, "in"), "w+", encoding="utf-8", errors="replace") as given, \
             open(os.path.join(folder, "out"), "w+b") as out, open(os.path.join(folder, "err"), "w+b") as err:
            given.write(stdin)
            given.seek(0)
            process = subprocess.Popen(
                [*prefix, _PYTHON, "-I", "-c", _START, path, str(int(timeout) + 1)],
                stdin=given, stdout=out, stderr=err, cwd=work, start_new_session=True,
                env={"PATH": "/usr/bin:/bin", "HOME": work, "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1"}, **options,
            )
            try:
                status = "ok" if process.wait(timeout) == 0 else "error"
            except subprocess.TimeoutExpired:
                status = "timeout"
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)  # whatever it started, too
                except ProcessLookupError:
                    pass
                process.wait()
            out.seek(0), err.seek(0)
            return status, out.read().decode("utf-8", "replace"), err.read()[-2000:].decode("utf-8", "replace")
