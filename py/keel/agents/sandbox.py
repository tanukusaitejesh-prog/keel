"""Running model-written test code and static checks for the reviewer agent.

What this is and is not: generated tests run in a throwaway copy of the code under review, in a
separate Python process with a wall-clock timeout, an emptied environment (no API keys, no
DATABASE_URL), a temporary home and TEMP, and sockets disabled by a conftest. That stops the
accidents a model's test code can cause (hanging, reading secrets from the environment, calling
the network, writing into the real checkout). It is not a security boundary: the process runs as
the current user and could undo the socket patch on purpose. Use a container for hostile code.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

TEST_FILE = "test_review_generated.py"

# Loaded by pytest before the generated tests: refuse network connections.
_NO_NETWORK_CONFTEST = '''
import socket


def _blocked(*args, **kwargs):
    raise OSError("network access is disabled in the review sandbox")


socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
socket.getaddrinfo = _blocked
'''

_COUNTER = {"passed": "passed", "failed": "failed", "error": "errors", "skipped": "skipped"}


@dataclass
class TestOutcome:
    name: str
    outcome: str  # passed | failed | error | skipped
    message: str = ""


@dataclass
class PytestResult:
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    timed_out: bool = False
    #: True when pytest could not collect the file (syntax error, failing import, no tests).
    collection_error: bool = False
    tests: list[TestOutcome] = field(default_factory=list)
    output: str = ""

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.errors + self.skipped

    def outcome_of(self, name: str) -> str | None:
        return next((t.outcome for t in self.tests if t.name == name), None)

    def summary(self, max_chars: int = 1800) -> str:
        """What the model sees: counts, then each failure, cut to max_chars."""
        if self.timed_out:
            head = "TIMEOUT: the tests did not finish in time (an infinite loop or a very slow test?)."
        elif self.collection_error:
            head = "COLLECTION ERROR: pytest could not import or parse the test file, or found no tests."
        else:
            head = f"{self.passed} passed, {self.failed} failed, {self.errors} errors, {self.skipped} skipped."
        bad = [t for t in self.tests if t.outcome in ("failed", "error")]
        text = "\n".join([head] + [f"- {t.outcome.upper()} {t.name}: {t.message}" for t in bad])
        if self.collection_error or self.timed_out:
            text += "\n\npytest output (tail):\n" + self.output[-1200:]
        return text if len(text) <= max_chars else text[: max_chars - 20] + "\n...(truncated)"


def _clean_env(home: Path) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "USERPROFILE": str(home),
        "TMP": str(home),
        "TEMP": str(home),
        "TMPDIR": str(home),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
    }
    for k in ("SYSTEMROOT", "SystemRoot", "COMSPEC", "PATHEXT", "WINDIR"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def scratch_root() -> Path:
    """Where sandboxes are created: KEEL_SANDBOX_DIR, or the system temp directory."""
    root = Path(os.environ.get("KEEL_SANDBOX_DIR") or tempfile.gettempdir()) / "keel-sandbox"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _short(msg: str | None, limit: int = 300) -> str:
    msg = " ".join((msg or "").split())
    return msg if len(msg) <= limit else msg[: limit - 3] + "..."


def _parse_junit(path: Path) -> list[TestOutcome]:
    out: list[TestOutcome] = []
    for case in ET.parse(path).getroot().iter("testcase"):
        name = case.get("name", "?")
        cls = (case.get("classname") or "").split(".")[-1]
        if cls.startswith("Test"):
            name = f"{cls}::{name}"
        failure, error, skipped = case.find("failure"), case.find("error"), case.find("skipped")
        if failure is not None:
            out.append(TestOutcome(name, "failed", _short(failure.get("message") or failure.text)))
        elif error is not None:
            out.append(TestOutcome(name, "error", _short(error.get("message") or error.text)))
        elif skipped is not None:
            out.append(TestOutcome(name, "skipped"))
        else:
            out.append(TestOutcome(name, "passed"))
    return out


def run_pytest(src_dir: str | Path, test_code: str, timeout_s: float = 60.0) -> PytestResult:
    """Copy src_dir to a fresh sandbox, add the generated test file, and run pytest on that file only."""
    root = Path(tempfile.mkdtemp(prefix="run-", dir=scratch_root()))
    try:
        work, home = root / "src", root / "home"
        home.mkdir()
        shutil.copytree(src_dir, work, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "conftest.py"))
        (work / TEST_FILE).write_text(test_code, encoding="utf-8")
        (work / "conftest.py").write_text(_NO_NETWORK_CONFTEST, encoding="utf-8")
        junit = root / "junit.xml"
        cmd = [sys.executable, "-I", "-m", "pytest", TEST_FILE, "-q", "-p", "no:cacheprovider", "--rootdir", str(work),
               "--tb=short", "--no-header", f"--junitxml={junit}"]
        res = PytestResult()
        try:
            proc = subprocess.run(cmd, cwd=work, env=_clean_env(home), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=timeout_s)
        except subprocess.TimeoutExpired as e:
            res.timed_out = True
            res.output = e.stdout if isinstance(e.stdout, str) else ""
            return res
        res.output = (proc.stdout or "") + (proc.stderr or "")
        if junit.exists():
            try:
                res.tests = _parse_junit(junit)
            except ET.ParseError:
                res.tests = []
        for t in res.tests:
            attr = _COUNTER[t.outcome]
            setattr(res, attr, getattr(res, attr) + 1)
        # pytest exit codes: 2 interrupted (collection errors), 3 internal error, 4 usage error, 5 no tests.
        if proc.returncode in (2, 3, 4, 5):
            res.collection_error = True
        return res
    finally:
        shutil.rmtree(root, ignore_errors=True)


@dataclass
class Finding:
    tool: str  # ruff | bandit
    code: str
    path: str
    line: int
    message: str
    severity: str = ""

    def to_json(self) -> dict[str, object]:
        return {"tool": self.tool, "code": self.code, "path": self.path, "line": self.line, "message": self.message,
                "severity": self.severity}


def _tool_env() -> dict[str, str]:
    keep = ("PATH", "SYSTEMROOT", "SystemRoot", "TEMP", "TMP", "HOME", "USERPROFILE", "PATHEXT", "COMSPEC", "WINDIR")
    return {k: v for k, v in os.environ.items() if k in keep}


def run_static_checks(src_dir: str | Path, paths: list[str], timeout_s: float = 60.0) -> list[Finding]:
    """ruff (syntax errors, pyflakes, flake8-bugbear and flake8-bandit rules) and bandit on the given
    files, relative to src_dir. Neither tool imports or runs the code."""
    src = Path(src_dir)
    files = [p for p in paths if p.endswith(".py") and (src / p).is_file()]
    if not files:
        return []
    out: list[Finding] = []
    ruff = shutil.which("ruff", path=str(Path(sys.executable).parent)) or shutil.which("ruff")
    if ruff:
        proc = subprocess.run([ruff, "check", "--no-cache", "--isolated", "--select", "E9,F,B,S", "--output-format", "json", *files],
                              cwd=src, env=_tool_env(), capture_output=True, text=True, encoding="utf-8", timeout=timeout_s)
        try:
            for f in json.loads(proc.stdout or "[]"):
                rel = os.path.relpath(f["filename"], src).replace("\\", "/")
                out.append(Finding("ruff", f.get("code") or "?", rel, int(f["location"]["row"]), f.get("message", "")))
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    proc = subprocess.run([sys.executable, "-m", "bandit", "-q", "-f", "json", *files], cwd=src, env=_tool_env(),
                          capture_output=True, text=True, encoding="utf-8", timeout=timeout_s)
    try:
        for r in json.loads(proc.stdout or "{}").get("results", []):
            rel = os.path.relpath(os.path.join(src, r["filename"]), src).replace("\\", "/")
            out.append(Finding("bandit", r.get("test_id", "?"), rel, int(r["line_number"]), r.get("issue_text", ""),
                               r.get("issue_severity", "")))
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    return out
