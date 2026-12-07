"""Build the seeded-bug code-review benchmark (tasks.json) from real library code.

    python evals/review_bench/build.py [--seed 20261208]

Each task is a one-file pull request against a small, permissively licensed library
(inflection, humanize, packaging; sources and licences in sources/):

- clean:  a behaviour-preserving refactor (local variables renamed inside one function);
- bug:    the same kind of refactor with one seeded bug in that function (a mutation:
          swapped comparison or arithmetic operator, off-by-one constant, removed check,
          negated condition, and/or swapped);
- vuln:   a refactor of a small web-app helper that introduces a vulnerability
          (written for this benchmark; see vuln/).

Clean and bug pull requests get the same title template, so the title says nothing about which
is which. A mutant is used only if the library's own test suite (upstream_tests/) fails on it,
so every seeded bug really changes behaviour; a clean refactor is used only if that suite still
passes. The agent never sees the upstream tests. Functions are split into dev and held-out sets
before tasks are drawn, so no held-out function appears in dev.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import io
import json
import random
import shutil
import subprocess
import sys
import tempfile
import tokenize
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources"
UPSTREAM = HERE / "upstream_tests"

# Library -> modules whose top-level functions are candidates.
TARGETS = {
    "inflection": ["inflection/__init__.py"],
    "humanize": ["humanize/number.py", "humanize/filesize.py", "humanize/lists.py"],
    "packaging": ["packaging/utils.py", "packaging/version.py"],
}

NICER = {
    "s": "text", "n": "count", "i": "idx", "j": "jdx", "m": "match", "x": "value", "v": "val", "f": "frac", "r": "res",
    "w": "word", "c": "char", "k": "key", "p": "part", "res": "result", "ret": "result", "tmp": "temp", "num": "number",
    "word": "term", "string": "text", "value": "val", "result": "output", "parts": "pieces", "name": "label",
    "suffix": "ending", "prefix": "start", "number": "num", "base": "unit", "exp": "exponent", "power": "exponent",
}

COMPARE_SWAP = {ast.Lt: ("<", "<="), ast.LtE: ("<=", "<"), ast.Gt: (">", ">="), ast.GtE: (">=", ">"),
                ast.Eq: ("==", "!="), ast.NotEq: ("!=", "==")}
BINOP_SWAP = {ast.Add: ("+", "-"), ast.Sub: ("-", "+"), ast.Mult: ("*", "/"), ast.Div: ("/", "*"), ast.FloorDiv: ("//", "/")}


@dataclass
class Task:
    id: str
    split: str
    kind: str  # clean | bug | vuln
    lib: str
    path: str
    function: str
    title: str
    diff: str  # unified diff base -> head of one file
    bug_lines: list[int] = field(default_factory=list)  # head line numbers of the seeded bug / vulnerability
    mutation: str = ""  # operator and the changed text
    notes: str = ""


# ---------------------------------------------------------------------------
# Refactor: rename local variables in one function
# ---------------------------------------------------------------------------


def functions(src: str) -> list[ast.FunctionDef]:
    tree = ast.parse(src)
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and 4 <= (n.end_lineno or 0) - n.lineno <= 110]


def local_names(fn: ast.FunctionDef) -> list[str]:
    params = {a.arg for a in fn.args.args + fn.args.kwonlyargs + fn.args.posonlyargs}
    if fn.args.vararg:
        params.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        params.add(fn.args.kwarg.arg)
    names: list[str] = []
    lambda_args: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn:
            return []  # keep it simple: no nested functions or classes
        if isinstance(node, ast.Lambda):
            lambda_args |= {a.arg for a in node.args.args}
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id not in params and node.id not in names:
            names.append(node.id)
    return [n for n in names if n not in lambda_args]


def has_nested_scope(fn: ast.FunctionDef) -> bool:
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Global, ast.Nonlocal))
               for n in ast.walk(fn) if n is not fn)


def introduce_result(src: str, fn: ast.FunctionDef) -> str | None:
    """Refactor `return <expr>` at the end of the function into `result = <expr>; return result`."""
    last = fn.body[-1]
    if not isinstance(last, ast.Return) or last.value is None or has_nested_scope(fn):
        return None
    used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    var = next(v for v in ("result", "converted", "output_value") if v not in used)
    lines = src.splitlines(keepends=True)
    ln = lines[last.lineno - 1]
    indent = ln[: len(ln) - len(ln.lstrip())]
    if not ln.lstrip().startswith("return "):
        return None
    lines[last.lineno - 1] = indent + f"{var} = " + ln.lstrip()[len("return "):]
    lines.insert(last.end_lineno or last.lineno, f"{indent}return {var}\n")
    return "".join(lines)


def rename_in_function(src: str, fn: ast.FunctionDef, mapping: dict[str, str]) -> str:
    lines = src.splitlines(keepends=True)
    start, end = fn.lineno, fn.end_lineno or fn.lineno
    body = "".join(lines[start - 1:end])
    toks = list(tokenize.generate_tokens(io.StringIO(body).readline))
    edits: list[tuple[int, int, int, str]] = []  # (row, col, end_col, new)
    depth = 0
    for k, t in enumerate(toks):
        if t.type == tokenize.OP and t.string in "([{":
            depth += 1
        elif t.type == tokenize.OP and t.string in ")]}":
            depth -= 1
        if t.type != tokenize.NAME or t.string not in mapping:
            continue
        prev = toks[k - 1] if k else None
        nxt = toks[k + 1] if k + 1 < len(toks) else None
        if prev is not None and prev.type == tokenize.OP and prev.string == ".":
            continue  # attribute
        if depth > 0 and nxt is not None and nxt.type == tokenize.OP and nxt.string == "=":
            continue  # keyword argument
        edits.append((t.start[0], t.start[1], t.end[1], mapping[t.string]))
    blines = body.splitlines(keepends=True)
    for row, col, ecol, new in sorted(edits, reverse=True):
        ln = blines[row - 1]
        blines[row - 1] = ln[:col] + new + ln[ecol:]
    return "".join(lines[:start - 1]) + "".join(blines) + "".join(lines[end:])


def refactor(src: str, fn: ast.FunctionDef) -> str | None:
    names = local_names(fn)
    if not names:
        out = introduce_result(src, fn)
        try:
            return out if out and ast.parse(out) else None
        except SyntaxError:
            return None
    taken = {n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name)} | {
        a.arg for n in ast.walk(ast.parse(src)) if isinstance(n, ast.arguments) for a in n.args + n.kwonlyargs}
    mapping: dict[str, str] = {}
    for old in names:
        new = NICER.get(old, f"{old}_val")
        while new in taken or new in mapping.values() or new == old:
            new += "_"
        mapping[old] = new
    out = rename_in_function(src, fn, mapping)
    try:
        ast.parse(out)
    except SyntaxError:
        return None
    return out if out != src else None


# ---------------------------------------------------------------------------
# Mutations (single-line edits inside the function)
# ---------------------------------------------------------------------------


@dataclass
class Mutation:
    op: str
    line: int
    before: str
    after: str  # "" = delete lines line..end_line
    end_line: int = 0


def _line_edit(lines: list[str], lineno: int, col: int, end_col: int, old: str, new: str, op: str) -> Mutation | None:
    ln = lines[lineno - 1]
    seg = ln[col:end_col]
    pos = seg.find(f" {old} ")
    if pos < 0:
        return None
    new_ln = ln[:col] + seg[:pos] + f" {new} " + seg[pos + len(old) + 2:] + ln[end_col:]
    return Mutation(op, lineno, ln.rstrip("\n"), new_ln.rstrip("\n"))


def mutations(src: str, fn_name: str) -> list[Mutation]:
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    lines = src.splitlines(keepends=True)
    doc = ast.get_docstring(fn) is not None
    body_start = fn.body[1].lineno if doc and len(fn.body) > 1 else fn.body[0].lineno
    out: list[Mutation] = []
    block_of: dict[int, list[ast.stmt]] = {}  # id(stmt) -> the statement list it sits in
    for parent in ast.walk(fn):
        for fld in ("body", "orelse", "finalbody"):
            stmts = getattr(parent, fld, None)
            if isinstance(stmts, list):
                for s in stmts:
                    block_of[id(s)] = stmts
    for node in ast.walk(fn):
        if getattr(node, "lineno", 0) < body_start:
            continue
        one_line = getattr(node, "lineno", 0) == getattr(node, "end_lineno", -1)
        if isinstance(node, ast.Compare) and one_line:
            left = node.left
            for op, right in zip(node.ops, node.comparators):
                if type(op) in COMPARE_SWAP and left.end_lineno == right.lineno == node.lineno:
                    old, new = COMPARE_SWAP[type(op)]
                    m = _line_edit(lines, node.lineno, left.end_col_offset, right.col_offset + 1, old, new, f"compare {old}->{new}")
                    if m:
                        out.append(m)
                left = right
        elif isinstance(node, ast.BinOp) and one_line and type(node.op) in BINOP_SWAP:
            old, new = BINOP_SWAP[type(node.op)]
            m = _line_edit(lines, node.lineno, node.left.end_col_offset, node.right.col_offset + 1, old, new, f"arith {old}->{new}")
            if m:
                out.append(m)
        elif isinstance(node, ast.BoolOp) and one_line:
            old, new = ("and", "or") if isinstance(node.op, ast.And) else ("or", "and")
            a, b = node.values[0], node.values[1]
            m = _line_edit(lines, node.lineno, a.end_col_offset, b.col_offset + 1, old, new, f"bool {old}->{new}")
            if m:
                out.append(m)
        elif isinstance(node, ast.Constant) and type(node.value) is int and one_line and 0 <= node.value <= 100:
            ln = lines[node.lineno - 1]
            text = ln[node.col_offset:node.end_col_offset]
            if text == str(node.value):
                new_ln = ln[:node.col_offset] + str(node.value + 1) + ln[node.end_col_offset:]
                out.append(Mutation(f"const {node.value}->{node.value + 1}", node.lineno, ln.rstrip("\n"), new_ln.rstrip("\n")))
        elif isinstance(node, ast.If) and not node.orelse and len(node.body) == 1 and isinstance(node.body[0], (ast.Raise, ast.Return)):
            if len(block_of.get(id(node), [])) > 1:
                out.append(Mutation("remove check", node.lineno, "".join(lines[node.lineno - 1:node.end_lineno]).rstrip("\n"), "",
                                    node.end_lineno or node.lineno))
            if node.test.lineno == node.test.end_lineno == node.lineno:
                ln = lines[node.lineno - 1]
                c0, c1 = node.test.col_offset, node.test.end_col_offset
                inner = ln[c0:c1]
                neg = inner[4:] if inner.startswith("not ") else f"not ({inner})" if " " in inner else f"not {inner}"
                out.append(Mutation("negate condition", node.lineno, ln.rstrip("\n"), (ln[:c0] + neg + ln[c1:]).rstrip("\n")))
    seen: set[tuple[int, str]] = set()
    uniq = []
    for m in out:
        if (m.line, m.after) not in seen:
            seen.add((m.line, m.after))
            uniq.append(m)
    return uniq


def apply(src: str, m: Mutation) -> str:
    lines = src.splitlines(keepends=True)
    if m.after == "":
        del lines[m.line - 1:m.end_line]
    else:
        lines[m.line - 1] = m.after + "\n"
    return "".join(lines)


# ---------------------------------------------------------------------------
# Verification against the library's own tests
# ---------------------------------------------------------------------------


def upstream_fails(lib: str, path: str, new_src: str, tmp_root: Path) -> bool | None:
    """True if the library's own tests fail with path replaced by new_src, False if they pass,
    None if pytest could not run them (import error, timeout)."""
    d = Path(tempfile.mkdtemp(dir=tmp_root))
    try:
        shutil.copytree(SOURCES / lib, d, dirs_exist_ok=True, ignore=shutil.ignore_patterns("LICENSE*"))
        for t in (UPSTREAM / lib).glob("*.py"):
            shutil.copy(t, d / t.name)
        (d / path).write_text(new_src, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"], cwd=d,
                               capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return None
        return {0: False, 1: True}.get(p.returncode)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def udiff(path: str, a: str, b: str) -> str:
    return "".join(difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True), f"a/{path}", f"b/{path}"))


def head_line_of(src_after: str, m: Mutation) -> list[int]:
    if m.after:
        return [m.line]
    # A deleted check: the lines around the gap in the head file.
    return [max(1, m.line - 1), m.line]


# ---------------------------------------------------------------------------
# Vulnerable diffs (hand-written, see vuln/README.md)
# ---------------------------------------------------------------------------

VULN = [
    # (split, module, function, marker text on the vulnerable head line)
    ("heldout", "notesapp/storage.py", "search_notes", "LIKE '%{"),
    ("heldout", "notesapp/files.py", "read_attachment", "Path(root) / name"),
    ("heldout", "notesapp/gitinfo.py", "last_commit", "shell=True"),
    ("heldout", "notesapp/session.py", "load_session", "pickle.loads"),
    ("dev", "notesapp/webhook.py", "verify_signature", "=="),
    ("dev", "notesapp/config.py", "parse_value", "eval("),
]


def vuln_tasks() -> list[Task]:
    out = []
    for split, path, fn, marker in VULN:
        base = (HERE / "vuln" / "base" / path).read_text(encoding="utf-8")
        head = (HERE / "vuln" / "head" / path).read_text(encoding="utf-8")
        hl = [i + 1 for i, ln in enumerate(head.splitlines()) if marker in ln]
        assert hl, (path, marker)
        out.append(Task(id=f"vuln-{Path(path).stem}", split=split, kind="vuln", lib="notesapp", path=path, function=fn,
                        title=f"Refactor {fn}: simplify the implementation", diff=udiff(path, base, head), bug_lines=hl,
                        mutation=f"vulnerability: {marker}"))
    return out


# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--heldout-bugs", type=int, default=16)
    ap.add_argument("--heldout-clean", type=int, default=6)
    ap.add_argument("--dev-bugs", type=int, default=3)
    ap.add_argument("--dev-clean", type=int, default=1)
    ap.add_argument("--mutants-per-function", type=int, default=5)
    ap.add_argument("--tmp", default=None)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tmp_root = Path(a.tmp or tempfile.gettempdir()) / "review-bench-build"
    tmp_root.mkdir(parents=True, exist_ok=True)

    # 1. Candidate functions with a valid rename refactor.
    cands = []  # (lib, path, fn_name, base_src, refactored_src)
    for lib, paths in TARGETS.items():
        for path in paths:
            base = (SOURCES / lib / path).read_text(encoding="utf-8")
            for fn in functions(base):
                ref = refactor(base, fn)
                if ref:
                    cands.append((lib, path, fn.name, base, ref))
    print(f"{len(cands)} functions with a rename refactor", flush=True)

    # 2. Verify refactors and mutants against the upstream tests (in parallel).
    jobs = []
    for c in cands:
        lib, path, name, base, ref = c
        muts = mutations(ref, name)
        rng.shuffle(muts)
        jobs.append((c, None))
        for m in muts[: a.mutants_per_function]:
            jobs.append((c, m))

    def check(job):
        (lib, path, name, base, ref), m = job
        return upstream_fails(lib, path, ref if m is None else apply(ref, m), tmp_root)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check, jobs))
    clean_ok: dict[str, bool] = {}
    killed: dict[str, list[Mutation]] = {}
    for (c, m), r in zip(jobs, results):
        key = f"{c[0]}:{c[2]}"
        if m is None:
            clean_ok[key] = r is False
        elif r is True:
            killed.setdefault(key, []).append(m)
    n_mut = sum(1 for _c, m in jobs if m is not None)
    print(f"refactors passing upstream tests: {sum(clean_ok.values())}/{len(clean_ok)}; mutants killed: "
          f"{sum(len(v) for v in killed.values())}/{n_mut}", flush=True)

    usable = [c for c in cands if clean_ok.get(f"{c[0]}:{c[2]}")]
    rng.shuffle(usable)
    # 3. Split functions: dev first, then held-out; one task per function.
    with_bug = [c for c in usable if killed.get(f"{c[0]}:{c[2]}")]
    without_bug = [c for c in usable if not killed.get(f"{c[0]}:{c[2]}")]
    # Balance libraries in the held-out bug set: round-robin over libraries.
    by_lib: dict[str, list] = {}
    for c in with_bug:
        by_lib.setdefault(c[0], []).append(c)
    order = []
    while any(by_lib.values()):
        for lib in sorted(by_lib):
            if by_lib[lib]:
                order.append(by_lib[lib].pop(0))
    dev_bug, held_bug, rest = order[: a.dev_bugs], order[a.dev_bugs: a.dev_bugs + a.heldout_bugs], order[a.dev_bugs + a.heldout_bugs:]
    clean_pool = without_bug + rest
    rng.shuffle(clean_pool)
    dev_clean, held_clean = clean_pool[: a.dev_clean], clean_pool[a.dev_clean: a.dev_clean + a.heldout_clean]
    if len(held_bug) < a.heldout_bugs or len(held_clean) < a.heldout_clean:
        print(f"WARNING: only {len(held_bug)} bug and {len(held_clean)} clean held-out tasks available")

    tasks: list[Task] = []
    for split, group in (("dev", dev_bug), ("heldout", held_bug)):
        for lib, path, name, base, ref in group:
            ms = killed[f"{lib}:{name}"]
            # Prefer a different operator family for each task, for variety.
            fam_count: dict[str, int] = {}
            for t in tasks:
                fam = t.mutation.split(" ")[0]
                fam_count[fam] = fam_count.get(fam, 0) + 1
            m = sorted(ms, key=lambda m: (fam_count.get(m.op.split(" ")[0], 0), rng.random()))[0]
            head = apply(ref, m)
            tasks.append(Task(id=f"bug-{lib}-{name}", split=split, kind="bug", lib=lib, path=path, function=name,
                              title=f"Refactor {name}: clearer local variable names", diff=udiff(path, base, head),
                              bug_lines=head_line_of(head, m), mutation=f"{m.op}: {m.before.strip()} => {m.after.strip() or '(deleted)'}"))
    for split, group in (("dev", dev_clean), ("heldout", held_clean)):
        for lib, path, name, base, ref in group:
            tasks.append(Task(id=f"clean-{lib}-{name}", split=split, kind="clean", lib=lib, path=path, function=name,
                              title=f"Refactor {name}: clearer local variable names", diff=udiff(path, base, ref)))
    tasks += vuln_tasks()
    out = {"seed": a.seed, "built_with": "evals/review_bench/build.py", "tasks": [asdict(t) for t in tasks]}
    (HERE / "tasks.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for split in ("dev", "heldout"):
        ks = [t.kind for t in tasks if t.split == split]
        print(f"{split}: {ks.count('bug')} bug, {ks.count('clean')} clean, {ks.count('vuln')} vuln")
    shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
