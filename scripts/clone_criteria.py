"""Clone criteria C1-C7 (DECISIONS.md 2026-12-11), as a GATE.

    venv\\Scripts\\python.exe scripts\\clone_criteria.py [--repo PATH] [--keep]

Clones the repo's COMMITTED HEAD into a temp directory, builds a clean venv
from requirements.txt, asserts all seven criteria, and exits 0 only if every
one passes; otherwise exit 1, naming each failed criterion. Exit 2 means it
refused to run (see SAFETY).

WHEN TO RUN -- ON A TRIGGER, NOT A SCHEDULE. Re-run whenever .gitignore,
requirements.txt or the fixture set changes: the three things that decide what
a clone contains. It is deliberately NOT named test_*.py, so the weekly
hard-assertion suite (scripts/test_*.py, RUNBOOK section 2) never picks it up
-- a clone plus a clean venv on every Tuesday is exactly what the trigger rule
exists to avoid.

IT TESTS WHAT IS COMMITTED. Uncommitted changes in the working tree are
invisible to it by construction: that is the point. Run it after committing.

THE SEVEN, as written in DECISIONS.md 2026-12-11:
  C1 the repo clones without error (and the clone is clean).
  C2 data/ and models/ hold exactly the six .gitkeep skeleton files plus the
     committed fixtures named in pin_canonical_inputs.FIXTURE_FILES -- nothing
     else.
  C3 .env.example exists and holds ODDS_API_KEY and nothing else; .env is
     absent; the README's setup instructions match the files that exist.
  C4 pip install -r requirements.txt resolves in a clean venv, every pin
     resolves to exactly its version, and pip check is clean.
  C5 import src.ingestion.odds, src.models.predict, src.features.engineer
     succeeds with no .env and no ODDS_API_KEY in the environment.
  C6 no import anywhere references a removed module.
  C7 every hard assertion whose inputs ship in the repo passes, and every
     other scripts/test_*.py either passes or stops with FileNotFoundError on
     a path under data/ or models/ -- never an AssertionError, a hash mismatch,
     an ImportError or a version conflict.

C7's COVERAGE IS SHALLOW, and a pass must not be read as more than it is: a
test that stops at its first missing-data read has only exercised what runs
before that read (usually imports and module setup). A real AssertionError
placed after a test's first data read is never reached. A C7 pass means
"nothing that ships is broken, and nothing fails for the wrong reason before
data is needed" -- NOT "the suite is verified from a clone".

SAFETY.
  * It refuses to evaluate the working tree, or anything inside it: the
    directory evaluated must be a separate git checkout whose origin is the
    repo. A pass computed on the working tree would certify files that may
    never have been committed -- the exact defect C2 and C7 exist to catch.
  * Everything it creates (the clone and the venv, several hundred MB) lives
    in one temp directory OUTSIDE the repo, removed in a finally block, and the
    removal is verified. --keep skips the removal for debugging and says so.
  * It clones with --no-hardlinks, so making the clone's read-only git objects
    writable for removal can never touch the source repo's object files.
"""
import argparse
import ast
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_REPO = Path(__file__).resolve().parent.parent

SKELETON = frozenset({
    "data/raw/.gitkeep",
    "data/raw/odds/.gitkeep",
    "data/features/.gitkeep",
    "data/predictions/.gitkeep",
    "data/_feature_backups/.gitkeep",
    "models/.gitkeep",
})

# C7: the hard assertions whose inputs ship in the repo, keyed by the shipped
# file's NAME PREFIX (so a re-cut of the same fixture, which only changes the
# cut date in the name, needs no edit here and stays three coordinated edits),
# each with the test that reads it and the PASS lines that must ALL appear in
# its output. The markers carry no numbers: the test prints them only when its
# own exact assertion holds, so the pinned values live in one place. Every
# entry of FIXTURE_FILES must match a prefix here -- an unregistered shipped
# input fails C7, so adding a NEW KIND of fixture forces a decision about which
# assertion it backs.
SHIPPED_INPUT_ASSERTIONS = {
    "qb_matrix_frozen_": (
        "scripts/test_calibrate.py",
        ("PASS: fixture sha256 matches",
         "PASS: fixture MAE (",
         "PASS: fixture bias ("),
    ),
}

ENV_EXAMPLE_KEYS = {"ODDS_API_KEY"}
C5_IMPORT = "import src.ingestion.odds, src.models.predict, src.features.engineer"
REMOVED_MODULES = frozenset({
    "src.features.blending",
    "src.features.role_change",
    "src.ingestion.weather",
})
TEST_TIMEOUT_S = 600

EXC_LINE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit))\b(.*)$")


class Refused(Exception):
    pass


# ----------------------------------------------------------------- helpers --

def _run(cmd, cwd=None, env=None, timeout=None):
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def _clean_env(venv_python):
    """An environment with no ODDS_API_KEY and nothing inherited that could
    make a clone pass by leaning on this machine's state."""
    keep = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "USERPROFILE",
            "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "APPDATA", "COMSPEC")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env["PATH"] = str(Path(venv_python).parent)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _is_within(child, parent):
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _rmtree(path):
    def make_writable_and_retry(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=make_writable_and_retry)
    else:
        shutil.rmtree(path, onerror=make_writable_and_retry)


def assert_is_separate_clone(clone, repo):
    """Refuse the working tree. The evaluated directory must be a git checkout,
    must not be the repo or lie inside it, and must have the repo as origin."""
    clone, repo = Path(clone).resolve(), Path(repo).resolve()
    if clone == repo or _is_within(clone, repo):
        raise Refused(f"{clone} is the working tree or inside it. This gate "
                      f"evaluates a CLONE of the committed HEAD, never the "
                      f"working tree.")
    if not (clone / ".git").exists():
        raise Refused(f"{clone} is not a git checkout.")
    rc, out = _run(["git", "-C", str(clone), "config", "--get",
                    "remote.origin.url"])
    if rc != 0 or not out.strip():
        raise Refused(f"{clone} has no origin remote, so it is not a clone.")
    origin = Path(out.strip())
    if not (origin.exists() and origin.resolve() == repo):
        raise Refused(f"{clone}'s origin is {out.strip()!r}, not {repo}.")


def pin_mismatches(requirements_text, freeze_text):
    """Compare NAME and VERSION only, case-insensitively, with '-' and '_'
    equivalent (PEP 503). Inline comments, whitespace and the case of the
    installed distribution name (flask resolves as Flask) are not differences.
    Returns [(name, wanted, got_or_None), ...]; empty means every pin exact."""
    def norm(name):
        return re.sub(r"[-_.]+", "-", name).lower()
    installed = {}
    for line in freeze_text.splitlines():
        m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*([^\s;#]+)", line)
        if m:
            installed[norm(m.group(1))] = m.group(2)
    out = []
    for line in requirements_text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*([^\s;]+)$", line)
        if not m:
            out.append((line, "an exact '==' pin", None))
            continue
        got = installed.get(norm(m.group(1)))
        if got != m.group(2):
            out.append((m.group(1), m.group(2), got))
    return out


def fixture_files(clone):
    """FIXTURE_FILES as committed, read by parsing (not importing) the clone's
    pin_canonical_inputs.py. Absent constant means no committed fixtures."""
    p = clone / "scripts" / "pin_canonical_inputs.py"
    if not p.exists():
        return ()
    for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and getattr(node.targets[0], "id", None) == "FIXTURE_FILES"):
            return tuple(ast.literal_eval(node.value))
    return ()


def removed_module_imports(clone):
    hits = []
    for py in sorted(clone.rglob("*.py")):
        rel = py.relative_to(clone)
        if rel.parts[0] in (".git", "venv"):
            continue
        try:
            tree = ast.parse(py.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError as e:
            hits.append((str(rel), f"unparseable: {e}"))
            continue
        pkg = ".".join(rel.with_suffix("").parts[:-1])
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    up = pkg.split(".")[: len(pkg.split(".")) - node.level + 1]
                    base = ".".join([p for p in up if p] + ([base] if base else []))
                names = [base] + [f"{base}.{a.name}" for a in node.names]
            for n in names:
                if any(n == m or n.startswith(m + ".") for m in REMOVED_MODULES):
                    hits.append((f"{rel}:{node.lineno}", n))
    return hits


def last_exception(output):
    last = None
    for line in output.splitlines():
        m = EXC_LINE.match(line.strip())
        if m:
            last = (m.group(1), m.group(2).strip())
    return last


# ---------------------------------------------------------------- criteria --

def evaluate(clone, repo, venv_python, results):
    """C2-C7 against an existing clone. Appends (criterion, ok, detail)."""
    assert_is_separate_clone(clone, repo)
    clone = Path(clone).resolve()

    def record(c, ok, detail):
        results.append((c, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {c}  {detail}")

    # C2 -- skeleton plus exactly the committed fixtures
    fixtures = fixture_files(clone)
    want = set(SKELETON) | {f"data/test_fixtures/{f}" for f in fixtures}
    have = {p.relative_to(clone).as_posix()
            for top in ("data", "models") if (clone / top).exists()
            for p in (clone / top).rglob("*") if p.is_file()}
    missing, extra = sorted(want - have), sorted(have - want)
    record("C2", not missing and not extra,
           f"{len(have)} file(s); expected skeleton {len(SKELETON)} + "
           f"{len(fixtures)} fixture(s)"
           + (f"; MISSING {missing}" if missing else "")
           + (f"; UNEXPECTED {extra}" if extra else ""))

    # C3 -- .env.example, no .env, README matches the files
    problems = []
    ex = clone / ".env.example"
    if not ex.exists():
        problems.append(".env.example absent")
    else:
        keys = {ln.split("=", 1)[0].strip()
                for ln in ex.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")}
        if keys != ENV_EXAMPLE_KEYS:
            problems.append(f".env.example keys {sorted(keys)}, want "
                            f"{sorted(ENV_EXAMPLE_KEYS)}")
    if (clone / ".env").exists():
        problems.append(".env is present in the clone")
    readme = (clone / "README.md").read_text(encoding="utf-8") \
        if (clone / "README.md").exists() else ""
    if "copy .env.example .env" not in readme:
        problems.append("README lacks 'copy .env.example .env'")
    refs = set()
    for mod in re.findall(r"-m\s+(src(?:\.\w+)+)", readme):
        refs.add(Path(*mod.split(".")).with_suffix(".py").as_posix())
    for scr in re.findall(r"\bscripts[\\/](\w+\.py)", readme):
        refs.add(f"scripts/{scr}")
    for name in ("RUNBOOK.md", "requirements.txt", ".env.example"):
        if name in readme:
            refs.add(name)
    absent = sorted(r for r in refs if not (clone / r).exists())
    if absent:
        problems.append(f"README names files the clone lacks: {absent}")
    record("C3", not problems,
           f"{len(refs)} README file reference(s) checked"
           + ("; " + "; ".join(problems) if problems else ""))

    # C4 -- exact pins and pip check (the install itself is checked by main)
    rc_f, freeze = _run([venv_python, "-m", "pip", "freeze",
                         "--disable-pip-version-check"])
    req = (clone / "requirements.txt").read_text(encoding="utf-8")
    mism = pin_mismatches(req, freeze)
    rc_c, chk = _run([venv_python, "-m", "pip", "check",
                      "--disable-pip-version-check"])
    npins = sum(1 for ln in req.splitlines() if ln.split("#", 1)[0].strip())
    record("C4", rc_f == 0 and not mism and rc_c == 0,
           f"{npins - len(mism)}/{npins} pins exact, "
           f"{len([ln for ln in freeze.splitlines() if '==' in ln])} packages, "
           f"pip check rc={rc_c}"
           + (f"; MISMATCH {mism}" if mism else "")
           + (f"; pip check: {chk.strip()[-300:]}" if rc_c else ""))

    env = _clean_env(venv_python)

    # C5 -- imports, no .env, no key
    rc, out = _run([venv_python, "-c", C5_IMPORT], cwd=clone, env=env)
    record("C5", rc == 0, "imports ok" if rc == 0 else out.strip()[-400:])

    # C6 -- no import of a removed module
    present = sorted(m for m in REMOVED_MODULES
                     if (clone / Path(*m.split("."))).with_suffix(".py").exists())
    hits = removed_module_imports(clone)
    record("C6", not hits and not present,
           f"{len(REMOVED_MODULES)} removed module(s) checked"
           + (f"; STILL PRESENT {present}" if present else "")
           + (f"; IMPORTED AT {hits}" if hits else ""))

    # C7 -- shipped-input assertions pass; everything else fails right or passes
    problems, rows = [], []
    unregistered = [f for f in fixtures
                    if not any(f.startswith(px) for px in SHIPPED_INPUT_ASSERTIONS)]
    if unregistered:
        problems.append(f"shipped fixture(s) with no registered assertion: "
                        f"{unregistered}")
    outputs = {}
    for t in sorted((clone / "scripts").glob("test_*.py")):
        rel = t.relative_to(clone).as_posix()
        try:
            rc, out = _run([venv_python, str(t)], cwd=clone, env=env,
                           timeout=TEST_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            rc, out = "TIMEOUT", ""
        outputs[rel] = out
        if rc == 0:
            rows.append((rel, "pass", ""))
            continue
        exc = last_exception(out)
        missing_rel = None
        if exc and exc[0] == "FileNotFoundError":
            m = re.search(r"['\"]([^'\"]+)['\"]\s*$", exc[1])
            if m:
                p = Path(m.group(1).replace("\\\\", "\\"))
                if not p.is_absolute():
                    p = clone / p
                if any(_is_within(p, clone / top) for top in ("data", "models")):
                    missing_rel = p.resolve().relative_to(clone).as_posix()
        if missing_rel:
            rows.append((rel, "stops on missing data", missing_rel))
        else:
            detail = f"rc={rc} " + (f"{exc[0]}{exc[1][:200]}" if exc else
                                    "no exception line (exited nonzero)")
            rows.append((rel, "WRONG FAILURE KIND", detail))
            problems.append(f"{rel}: {detail}")
    for px, (test, markers) in SHIPPED_INPUT_ASSERTIONS.items():
        matched = [f for f in fixtures if f.startswith(px)]
        if not matched:
            problems.append(f"registered fixture prefix {px!r} matches nothing "
                            f"in the committed FIXTURE_FILES {list(fixtures)}")
            continue
        out = outputs.get(test, "")
        absent_markers = [mk for mk in markers if mk not in out]
        if absent_markers:
            problems.append(f"{test}: shipped-input assertion(s) did not pass "
                            f"for {matched}: missing {absent_markers}")
    for rel, kind, detail in rows:
        print(f"         {rel:<44s} {kind:<22s} {detail}")
    npass = sum(1 for r in rows if r[1] == "pass")
    nnf = sum(1 for r in rows if r[1] == "stops on missing data")
    record("C7", not problems,
           f"{len(rows)} test(s): {npass} pass, {nnf} stop on missing data, "
           f"{len(rows) - npass - nnf} wrong kind; "
           f"{len(SHIPPED_INPUT_ASSERTIONS)} shipped-input assertion set(s)"
           + ("; " + " || ".join(problems) if problems else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--keep", action="store_true",
                    help="do not remove the temp clone and venv (debugging)")
    args = ap.parse_args(argv)
    repo = args.repo.resolve()
    base_python = getattr(sys, "_base_executable", None) or sys.executable

    work = Path(tempfile.mkdtemp(prefix="clone_criteria_"))
    if _is_within(work, repo):
        _rmtree(work)
        print(f"REFUSED: temp dir {work} is inside the repo.")
        return 2
    clone, venv = work / "clone", work / "venv"
    results = []
    print(f"clone criteria C1-C7 -- repo {repo}\n  work dir {work}\n")
    try:
        rc, out = _run(["git", "clone", "--quiet", "--no-hardlinks",
                        str(repo), str(clone)])
        if rc == 0:
            rc_s, st = _run(["git", "-C", str(clone), "status", "--porcelain"])
            _, head = _run(["git", "-C", str(clone), "log", "--oneline", "-1"])
            ok = rc_s == 0 and not st.strip()
            results.append(("C1", ok, f"HEAD {head.strip()}"
                            + ("" if ok else f"; clone not clean: {st[:200]}")))
        else:
            results.append(("C1", False, out.strip()[-300:]))
        print(f"  [{'PASS' if results[-1][1] else 'FAIL'}] C1  {results[-1][2]}")
        if not results[-1][1]:
            raise RuntimeError("clone failed; C2-C7 not evaluated")

        rc, out = _run([base_python, "-m", "venv", str(venv)])
        vpy = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if rc == 0:
            rc, out = _run([str(vpy), "-m", "pip", "install", "--quiet",
                            "--disable-pip-version-check", "-r",
                            str(clone / "requirements.txt")], timeout=1800)
        if rc != 0:
            results.append(("C4", False, "venv/pip install failed: "
                            + out.strip()[-400:]))
            print(f"  [FAIL] C4  {results[-1][2]}")
            raise RuntimeError("install failed; C5 and C7 cannot run")
        evaluate(clone, repo, str(vpy), results)
    except Refused as e:
        print(f"\nREFUSED: {e}")
        return 2
    except RuntimeError as e:
        print(f"  (stopped: {e})")
    finally:
        if args.keep:
            print(f"\n--keep: left {work} in place ({_size_mb(work):.0f} MB). "
                  f"Remove it by hand.")
        else:
            _rmtree(work)
            gone = not work.exists()
            print(f"\ncleanup: {work} {'removed' if gone else 'NOT REMOVED'}")
            if not gone:
                results.append(("cleanup", False, str(work)))

    evaluated = {c for c, _, _ in results}
    failed = [c for c, ok, _ in results if not ok]
    failed += [c for c in ("C1", "C2", "C3", "C4", "C5", "C6", "C7")
               if c not in evaluated]
    print()
    if failed:
        print(f"CLONE CRITERIA FAILED: {', '.join(sorted(set(failed)))}")
        return 1
    print("CLONE CRITERIA: all seven pass (C7 coverage is shallow -- see the "
          "module docstring).")
    return 0


def _size_mb(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*")
               if p.is_file()) / 1e6


if __name__ == "__main__":
    sys.exit(main())
