"""Tests for the stdlib CLI (:mod:`arah.cli`)."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import torch

import arah
from arah.cli import main
from arah.errors import ArahError, StoreError
from arah.recipe import eye, full
from arah.store.repo import Head, Store
from arah.tensor_id import digest


class TinyNet(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = arah.weight(eye(3), why="start from identity", author="alice")
        self.b = arah.weight(full(0.0, (3,)), why="zero bias", author="alice")


def _build_fixture_store(
    tmp_path: Path,
) -> tuple[Path, Store, TinyNet, str, str, str]:
    """Create a 3-commit store on ``main`` (plus branch ``exp`` at c2) with injected clocks."""
    t1 = 1_700_000_000_000_000_000  # 2023-11-14T22:13:20Z
    t2 = 1_700_000_060_000_000_000  # 2023-11-14T22:14:20Z
    t3 = 1_700_000_120_000_000_000  # 2023-11-14T22:15:20Z

    store = Store.init(tmp_path)
    model = TinyNet()
    arah.track(model, store)

    with arah.edit(model, "root commit", author="alice", clock=lambda: t1) as tx1:
        pass
    c1 = tx1.commit_id

    with arah.edit(
        model,
        "strengthen feature 1",
        author="bob",
        harness=arah.Harness(tools_allowed=("inspect",), forward_passes=2, eval_queries=1),
        clock=lambda: t2,
    ) as tx2:
        tx2.overlay("w", (0, 1), full(0.5), why="read feature 1")
    c2 = tx2.commit_id

    store.create_branch("exp", c2, author="bob")

    with arah.edit(model, "boost bias", author="carol", clock=lambda: t3) as tx3:
        tx3.overlay("b", (2,), full(0.25), why="shift unit 2")
        tx3.overlay("w", (0, 1), full(0.25), op="add", why="bump feature 1")
    c3 = tx3.commit_id

    return tmp_path, store, model, c1, c2, c3


def test_pyproject_declares_cli_script() -> None:
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["arah"] == "arah.cli:main"


def test_cli_each_command_golden(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proj, store, _, c1, c2, c3 = _build_fixture_store(tmp_path)
    try:
        # 1. log (default HEAD)
        rc = main(["--store", str(proj), "log"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.err == ""
        expected_log = (
            f"{c3[:12]} 2023-11-14T22:15:20Z carol grad=unknown alarms=1 changed=2: boost bias\n"
            f"{c2[:12]} 2023-11-14T22:14:20Z bob grad=unknown alarms=0 changed=1: "
            "strengthen feature 1\n"
            f"{c1[:12]} 2023-11-14T22:13:20Z alice grad=unknown alarms=0 changed=2: root commit\n"
        )
        assert cap.out == expected_log

        # 1b. log -n 1 --max-chars
        rc = main(["log", "--store", str(proj), "-n", "1"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == (
            f"{c3[:12]} 2023-11-14T22:15:20Z carol grad=unknown alarms=1 changed=2: boost bias\n"
            "...(older commits not shown)\n"
        )

        # 2. show
        rc = main(["--store", str(proj), "show", c2])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.err == ""
        expected_show = (
            f"commit {c2}\n"
            f"parents: {c1}\n"
            "date: 2023-11-14T22:14:20Z\n"
            "author: bob\n"
            f"model_class: {TinyNet.__module__}:{TinyNet.__qualname__}\n"
            "why: strengthen feature 1\n"
            "checks: audit_ok=True drift_check=full on_alarm=record alarms=0\n"
            "  verifier structural_claims@2 (structural): pass\n"
            "gradient: label=unknown tracked=True hook_events=0 grad_present=0\n"
            "harness: tools_allowed=[inspect] forward_passes=2 eval_queries=1\n"
            "changes (1 tensors):\n"
            "  w: modified changed=1/9 max|Δ|=0.5 old_rms=0.57735 overlays=(+1/-0/=0)\n"
        )
        assert cap.out == expected_show

        # 3. diff (values)
        rc = main(["--store", str(proj), "diff", c1, c2])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.err == ""
        expected_diff = (
            f"diff {c1[:12]}..{c2[:12]} "
            "(1 tensors: added=0 removed=0 modified=1 record_only=0 alarms=0)\n"
            "  w: modified changed=1/9 max|Δ|=0.5 old_rms=0.57735 overlays=(+1/-0/=0)\n"
        )
        assert cap.out == expected_diff

        # 3b. diff --no-values
        rc = main(["--store", str(proj), "diff", c1, c3, "--no-values"])
        cap = capsys.readouterr()
        assert rc == 0
        expected_diff_nv = (
            f"diff {c1[:12]}..{c3[:12]} "
            "(2 tensors: added=0 removed=0 modified=2 record_only=0 alarms=0)\n"
            "  b: modified overlays=(+1/-0/=0)\n"
            "  w: modified overlays=(+2/-0/=0)\n"
        )
        assert cap.out == expected_diff_nv

        # 4. blame (overlay chain, including negative index -3,1 == 0,1)
        rc = main(["--store", str(proj), "blame", "w", "-3,1"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.err == ""
        expected_blame = (
            "tensor: w\n"
            "index: (0, 1)\n"
            "source: overlay 1 (op=add, author=carol, basis=author_choice)\n"
            "why: bump feature 1\n"
            f"introduced_by: {c3} (2023-11-14T22:15:20Z carol: boost bias)\n"
            f"chain: 0@{c2[:12]}, 1@{c3[:12]}\n"
        )
        assert cap.out == expected_blame

        # 4b. blame on base element with --rev
        rc = main(["--store", str(proj), "blame", "w", "0,0", "--rev", "exp"])
        cap = capsys.readouterr()
        assert rc == 0
        expected_blame_base = (
            "tensor: w\n"
            "index: (0, 0)\n"
            "source: base\n"
            f"introduced_by: {c1} (2023-11-14T22:13:20Z alice: root commit)\n"
            "chain: base\n"
        )
        assert cap.out == expected_blame_base

        # 5. checkout (branch, then detached)
        rc = main(["--store", str(proj), "checkout", "exp"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == f"HEAD -> branch exp ({c2[:12]})\n"

        rc = main(["--store", str(proj), "checkout", c1[:10]])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == f"HEAD -> detached {c1[:12]}\n"

        rc = main(["--store", str(proj), "checkout", "main"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == f"HEAD -> branch main ({c3[:12]})\n"

        # 6. verify
        rc = main(["--store", str(proj), "verify"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == f"verify {c3[:12]}: OK\n"

        # 7. fsck and fsck --quick
        expected_fsck = (
            "fsck: OK\n"
            "counts: commits=3 trees=3 records=5 changes=3 tensors=0 branches=2 "
            "unreachable=0 errors=0 warnings=0\n"
        )
        rc = main(["--store", str(proj), "fsck"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == expected_fsck

        rc = main(["--store", str(proj), "fsck", "--quick"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == expected_fsck

        # Deterministic across repeated calls and free of ANSI escape sequences.
        rc_a = main(["--store", str(proj), "log"])
        out_a = capsys.readouterr().out
        rc_b = main(["--store", str(proj), "log"])
        out_b = capsys.readouterr().out
        assert rc_a == rc_b == 0
        assert out_a == out_b
        assert "\x1b" not in out_a
    finally:
        store.close()


def test_cli_discover_and_dot_arah_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    proj, store, _, _, _, c3 = _build_fixture_store(tmp_path)
    try:
        sub = proj / "nested" / "dir"
        sub.mkdir(parents=True)
        monkeypatch.chdir(sub)

        rc = main(["verify"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == f"verify {c3[:12]}: OK\n"

        # Accepting .arah directly as --store
        rc = main(["--store", str(store.root), "verify"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.out == f"verify {c3[:12]}: OK\n"

        # --help exits cleanly with 0
        rc = main(["--help"])
        cap = capsys.readouterr()
        assert rc == 0
        assert "arah" in cap.out
    finally:
        store.close()


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proj, store, _, _, _, c3 = _build_fixture_store(tmp_path)
    try:
        # Exit 0: ok
        assert main(["--store", str(proj), "fsck"]) == 0
        capsys.readouterr()

        # Exit 2: bad revision / ArahError
        rc = main(["--store", str(proj), "show", "nonexistent_rev"])
        cap = capsys.readouterr()
        assert rc == 2
        assert cap.out == ""
        assert "Traceback" not in cap.err
        assert cap.err.startswith("error[store.bad_revision]")

        # Exit 2: nonexistent tensor for blame
        rc = main(["--store", str(proj), "blame", "missing", "0,0"])
        cap = capsys.readouterr()
        assert rc == 2
        assert cap.err.startswith("error[store.no_such_tensor]")

        # Exit 2: usage / argument errors (no tracebacks)
        for bad_argv in (
            [],
            ["unknown_cmd"],
            ["--store", str(proj), "log", "-n", "0"],
            ["--store", str(proj), "log", "-n", "-3"],
            ["--store", str(proj), "log", "--max-chars", "0"],
            ["--store", str(proj), "log", "--store", str(proj)],
            ["--store", str(proj), "--store", str(proj), "log"],
            ["log", "--store", str(proj), "--store", str(proj)],
            [f"--store={proj}", f"--store={proj}", "log"],
            ["blame", "--store", str(proj), "--store", str(proj), "w", "0,0"],
            ["--store", str(proj), "diff", "HEAD"],
            ["--store", str(proj), "blame", "w", ""],
            ["--store", str(proj), "blame", "w", ","],
            ["--store", str(proj), "blame", "w", "( )"],
            ["--store", str(proj), "blame", "w", "(0,1)"],
            ["--store", str(proj), "blame", "w", "0,"],
            ["--store", str(proj), "blame", "w", ",1"],
            ["--store", str(proj), "blame", "w", "0,1.5"],
            ["--store", str(proj), "blame", "w", "True,0"],
            ["--store", str(proj), "blame", "w", "0, 1"],
            ["--store", str(proj), "blame", "w", "-0,1"],
            ["--store", str(proj), "blame", "w", "01,2"],
            ["--store", str(proj), "blame", "w", "abc"],
            ["--store", str(proj), "blame", "w", "999999999999999999999999999"],
            ["--store", str(proj), "blame", "w", "-x"],
            ["--store", str(proj), "verify", "--import", "..bad"],
            ["--store", str(proj), "verify", "--import", "not valid"],
            ["--store", str(proj), "verify", "--import", "arah_nonexistent_test_mod_xyz"],
        ):
            rc = main(bad_argv)
            cap = capsys.readouterr()
            assert rc == 2, (bad_argv, rc, cap.out, cap.err)
            assert cap.out == ""
            assert "Traceback" not in cap.err
            assert cap.err.startswith("error[")
            assert len(cap.err.splitlines()) == 1

        # Exit 1: fsck detects corruption (object files are read-only 0o444)
        obj_path = store.root / "objects" / "json" / c3[:2] / c3[2:]
        raw = obj_path.read_bytes()
        os.chmod(obj_path, 0o644)
        obj_path.write_bytes(raw[:-1] + (b"x" if raw[-1:] != b"x" else b"y"))
        rc = main(["--store", str(proj), "fsck"])
        cap = capsys.readouterr()
        assert rc == 1
        assert cap.out.startswith("fsck: FAILED\n")
        assert cap.err == ""
    finally:
        store.close()


def test_cli_error_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Error with path, newlines, and ANSI escapes -> single sanitized line.
    def _boom_with_path(_: str | None) -> Store:
        raise StoreError(
            "bad\nline\x1b[31mred\x1b[0m",
            code="store.boom",
            path="a/b\n\x1b[1mc",
        )

    monkeypatch.setattr("arah.cli._open_store", _boom_with_path)
    rc = main(["log"])
    cap = capsys.readouterr()
    assert rc == 2
    assert cap.out == ""
    assert cap.err.endswith("\n")
    assert len(cap.err.splitlines()) == 1
    assert "\x1b" not in cap.err
    assert cap.err == "error[store.boom] a/b ?[1mc: bad line?[31mred?[0m\n"

    # Error without path and without code -> fallback code, no path slot.
    def _boom_no_path(_: str | None) -> Store:
        raise ArahError("plain failure")

    monkeypatch.setattr("arah.cli._open_store", _boom_no_path)
    rc = main(["log"])
    cap = capsys.readouterr()
    assert rc == 2
    assert cap.out == ""
    assert cap.err == "error[arah.error]: plain failure\n"


def test_cli_verify_import_flag(tmp_path: Path) -> None:
    mod_dir = tmp_path / "user_mods"
    mod_dir.mkdir()
    mod_name = "arah_cli_custom_fn_mod"
    (mod_dir / f"{mod_name}.py").write_text(
        "import torch\n"
        "from arah.recipe import weight_function\n\n"
        "@weight_function\n"
        "def make_ramp(shape, *, scale=1.0):\n"
        "    n = 1\n"
        "    for d in shape:\n"
        "        n *= d\n"
        "    return (torch.arange(n, dtype=torch.float64).reshape(shape) * scale)\n",
        encoding="utf-8",
    )
    broken_name = "arah_cli_broken_mod"
    (mod_dir / f"{broken_name}.py").write_text(
        "raise RuntimeError('import boom\\nline2')\n",
        encoding="utf-8",
    )

    proj = tmp_path / "proj"
    proj.mkdir()

    # Subprocess 1: create store and commit a model using the @weight_function.
    setup_code = (
        f"import sys; sys.path.insert(0, {str(mod_dir)!r})\n"
        f"import arah, {mod_name}\n"
        "from arah.recipe import from_function\n"
        "class M(arah.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        f"        self.w = arah.weight(from_function({mod_name}.make_ramp, (2, 3), scale=2.0), "
        "why='ramp', author='alice')\n"
        f"with arah.Store.init({str(proj)!r}) as s:\n"
        "    m = M()\n"
        "    arah.track(m, s)\n"
        "    with m.edit('root', author='alice'):\n"
        "        pass\n"
    )
    res_setup = subprocess.run(
        [sys.executable, "-c", setup_code], capture_output=True, text=True, check=False
    )
    assert res_setup.returncode == 0, res_setup.stderr

    # Subprocess 2: verify WITHOUT --import -> exit 1, missing_functions reported.
    run_no_import = (
        f"import sys; sys.path.insert(0, {str(mod_dir)!r})\n"
        "from arah.cli import main\n"
        f"raise SystemExit(main(['--store', {str(proj)!r}, 'verify']))\n"
    )
    res_no = subprocess.run(
        [sys.executable, "-c", run_no_import], capture_output=True, text=True, check=False
    )
    assert res_no.returncode == 1, (res_no.stdout, res_no.stderr)
    assert ": FAILED\n" in res_no.stdout
    assert f"missing_functions (1): {mod_name}:make_ramp" in res_no.stdout
    assert res_no.stderr == ""

    # Subprocess 3: verify WITH --import -> exit 0, OK.
    run_with_import = (
        f"import sys; sys.path.insert(0, {str(mod_dir)!r})\n"
        "from arah.cli import main\n"
        f"raise SystemExit(main(['--store', {str(proj)!r}, 'verify', '--import', {mod_name!r}]))\n"
    )
    res_yes = subprocess.run(
        [sys.executable, "-c", run_with_import], capture_output=True, text=True, check=False
    )
    assert res_yes.returncode == 0, (res_yes.stdout, res_yes.stderr)
    assert ": OK\n" in res_yes.stdout
    assert "not_portable (1): w" in res_yes.stdout
    assert res_yes.stderr == ""

    # Subprocess 4: --import of a module that raises -> exit 2, clean error, no traceback.
    run_broken = (
        f"import sys; sys.path.insert(0, {str(mod_dir)!r})\n"
        "from arah.cli import main\n"
        f"argv = ['--store', {str(proj)!r}, 'verify', '--import', {broken_name!r}]\n"
        "raise SystemExit(main(argv))\n"
    )
    res_bad = subprocess.run(
        [sys.executable, "-c", run_broken], capture_output=True, text=True, check=False
    )
    assert res_bad.returncode == 2
    assert res_bad.stdout == ""
    assert "Traceback" not in res_bad.stderr
    assert res_bad.stderr == f"error[cli.import] {broken_name}: RuntimeError: import boom line2\n"

    # Subprocess 5 & 6: --import calling sys.exit(0) or sys.exit(1) -> MUST fail with exit 2,
    # never false-positive exit 0!
    for exit_code in (0, 1):
        exit_mod = f"arah_cli_exit_{exit_code}_mod"
        (mod_dir / f"{exit_mod}.py").write_text(
            f"import sys\nsys.exit({exit_code})\n",
            encoding="utf-8",
        )
        run_exit = (
            f"import sys; sys.path.insert(0, {str(mod_dir)!r})\n"
            "from arah.cli import main\n"
            f"argv = ['--store', {str(proj)!r}, 'verify', '--import', {exit_mod!r}]\n"
            "raise SystemExit(main(argv))\n"
        )
        res_exit = subprocess.run(
            [sys.executable, "-c", run_exit], capture_output=True, text=True, check=False
        )
        assert res_exit.returncode == 2, (exit_code, res_exit.stdout, res_exit.stderr)
        assert res_exit.stdout == ""
        assert "Traceback" not in res_exit.stderr
        assert res_exit.stderr == f"error[cli.import] {exit_mod}: SystemExit: {exit_code}\n"

    # Subprocess 7: --import module that prints ANSI/noise to stdout -> stdout is suppressed.
    noisy_mod = "arah_cli_noisy_mod"
    (mod_dir / f"{noisy_mod}.py").write_text(
        "print('\\x1b[31mSTRAY ANSI OUTPUT\\x1b[0m')\n"
        "print('more stdout noise')\n"
        f"import {mod_name}\n",
        encoding="utf-8",
    )
    run_noisy = (
        f"import sys; sys.path.insert(0, {str(mod_dir)!r})\n"
        "from arah.cli import main\n"
        f"argv = ['--store', {str(proj)!r}, 'verify', '--import', {noisy_mod!r}]\n"
        "raise SystemExit(main(argv))\n"
    )
    res_noisy = subprocess.run(
        [sys.executable, "-c", run_noisy], capture_output=True, text=True, check=False
    )
    assert res_noisy.returncode == 0, (res_noisy.stdout, res_noisy.stderr)
    assert "STRAY" not in res_noisy.stdout
    assert "noise" not in res_noisy.stdout
    assert "\x1b" not in res_noisy.stdout
    assert ": OK\n" in res_noisy.stdout
    assert "not_portable (1): w" in res_noisy.stdout
    assert res_noisy.stderr == ""


def test_cli_system_exit_narrowed_to_arg_parsing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # --help exits cleanly via parser SystemExit(0) -> returns 0.
    assert main(["log", "--help"]) == 0
    capsys.readouterr()

    # A SystemExit raised during command execution must NOT be caught by main().
    def _exit_zero(_: str | None) -> Store:
        raise SystemExit(0)

    monkeypatch.setattr("arah.cli._open_store", _exit_zero)
    with pytest.raises(SystemExit) as exc_info:
        main(["log"])
    assert exc_info.value.code == 0


def test_cli_verify_resolves_ref_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    proj, store, _, _, c2, c3 = _build_fixture_store(tmp_path)
    try:
        seen_revs: list[str] = []
        orig_verify_commit = __import__(
            "arah.history.checkout", fromlist=["verify_commit"]
        ).verify_commit

        def _spy_verify_commit(s: Store, rev: str = "HEAD"):  # type: ignore[no-untyped-def]
            seen_revs.append(rev)
            return orig_verify_commit(s, rev)

        def _mutating_import(mod: str) -> object:
            # Simulate a ref move (HEAD switched from main=c3 to exp=c2) during module import.
            store.set_head("exp")
            return object()

        monkeypatch.setattr("arah.cli.verify_commit", _spy_verify_commit)
        monkeypatch.setattr("arah.cli.importlib.import_module", _mutating_import)

        rc = main(["--store", str(proj), "verify", "HEAD", "--import", "fake_user_mod"])
        cap = capsys.readouterr()
        assert rc == 0
        # verify_commit must have received the pre-import resolved oid c3, not "HEAD" or c2.
        assert seen_revs == [c3]
        assert cap.out == f"verify {c3[:12]}: OK\n"
        assert store.resolve("HEAD") == c2
    finally:
        store.close()


def test_cli_blame_scalar_zero_dim(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    t1 = 1_700_000_000_000_000_000
    t2 = 1_700_000_060_000_000_000

    class ScalarNet(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.s = arah.weight(full(1.0, ()), why="unit scalar", author="alice")

    with Store.init(tmp_path) as store:
        model = ScalarNet()
        arah.track(model, store)
        with arah.edit(model, "root scalar", author="alice", clock=lambda: t1) as tx1:
            pass
        c1 = tx1.commit_id

        rc = main(["--store", str(tmp_path), "blame", "s", "()"])
        cap = capsys.readouterr()
        assert rc == 0, cap.err
        assert cap.err == ""
        assert cap.out == (
            "tensor: s\n"
            "index: ()\n"
            "source: base\n"
            f"introduced_by: {c1} (2023-11-14T22:13:20Z alice: root scalar)\n"
            "chain: base\n"
        )

        # Also verify scalar overlay blame works via "()".
        with arah.edit(model, "bump scalar", author="bob", clock=lambda: t2) as tx2:
            tx2.overlay("s", (), full(0.5, ()), op="add", why="nudge scalar")
        c2 = tx2.commit_id

        rc = main(["--store", str(tmp_path), "blame", "s", "()"])
        cap = capsys.readouterr()
        assert rc == 0, cap.err
        assert cap.err == ""
        assert cap.out == (
            "tensor: s\n"
            "index: ()\n"
            "source: overlay 0 (op=add, author=bob, basis=author_choice)\n"
            "why: nudge scalar\n"
            f"introduced_by: {c2} (2023-11-14T22:14:20Z bob: bump scalar)\n"
            f"chain: 0@{c2[:12]}\n"
        )


def test_cli_checkout_moves_head_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proj, store, model, c1, c2, c3 = _build_fixture_store(tmp_path)
    try:
        before_w = digest(model.w)
        before_b = digest(model.b)
        before_recs = arah.records(model)

        assert store.head() == Head("main", c3)

        # Checkout existing branch moves HEAD symbolically.
        assert main(["--store", str(proj), "checkout", "exp"]) == 0
        capsys.readouterr()
        assert store.head() == Head("exp", c2)

        # Checkout commit prefix detaches HEAD.
        assert main(["--store", str(proj), "checkout", c1[:10]]) == 0
        capsys.readouterr()
        assert store.head() == Head(None, c1)

        # Checkout tilde rev detaches HEAD.
        assert main(["--store", str(proj), "checkout", "main~1"]) == 0
        capsys.readouterr()
        assert store.head() == Head(None, c2)

        # Live model tensors and records were never mutated by CLI checkout.
        assert digest(model.w) == before_w
        assert digest(model.b) == before_b
        assert arah.records(model) == before_recs
        assert torch.allclose(model.w[0, 1], torch.tensor(0.75))
        assert store.fsck().ok
    finally:
        store.close()
