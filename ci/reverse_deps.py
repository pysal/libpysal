"""Reverse dependency testing for libpysal.

Replaces scientific-python/reverse-dependency-testing-action with a script kept
in this repository. Configuration lives in ci/reverse.toml.

Two steps, run by .github/workflows/reverse.yml:

    python ci/reverse_deps.py plan --out-dir DIR
        Ask conda-forge which packages depend on libpysal, apply the
        ignore/include lists and write DIR/environment.yaml and DIR/packages.txt.

    python ci/reverse_deps.py test --packages DIR/packages.txt
        Run each package's installed test suite with pytest --pyargs and sort
        the results. Every nonzero pytest exit code other than 5 (no tests
        collected) is a failure unless the package is listed under [xfail].

Only the standard library is used, so the script runs before the downstream
packages are installed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name("reverse.toml")

# pytest exit codes: https://docs.pytest.org/en/stable/reference/exit-codes.html
EXIT_MEANING = {
    0: "passed",
    1: "tests failed",
    2: "interrupted (collection error)",
    3: "pytest internal error",
    4: "pytest usage error",
    5: "no tests collected",
}


def load_config(path: Path) -> dict:
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    cfg.setdefault("ignore", [])
    cfg.setdefault("include", [])
    cfg.setdefault("install", [])
    cfg.setdefault("xfail", {})
    cfg.setdefault("deselect", {})
    cfg.setdefault("parallel", False)
    cfg.setdefault("timeout_minutes", 45)
    return cfg


# --------------------------------------------------------------------------- plan


def mamba_exe() -> str:
    # setup-micromamba exports MAMBA_EXE; fall back to whatever is on PATH.
    for candidate in (os.environ.get("MAMBA_EXE"), "micromamba", "mamba", "conda"):
        if candidate and shutil.which(candidate):
            return candidate
    sys.exit("No micromamba, mamba or conda executable found.")


def reverse_dependencies(package: str) -> set[str]:
    """Names of conda-forge packages that have ever depended on `package`."""
    out = subprocess.run(
        [mamba_exe(), "repoquery", "whoneeds", package, "-c", "conda-forge", "--json"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    pkgs = json.loads(out)["result"]["pkgs"]
    return {p["name"] for p in pkgs} - {package}


def plan(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    found = reverse_dependencies(cfg["package"])

    stale_ignore = sorted(set(cfg["ignore"]) - found)
    if stale_ignore:
        print(f"note: ignored but no longer a reverse dependency: {stale_ignore}")

    packages = sorted((found - set(cfg["ignore"])) | set(cfg["include"]))

    unknown = sorted((set(cfg["xfail"]) | set(cfg["deselect"])) - set(packages))
    if unknown:
        print(f"note: [xfail]/[deselect] entries for untested packages: {unknown}")

    deps = ["pytest"]
    if cfg["parallel"]:
        deps.append("pytest-xdist")
    deps += packages
    deps += [p for p in cfg["install"] if p not in deps]

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    env_yaml = "channels:\n  - conda-forge\ndependencies:\n" + "".join(
        f"  - {d}\n" for d in deps
    )
    (out_dir / "environment.yaml").write_text(env_yaml)
    (out_dir / "packages.txt").write_text("".join(f"{p}\n" for p in packages))

    print(f"{len(found)} reverse dependencies on conda-forge; testing {len(packages)}:")
    print("  " + ", ".join(packages))
    print(f"\nWrote {out_dir / 'environment.yaml'}:\n{env_yaml}")
    return 0


# --------------------------------------------------------------------------- test


@dataclass
class Result:
    package: str
    exit_code: int | None  # None means timed out
    seconds: float
    status: str = ""  # passed / xfailed / xpassed / failed / no tests

    @property
    def detail(self) -> str:
        if self.exit_code is None:
            return "timed out"
        return EXIT_MEANING.get(self.exit_code, f"exit code {self.exit_code}")


def classify(result: Result, xfail: dict) -> str:
    listed = result.package in xfail
    if result.exit_code == 0:
        return "xpassed" if listed else "passed"
    if result.exit_code == 5:
        return "no tests"
    return "xfailed" if listed else "failed"


def run_package(package: str, cfg: dict, workdir: Path) -> Result:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        # An empty ini file so neither libpysal's pytest settings
        # (--strict-markers, xfail_strict, ...) nor the working directory
        # affect downstream suites.
        "-c",
        str(workdir / "pytest.ini"),
        "--rootdir",
        str(workdir),
        "-p",
        "no:cacheprovider",
        "--color=yes",
        "--disable-warnings",
        "-rfE",
        "-v",
        "--pyargs",
        package,
    ]
    if cfg["parallel"]:
        cmd += ["-n", "auto"]
    if package in cfg["deselect"]:
        cmd += ["-k", cfg["deselect"][package]]

    print(f"::group::{package}", flush=True)
    print("$ " + " ".join(cmd), flush=True)
    start = time.monotonic()
    try:
        code = subprocess.run(
            cmd, cwd=workdir, timeout=cfg["timeout_minutes"] * 60
        ).returncode
    except subprocess.TimeoutExpired:
        code = None
    elapsed = time.monotonic() - start
    print("::endgroup::", flush=True)
    return Result(package, code, elapsed)


STATUS_ORDER = ["failed", "xpassed", "xfailed", "no tests", "passed"]


def sorted_results(results: list[Result]) -> list[Result]:
    return sorted(results, key=lambda r: (STATUS_ORDER.index(r.status), r.package))


def full_detail(r: Result, cfg: dict) -> str:
    detail = r.detail
    if r.status in ("xfailed", "xpassed"):
        detail += f"; xfail: {cfg['xfail'][r.package]}"
    if r.package in cfg["deselect"]:
        detail += "; has deselected tests"
    return detail


def summary_text(results: list[Result], cfg: dict) -> str:
    """Plain-text summary for the CI log, which does not render markdown."""
    rows = [
        (r.package, r.status, f"{r.seconds / 60:.1f} min", full_detail(r, cfg))
        for r in sorted_results(results)
    ]
    header = ("PACKAGE", "RESULT", "TIME", "DETAIL")
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(3)]

    def fmt(row: tuple[str, str, str, str]) -> str:
        cells = [cell.ljust(w) for cell, w in zip(row[:3], widths, strict=True)]
        return "  ".join([*cells, row[3]]).rstrip()

    lines = [
        f"Reverse dependency tests for {cfg['package']}",
        "",
        fmt(header),
        fmt(tuple("-" * len(h) for h in header)),
        *(fmt(row) for row in rows),
    ]
    counts = {s: sum(r.status == s for r in results) for s in STATUS_ORDER}
    lines += ["", ", ".join(f"{n} {s}" for s, n in counts.items() if n)]
    xpassed = [r.package for r in results if r.status == "xpassed"]
    if xpassed:
        lines.append(
            f"Passed but listed under [xfail], consider removing: {', '.join(xpassed)}"
        )
    return "\n".join(lines) + "\n"


def summary_markdown(results: list[Result], cfg: dict) -> str:
    """Markdown summary for the job summary page ($GITHUB_STEP_SUMMARY)."""
    icon = {
        "failed": "❌",
        "xpassed": "⚠️",
        "xfailed": "🟡",
        "no tests": "⚪",
        "passed": "✅",
    }
    lines = [
        f"## Reverse dependency tests for {cfg['package']}",
        "",
        "| | Package | Result | Detail | Time |",
        "|---|---|---|---|---|",
    ]
    for r in sorted_results(results):
        lines.append(
            f"| {icon[r.status]} | {r.package} | {r.status} | {full_detail(r, cfg)} "
            f"| {r.seconds / 60:.1f} min |"
        )
    xpassed = [r.package for r in results if r.status == "xpassed"]
    if xpassed:
        lines += [
            "",
            f"Passed but listed under [xfail], consider removing: {', '.join(xpassed)}",
        ]
    return "\n".join(lines) + "\n"


def test(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    packages = args.packages.read_text().split()
    if args.only:
        packages = [p for p in packages if p in args.only]

    results = []
    with tempfile.TemporaryDirectory(prefix="reverse-") as tmp:
        workdir = Path(tmp)
        (workdir / "pytest.ini").write_text("[pytest]\n")
        for i, package in enumerate(packages, 1):
            print(f"\n[{i}/{len(packages)}] {package}", flush=True)
            r = run_package(package, cfg, workdir)
            r.status = classify(r, cfg["xfail"])
            print(
                f"[{i}/{len(packages)}] {package}: {r.status} ({r.detail})", flush=True
            )
            results.append(r)

    print("\n" + summary_text(results, cfg))
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(step_summary, "a") as f:
            f.write(summary_markdown(results, cfg))
        print("Markdown summary written to the job summary page.")

    failed = [r.package for r in results if r.status == "failed"]
    if failed:
        print(f"Failed: {', '.join(failed)}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="resolve packages and write the environment file")
    p.add_argument("--out-dir", type=Path, required=True)
    p.set_defaults(func=plan)

    t = sub.add_parser("test", help="run the downstream test suites")
    t.add_argument("--packages", type=Path, required=True)
    t.add_argument("--only", nargs="+", help="test only these packages")
    t.set_defaults(func=test)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
