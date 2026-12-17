"""EnergyLens Phase 6.7.7 local, read-only release preflight.

Place in EnergyLens/scripts/predeployment_check.py. From the project root:
    python -B -m scripts.predeployment_check

Does not install dependencies, regenerate hashes, retrain, stage, commit,
publish, or modify project artifacts. It prints a report to stdout.
Only trusted, locally bundled model artifacts are used after verification.
"""

import ast
import importlib.metadata as metadata
import json
import math
import re
import subprocess
import sys
from pathlib import Path


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MIB = 1024 ** 2
CORE_PACKAGES = (
    "streamlit", "numpy", "pandas", "plotly", "joblib", "scikit-learn"
)
SOURCE_FILES = (
    "app.py",
    "src/config.py",
    "src/data_io.py",
    "src/data_quality.py",
    "src/preprocessing.py",
    "src/feature_engineering.py",
    "src/prediction.py",
    "src/analytics.py",
    "src/evaluation.py",
    "src/model_integrity.py",
    "src/visualisation.py",
    "dashboard/about.py",
    "dashboard/cache.py",
    "dashboard/components.py",
    "dashboard/consumption_analytics.py",
    "dashboard/model_performance.py",
    "dashboard/overview.py",
    "dashboard/sidebar.py",
    "dashboard/state.py",
    "dashboard/theme.py",
)
TEST_FILES = (
    "tests/__init__.py",
    "tests/test_app_smoke.py",
    "tests/test_app_forecasting.py",
    "tests/test_app_analytics_evaluation.py",
    "tests/test_app_session_recovery.py",
    "tests/test_verified_model_loading.py",
)
RESULTS = []


def report(status, label, details=""):
    RESULTS.append((status, label))
    print(f"{status:4} | {label}" + (f" — {details}" if details else ""))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run_check(label, function):
    try:
        details = function()
    except Exception as error:
        report("FAIL", label, f"{type(error).__name__}: {error}")
        return False
    report("PASS", label, details or "")
    return True


def check_exact_file(relative):
    """Catch case-only path mismatches that Windows can hide from local tests."""
    target = ROOT
    for part in Path(relative).parts:
        require(target.is_dir(), f"Missing parent for {relative}")
        require(part in {item.name for item in target.iterdir()},
                f"Missing or incorrectly cased path: {relative}")
        target = target / part
    require(target.is_file(), f"Not a regular file: {relative}")
    require(target.stat().st_size > 0 or relative == "tests/__init__.py",
            f"Empty required file: {relative}")
    return target


def check_structure():
    issues = []
    for name in (*SOURCE_FILES, *TEST_FILES, "requirements.txt"):
        try:
            check_exact_file(name)
        except (ValueError, OSError) as error:
            issues.append(str(error))
    require(not issues, "; ".join(issues))

    absolute_paths = []
    for name in SOURCE_FILES:
        tree = ast.parse(
            (ROOT / name).read_text(encoding="utf-8-sig"),
            filename=name,
        )
        # Detect obvious machine-specific path literals, not general strings.
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and re.match(r"^(?:[A-Za-z]:[\\/]|/Users/|/home/)", node.value)
            ):
                absolute_paths.append(f"{name}:{node.lineno}")
    if absolute_paths:
        report("WARN", "Machine-specific path literals need review",
               ", ".join(absolute_paths))

    if not (ROOT / ".gitignore").is_file():
        report("WARN", ".gitignore not found", "Prepare in the GitHub phase.")
    return f"{len(SOURCE_FILES)} source files and {len(TEST_FILES)} release test files checked"


def parse_local_requirements(path, seen=None):
    """Handle pinned requirements and local -r includes; never fetch URLs."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    path = path.resolve()
    require(path.is_relative_to(ROOT), "Requirements include points outside project.")
    seen = set() if seen is None else seen
    if path in seen:
        return {}
    seen.add(path)

    found = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = line.split(" #", 1)[0].strip()
        if line.startswith(("-r ", "--requirement ")):
            include = line.split(maxsplit=1)[1].strip().strip('"').strip("'")
            found.update(parse_local_requirements(path.parent / include, seen))
            continue
        if line.startswith(("-c ", "--constraint ", "--index-url ", "--extra-index-url ")):
            report("WARN", f"Requirements directive at {path.name}:{number}",
                   "Review portability and credentials before publishing.")
            continue
        if line.startswith("-"):
            report("WARN", f"Unsupported requirements directive at {path.name}:{number}",
                   "Review manually; directive content omitted.")
            continue
        try:
            req = Requirement(line)
        except Exception:
            raise ValueError(f"Unparseable requirement at {path.name}:{number}") from None
        if req.url:
            report("WARN", f"Direct dependency URL at {path.name}:{number}",
                   "Review portability and any embedded credentials.")
        if req.marker is None or req.marker.evaluate():
            found[canonicalize_name(req.name)] = req
    return found


def check_dependencies():
    require(sys.version_info[:2] == (3, 13),
            f"Expected Python 3.13 from the validated environment, got {sys.version.split()[0]}")
    requirements = parse_local_requirements(ROOT / "requirements.txt")
    missing = [name for name in CORE_PACKAGES if name not in requirements]
    require(not missing, f"Core production packages missing: {', '.join(missing)}")

    for name in CORE_PACKAGES:
        installed = metadata.version(name)
        spec = requirements[name].specifier
        require(installed in spec, f"{name}: installed {installed} does not satisfy {spec}")
        if str(spec) != f"=={installed}":
            report("WARN", f"{name} is not exactly pinned to the tested version",
                   f"Installed {installed}; requirement {spec}")

    if "pytest" in requirements:
        report("WARN", "pytest appears in production requirements",
               "Keep runtime and development dependencies separate.")

    dev_names = ("requirements-dev.txt", "requirements_dev.txt",
                 "dev-requirements.txt")
    dev_path = next((ROOT / n for n in dev_names if (ROOT / n).is_file()), None)
    if dev_path is None:
        report("WARN", "Development requirements file not found",
               "Confirm how pytest is installed for reproducible tests.")
    else:
        dev = parse_local_requirements(dev_path)
        require("pytest" in dev, f"{dev_path.name} does not declare pytest.")
        print(f"     Development dependency file: {dev_path.name}")

    # Verify training-sensitive versions, including the exact key used by
    # EnergyLens metadata.
    model_metadata = json.loads(
        (ROOT / "models/metadata.json").read_text(encoding="utf-8-sig")
    )
    trained = model_metadata.get("libraries_versions")
    require(isinstance(trained, dict), "Missing metadata libraries_versions mapping.")
    from packaging.utils import canonicalize_name
    for name in ("scikit-learn", "pandas", "numpy", "joblib"):
        require(name in trained, f"Missing trained version for {name}")
        actual = metadata.version(name)
        require(actual == trained[name], f"{name}: training={trained[name]}, installed={actual}")
        require(str(requirements[canonicalize_name(name)].specifier) == f"=={trained[name]}",
                f"{name} must be exactly pinned to its recorded training version.")
        print(f"     {name}: {actual} (matches model metadata)")

    completed = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        cwd=ROOT, capture_output=True, text=True, timeout=90,
    )
    require(completed.returncode == 0,
            "pip check failed. Run python -m pip check locally for details.")
    return f"Python {sys.version.split()[0]}; required packages installed; pip check passed"


def runtime_assets():
    from src.config import SAMPLE_DATA_PATH, TRAINING_RANGE_PATH
    from src.model_integrity import MANIFEST_PATH, TRACKED_FILES

    paths = list(TRACKED_FILES)
    for raw in (MANIFEST_PATH, SAMPLE_DATA_PATH, TRAINING_RANGE_PATH):
        path = Path(raw)
        path = (ROOT / path if not path.is_absolute() else path).resolve()
        require(path.is_relative_to(ROOT), "Runtime artifact resolves outside the project.")
        paths.append(path.relative_to(ROOT).as_posix())
    return list(dict.fromkeys(paths))


def check_artifacts():
    from src.model_integrity import verify_integrity_manifest

    total = 0
    assets = runtime_assets()
    for relative in assets:
        path = check_exact_file(relative)
        require(path.resolve().is_relative_to(ROOT),
                f"Required artifact resolves outside the release: {relative}")
        size = path.stat().st_size
        total += size
        print(f"     {relative:<52} {size / MIB:9.3f} MiB")
        if size > 100 * MIB:
            report("WARN", f"{relative} exceeds 100 MiB",
                   "Ordinary GitHub push is blocked; choose a large-file strategy.")
        elif size > 50 * MIB:
            report("WARN", f"{relative} exceeds 50 MiB",
                   "GitHub warns on ordinary Git pushes.")
    require(verify_integrity_manifest() is True,
            "Manifest verification did not return success.")
    return f"{len(assets)} required artifacts; {total/MIB:.3f} MiB total; SHA-256 verified"


def check_sample_forecast():
    import pandas as pd
    from src.config import SAMPLE_DATA_PATH
    from src.prediction import predict_consumption

    raw = pd.read_csv(SAMPLE_DATA_PATH)
    result = predict_consumption(raw.copy())
    timestamps = pd.to_datetime(raw["date"])
    expected_timestamp = timestamps.max() + pd.Timedelta(hours=1)
    forecast = float(result["predicted_consumption_wh"])
    require(math.isfinite(forecast) and forecast >= 0, "Invalid forecast.")
    require(pd.Timestamp(result["forecast_timestamp"]) == expected_timestamp,
            "Forecast timestamp mismatch.")
    require(result["historical_observations"] == len(raw), "History length mismatch.")
    last = raw.loc[timestamps.idxmax(), "Appliances"]
    require(math.isclose(float(last), float(result["last_observed_consumption_wh"])),
            "Last observed consumption mismatch.")
    model_metadata = json.loads(
        (ROOT / "models/metadata.json").read_text(encoding="utf-8-sig")
    )
    require(list(result["features"]) == model_metadata["features"],
            "Generated feature names/order do not match metadata.")
    return (f"{len(raw)} rows; {len(result['features'])} model features; "
            f"forecast {forecast:.2f} Wh for {expected_timestamp:%Y-%m-%d %H:%M}")


def check_evaluation():
    from src.evaluation import load_evaluation_data

    evaluation = load_evaluation_data()
    summary = evaluation["summary"]
    metrics = summary["test_metrics"]
    require(summary["test_observations"] == len(evaluation["predictions"]),
            "Test observation count mismatch.")
    require(len(evaluation["feature_importance"]) == 11,
            "Unexpected feature importance count.")
    require(summary["model_version"] == "1.0.0", "Unexpected release model version.")
    expected = {"MAE": 174.0297960965307, "RMSE": 304.89480948539403,
                "R2": 0.48642972291790565}
    for name, value in expected.items():
        require(math.isclose(metrics[name], value, rel_tol=1e-6, abs_tol=1e-6),
                f"Frozen test metric differs: {name}")
    return (f"{summary['test_observations']} test observations; "
            f"MAE {metrics['MAE']:.2f} Wh; RMSE {metrics['RMSE']:.2f} Wh; "
            f"R2 {metrics['R2']:.3f}; improvement {summary['rmse_improvement_percent']:.2f}%")


def suspicious_name(relative):
    path = Path(relative)
    name = path.name.casefold()
    if name in {".env", "secrets.toml", "credentials.json", "service_account.json"}:
        return True
    if name.startswith(".env.") and name not in {".env.example", ".env.sample", ".env.template"}:
        return True
    return path.suffix.casefold() in {".pem", ".key", ".pfx", ".p12"}


def git_query(*arguments):
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, text=True, timeout=30,
    )


def check_repo_hygiene():
    # Never read secrets or print their contents/values, even if they exist.
    try:
        git_root = git_query("rev-parse", "--show-toplevel")
    except FileNotFoundError:
        report("WARN", "Git CLI unavailable", "Install/use Git when preparing GitHub.")
        return "Manual Git hygiene review still required"

    if git_root.returncode or Path(git_root.stdout.strip()).resolve() != ROOT:
        report("WARN", "No Git repository rooted at EnergyLens",
               "Initialize or connect the repository during Phase 7.")
        return "Manual Git hygiene review still required"

    tracked_result = git_query("ls-files", "-z")
    require(tracked_result.returncode == 0, "git ls-files failed.")
    tracked = [p for p in tracked_result.stdout.split("\0") if p]
    require(not any(suspicious_name(p) for p in tracked),
            "Potential credential/secret filename is tracked. Inspect and resolve before publishing.")
    excluded_dirs = {".venv", "venv", "clean_env", "__pycache__",
                     ".pytest_cache", "acceptance_downloads", "node_modules"}
    unsuitable = [p for p in tracked if excluded_dirs.intersection(Path(p).parts)]
    if unsuitable:
        report("WARN", "Development/cache/download files tracked",
               f"{len(unsuitable)} path(s); review .gitignore and Git index.")
    assets_ignored = []
    for name in (*SOURCE_FILES, "requirements.txt", *runtime_assets()):
        result = git_query("check-ignore", "--no-index", "--", name)
        if result.returncode == 0:
            assets_ignored.append(name)
        elif result.returncode != 1:
            raise ValueError("git check-ignore failed.")
    if assets_ignored:
        report("WARN", "Required deployment files match ignore rules",
               "; ".join(assets_ignored))
    return f"{len(tracked)} tracked paths checked by filename; manual privacy/secret review required"


def main():
    print("ENERGYLENS — PRE-DEPLOYMENT REVIEW")
    print("=" * 75)
    print("Read-only local check. No Git changes, model writes or deployment.")
    print("Python:", sys.version.split()[0])
    print()
    structure_ok = run_check("Project files and syntax", check_structure)
    dependencies_ok = run_check("Runtime dependencies and trained versions", check_dependencies)
    integrity_ok = run_check("Deployment assets and integrity", check_artifacts)

    if structure_ok and dependencies_ok and integrity_ok:
        run_check("Verified sample inference", check_sample_forecast)
        run_check("Frozen model evaluation", check_evaluation)
    else:
        report("WARN", "Sample inference skipped", "Resolve earlier failed checks first.")
        report("WARN", "Evaluation check skipped", "Resolve earlier failed checks first.")

    run_check("Repository hygiene (limited read-only inspection)", check_repo_hygiene)
    print("-" * 75)
    counts = {status: sum(item[0] == status for item in RESULTS)
              for status in ("PASS", "WARN", "FAIL")}
    print("SUMMARY:", " | ".join(f"{key}: {value}" for key, value in counts.items()))
    if counts["FAIL"]:
        print("RESULT: BLOCKED — resolve failed checks before publishing.")
        raise SystemExit(1)
    if counts["WARN"]:
        print("RESULT: REVIEW REQUIRED — address or document all warnings.")
    else:
        print("RESULT: LOCAL PREFLIGHT PASSED — manual and hosted checks remain.")
    print("This does not validate Linux installation, public hosting, secret contents,")
    print("dataset attribution, live concurrency or GitHub/host deployment.")
    print("Do not publish user-uploaded data, private credentials or local environments.")


if __name__ == "__main__":
    main()
