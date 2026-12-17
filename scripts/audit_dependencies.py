
import ast
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

LOCAL_MODULES = {
    "src",
    "dashboard",
    "tests",
    "scripts",
    "app"
}


def extract_imports(path):

    source = path.read_text(encoding="utf-8-sig")

    tree = ast.parse(source, filename=str(path))

    imports = set()

    for node in ast.walk(tree):

        if isinstance(node, ast.Import):

            for alias in node.names:
                imports.add(alias.name.split(".")[0])

        elif isinstance(node, ast.ImportFrom):

            if node.level == 0 and node.module:
                imports.add(node.module.split(".")[0])

    return imports


def audit_files(files, category):

    dependencies = {}

    for path in sorted(files):

        for module in extract_imports(path):

            if module in sys.stdlib_module_names:
                continue

            if module in LOCAL_MODULES:
                continue

            dependencies.setdefault(module, set()).add(
                str(path.relative_to(BASE_DIR))
            )

    print(f"\n{category}")
    print("=" * 60)

    for module, locations in sorted(dependencies.items()):

        print(f"\n{module}")

        for location in sorted(locations):
            print(f"  - {location}")

    print(f"\nUnique external imports: {len(dependencies)}")


def main():

    production_files = [
        BASE_DIR / "app.py",
        *BASE_DIR.joinpath("src").rglob("*.py"),
        *BASE_DIR.joinpath("dashboard").rglob("*.py")
    ]

    test_files = list(
        BASE_DIR.joinpath("tests").rglob("*.py")
    )

    script_files = list(
        BASE_DIR.joinpath("scripts").rglob("*.py")
    )

    audit_files(production_files, "PRODUCTION IMPORTS")

    audit_files(test_files, "TESTING IMPORTS")

    audit_files(script_files, "DEVELOPMENT SCRIPT IMPORTS")


if __name__ == "__main__":
    main()
