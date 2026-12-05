"""Identify external Python dependencies in 3D-BrainFound."""

import ast
import sys
from collections import defaultdict
from importlib.metadata import (
    packages_distributions,
    version,
    PackageNotFoundError,
)
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DIRECTORIES = (
    "brainfound",
    "downstream",
    "scripts",
    "tests",
)

LOCAL_MODULES = {
    "brainfound",
    "downstream",
    "scripts",
    "tests",
}

imports = defaultdict(set)

for directory in DIRECTORIES:

    for path in sorted((ROOT / directory).rglob("*.py")):

        if "__pycache__" in path.parts:
            continue

        tree = ast.parse(path.read_text(encoding="utf-8"))

        for node in ast.walk(tree):

            names = []

            if isinstance(node, ast.Import):
                names = [
                    alias.name.split(".")[0]
                    for alias in node.names
                ]

            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    names = [node.module.split(".")[0]]

            for name in names:

                if name in sys.stdlib_module_names:
                    continue

                if name in LOCAL_MODULES:
                    continue

                imports[name].add(
                    str(path.relative_to(ROOT))
                )


mapping = packages_distributions()

print("===== EXTERNAL DEPENDENCY AUDIT =====")

for name, paths in sorted(imports.items()):

    distributions = mapping.get(name, [])

    print(f"\n{name}")
    print(f"  Imported by {len(paths)} files")

    for distribution in distributions:

        try:
            installed = version(distribution)
        except PackageNotFoundError:
            installed = "not installed"

        print(f"  Distribution: {distribution}=={installed}")

    if not distributions:
        print("  Distribution: unresolved")

    for path in sorted(paths):
        print(f"    {path}")

print(f"\nTotal external import names: {len(imports)}")
