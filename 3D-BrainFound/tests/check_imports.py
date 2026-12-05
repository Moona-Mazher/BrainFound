"""Verify standalone BrainFound module imports."""

import importlib
import traceback
import sys

modules = [
    "brainfound",
    "brainfound.utils",
    "brainfound.transforms",
    "brainfound.data",
    "brainfound.data.build",
    "brainfound.imageio.reader_writer_registry",
    "brainfound.preprocessing.paths",
    "brainfound.preprocessing.configuration",
    "brainfound.preprocessing.storage",
    "brainfound.preprocessing.preprocessors.default_preprocessor",
    "brainfound.preprocessing.planning.default_experiment_planner",
    "brainfound.plans.configuration",
]

passed = 0

for name in modules:
    try:
        importlib.import_module(name)
        print(f"PASS: {name}")
        passed += 1
    except Exception:
        print(f"FAIL: {name}")
        traceback.print_exc()

print(f"\nPassed: {passed}/{len(modules)}")

sys.exit(0 if passed == len(modules) else 1)
