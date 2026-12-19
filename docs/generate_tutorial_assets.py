"""Run tutorial programs and capture reproducible documentation exhibits.

Run from the repository root: PYTHONPATH=python python docs/generate_tutorial_assets.py [NAME ...]
With names (workflow, many_inputs, ...), only those tutorials are generated; the manifest keeps the others' entries.
"""
from contextlib import redirect_stdout
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
# Matplotlib configuration/cache writes remain outside user/global configuration.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "honeycomb_uq_mpl"))
import honeycomb_uq as hc


def main(names=()):
    output = ROOT / "docs" / "_static" / "tutorials"
    tutorials = [
        ("workflow", "tutorial_workflow.py"),
        ("surrogate", "tutorial_surrogate.py"),
        ("files", "tutorial_files.py"),
        ("cpp_model", "tutorial_cpp_model.py"),       # needs SPARROW_ROOT, CMake and a C++ compiler
        ("many_inputs", "tutorial_many_inputs.py"),
        ("supplied_jets", "tutorial_supplied_jets.py"),
    ]
    manifest = {
        "description": "Generated tutorial snapshots; not a paper benchmark study.",
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "matplotlib")},
        "honeycomb_uq": hc.__version__,
        "module_sha256": hashlib.sha256(Path(hc._core.__file__).read_bytes()).hexdigest(),
        "python_sources_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((ROOT / "python" / "honeycomb_uq").glob("*.py"))
        },
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tutorials": {},
    }
    unknown = set(names)-{name for name, _ in tutorials}
    if unknown:
        raise SystemExit(f"unknown tutorials: {', '.join(sorted(unknown))}")
    if names and (output / "manifest.json").exists():
        kept = json.loads((output / "manifest.json").read_text())["tutorials"]
        manifest["tutorials"] = {name: kept[name] for name, _ in tutorials if name in kept and name not in names}
    for name, filename in tutorials:
        if names and name not in names:
            continue
        source = ROOT / "examples" / filename
        namespace = runpy.run_path(str(source))
        destination = output / name
        destination.mkdir(parents=True, exist_ok=True)
        captured = io.StringIO()
        with redirect_stdout(captured):
            if name == "supplied_jets":
                namespace["main"]()
            else:
                namespace["run"](destination)
        (destination / "output.txt").write_text(captured.getvalue())
        for folder in [p for p in destination.iterdir() if p.is_dir()]:
            shutil.rmtree(folder)              # working folders (a study and its returned files), not exhibits
        manifest["tutorials"][name] = {
            "source": str(source.relative_to(ROOT)),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "assets": sorted(p.name for p in destination.iterdir() if p.is_file()),
        }
        print(f"Generated {name} tutorial assets")
    manifest["tutorials"] = {name: manifest["tutorials"][name] for name, _ in tutorials if name in manifest["tutorials"]}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
