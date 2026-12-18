"""Run tutorial programs and capture reproducible documentation exhibits.

Run from the repository root: PYTHONPATH=python python docs/generate_tutorial_assets.py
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


def main():
    output = ROOT / "docs" / "_static" / "tutorials"
    tutorials = [
        ("workflow", "tutorial_workflow.py"),
        ("surrogate", "tutorial_surrogate.py"),
        ("files", "tutorial_files.py"),
        ("cpp_model", "tutorial_cpp_model.py"),       # needs SPARROW_ROOT, CMake and a C++ compiler
        ("supplied_jets", "tutorial_supplied_jets.py"),
        ("directional", "tutorial_directional.py"),
        ("local_pca", "tutorial_local_pca.py"),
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
    for name, filename in tutorials:
        source = ROOT / "examples" / filename
        namespace = runpy.run_path(str(source))
        destination = output / name
        destination.mkdir(parents=True, exist_ok=True)
        captured = io.StringIO()
        with redirect_stdout(captured):
            if name == "supplied_jets":
                namespace["main"]()
            elif name in ("workflow", "surrogate", "files", "cpp_model"):
                namespace["run"](destination)
            else:
                namespace["run"](destination, n_samples=100000, validation_samples=20000)
        (destination / "output.txt").write_text(captured.getvalue())
        for folder in [p for p in destination.iterdir() if p.is_dir()]:
            shutil.rmtree(folder)              # working folders (a study and its returned files), not exhibits
        manifest["tutorials"][name] = {
            "source": str(source.relative_to(ROOT)),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "assets": sorted(p.name for p in destination.iterdir() if p.is_file()),
        }
        print(f"Generated {name} tutorial assets")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
