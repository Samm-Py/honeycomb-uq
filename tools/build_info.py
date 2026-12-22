"""Record which SPARROW a compiled module was built with: python tools/build_info.py MODULE INCLUDE_DIR [...]

CMake runs this each time it links a module (honeycomb_build_info in CMakeLists.txt). Beside MODULE, for example
_core.cpython-311-x86_64-linux-gnu.so, it writes _core.sparrow.json: the commit of the SPARROW checkout that INCLUDE_DIR
belongs to, whether its headers had uncommitted changes, and the module's SHA-256, so a record left beside another
module is recognised (read_record). The commit is null when the headers are not tracked by git, as in an unpacked archive.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

HEADER = "otinum/otinum.hpp"


def _git(folder, *args):
    try:
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sparrow_revision(include):
    """(commit, dirty) of the checkout holding these headers; (None, None) unless git tracks them. Without that test, an
    archive unpacked inside another repository would be given that repository's commit."""
    if _git(include, "ls-files", "--error-unmatch", HEADER) is None:
        return None, None
    return _git(include, "rev-parse", "HEAD"), bool(_git(include, "status", "--porcelain", "--untracked-files=no", "--", "."))


def record_path(module):
    module = Path(module)
    return module.with_name(module.name.split(".")[0] + ".sparrow.json")


def _sha256(module):
    return hashlib.sha256(Path(module).read_bytes()).hexdigest()


def write_record(module, includes):
    include = next((Path(p) for p in includes if (Path(p) / HEADER).is_file()), None)
    commit, dirty = sparrow_revision(include) if include else (None, None)
    record = {"module": Path(module).name, "module_sha256": _sha256(module), "sparrow_commit": commit,
              "sparrow_dirty": dirty, "linked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    record_path(module).write_text(json.dumps(record, indent=2) + "\n")
    return record


def read_record(module):
    """The record written with this very module, or None if there is none or it belongs to another build."""
    path = record_path(module)
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    return record if record["module_sha256"] == _sha256(module) else None


if __name__ == "__main__":
    write_record(sys.argv[1], [p for arg in sys.argv[2:] for p in arg.split(";") if p])
