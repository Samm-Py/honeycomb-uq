"""tools/build_info.py names the SPARROW commit a module was built with, and never another repository's."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

_SPEC = spec_from_file_location("build_info", Path(__file__).resolve().parents[1] / "tools" / "build_info.py")
info = module_from_spec(_SPEC)
_SPEC.loader.exec_module(info)


def git(folder, *args):
    return subprocess.run(["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class BuildInfo(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.include = self.checkout(self.root / "sparrow")
        self.module = self.root / "_model.cpython-311-x86_64-linux-gnu.so"
        self.module.write_bytes(b"first build")

    def headers(self, root):
        (root / "include" / "otinum").mkdir(parents=True)
        (root / "include" / info.HEADER).write_text("// header\n")
        return root / "include"

    def checkout(self, root):
        include = self.headers(root)
        git(root, "init", "-q")
        git(root, "add", ".")
        git(root, "commit", "-q", "-m", "one")
        return include

    def test_names_the_commit(self):
        record = info.write_record(self.module, [str(self.include)])
        self.assertEqual(record["sparrow_commit"], git(self.include, "rev-parse", "HEAD"))
        self.assertFalse(record["sparrow_dirty"])
        self.assertEqual(info.record_path(self.module).name, "_model.sparrow.json")
        self.assertEqual(info.read_record(self.module), record)

    def test_reports_changed_headers(self):
        (self.include / info.HEADER).write_text("// edited\n")
        self.assertTrue(info.write_record(self.module, [str(self.include)])["sparrow_dirty"])

    def test_archive_inside_another_repository_has_no_commit(self):
        archive = self.headers(self.root / "sparrow" / "vendor")
        self.assertIsNone(info.write_record(self.module, [str(archive)])["sparrow_commit"])

    def test_record_of_another_build_is_refused(self):
        info.write_record(self.module, [str(self.include)])
        self.module.write_bytes(b"second build")
        self.assertIsNone(info.read_record(self.module))


if __name__ == "__main__":
    unittest.main()
