"""Build the thin C++ binding with CMake; SPARROW remains an external dependency."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py


class BuildPyWithHeaders(build_py):
    """Ship the C++ headers inside the package (honeycomb_uq/include), for include_dir() and CppModel libraries."""
    def run(self):
        super().run()
        source = Path(__file__).resolve().parent / "include" / "honeycomb_uq"
        target = Path(self.build_lib) / "honeycomb_uq" / "include" / "honeycomb_uq"
        target.mkdir(parents=True, exist_ok=True)
        for header in sorted(source.glob("*.hpp")):
            shutil.copy2(header, target / header.name)


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        source = Path(__file__).resolve().parent
        build = Path(self.build_temp).resolve() / ext.name
        build.mkdir(parents=True, exist_ok=True)
        output = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        args = ["cmake", "-S", str(source), "-B", str(build),
                "-DCMAKE_BUILD_TYPE=Release", "-DSROM_BUILD_TESTS=OFF", "-DSROM_BUILD_BENCHMARKS=OFF",
                f"-DPython3_EXECUTABLE={sys.executable}",
                f"-DSROM_PYTHON_OUTPUT_DIR={output}"]
        if os.environ.get("SPARROW_ROOT"):
            args.append(f"-DSPARROW_ROOT={os.environ['SPARROW_ROOT']}")
        subprocess.run(args, check=True)
        subprocess.run(["cmake", "--build", str(build), "--parallel", "2"], check=True)

    def copy_extensions_to_source(self):
        """--inplace copies only the extension; the record of its SPARROW commit (tools/build_info.py) goes with it."""
        super().copy_extensions_to_source()
        for ext in self.extensions:
            package, _, name = ext.name.rpartition(".")
            record = Path(self.build_lib, *package.split("."), f"{name}.sparrow.json")
            shutil.copy2(record, self.get_finalized_command("build_py").get_package_dir(package))


setup(ext_modules=[Extension("honeycomb_uq._core", sources=[])],
      cmdclass={"build_ext": CMakeBuild, "build_py": BuildPyWithHeaders})
