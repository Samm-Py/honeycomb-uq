"""Build the thin C++ binding with CMake; SPARROW remains an external dependency."""
import os
from pathlib import Path
import subprocess
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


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


setup(ext_modules=[Extension("honeycomb_uq._core", sources=[])],
      cmdclass={"build_ext": CMakeBuild})
