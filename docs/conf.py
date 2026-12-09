"""Sphinx documentation, using the same theme and source style as SPARROW."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

project = "SPARROW-SROM"
copyright = "2026, SPARROW-SROM contributors"
release = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.doctest",
    "myst_parser",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
# Dated benchmark reviews are standalone repository reports. Their links also
# reach source/benchmark documents outside the Sphinx source tree.
exclude_patterns = ["_build", "_static", "requirements.txt", "*REVIEW_*.md", "SETUP_OPTIMIZATIONS_*.md", "design"]
html_theme = "sphinx_rtd_theme"
html_title = "SPARROW-SROM"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sourcelink = False
html_theme_options = {"navigation_depth": 3, "collapse_navigation": False}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
nitpicky = True
# External libraries are not required to publish intersphinx inventories for a
# local build. Explicit API links within this project are still checked.
nitpick_ignore = [("py:class", "numpy.ndarray")]
doctest_global_setup = "import numpy as np\nimport sparrow_srom as ss"
