"""Draw the workflow's clickable flowchart for the documentation.

Run from the repository root: python docs/generate_flowchart.py

docs/flowchart/workflow.tex (the paper's flowchart, with each box a link) is compiled with latex and converted by dvisvgm
into docs/_static/flowchart/workflow.svg, which how_it_works.rst embeds inline so that its links work. Needs a TeX
installation with dvisvgm; the SVG is committed, so building the documentation does not.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"docs"/"flowchart"/"workflow.tex"
TARGET = ROOT/"docs"/"_static"/"flowchart"/"workflow.svg"


def tidy(svg):
    """The inline-ready SVG: no XML header, a class and a fluid width, glyph ids that cannot clash with the page's,
    and each link's helper rule removed (its transparent link area stays)."""
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg)
    svg = re.sub(r"<!--.*?-->\s*", "", svg, flags=re.S)
    svg = re.sub(r"<svg ([^>]*?)width='[^']*' height='[^']*'",
                 r"<svg class='hc-flowchart' role='img' aria-label='The workflow' \1", svg, count=1)
    svg = re.sub(r"(id='|xlink:href='#)(g\d+-\d+)'", r"\1hcwf-\2'", svg)

    def link(match):
        body = re.sub(r"<rect [^>]*transform=[^>]*/>\s*", "", match.group(2))      # the drawn rule
        return match.group(1)+body+"</a>"
    svg = re.sub(r"(<a [^>]*>)(.*?)</a>", link, svg, flags=re.S)
    assert svg.count("<a ") == svg.count("fill-opacity='0'"), "every link keeps one transparent area"
    return svg


def main():
    with tempfile.TemporaryDirectory() as work:
        shutil.copy(SOURCE, work)
        subprocess.run(["latex", "-interaction=nonstopmode", "-halt-on-error", SOURCE.name], cwd=work, check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run(["dvisvgm", "--no-fonts", "--exact", "--linkmark=none", SOURCE.with_suffix(".dvi").name,
                        "-o", "workflow.svg"], cwd=work, check=True, capture_output=True)
        svg = tidy((Path(work)/"workflow.svg").read_text())
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(svg)
    links = re.findall(r"<a xlink:href='#([^']+)'", svg)
    print(f"wrote {TARGET.relative_to(ROOT)}: {len(links)} links to {sorted(set(links))}")


if __name__ == "__main__":
    main()
