"""Draw the Honeycomb UQ logo from the library itself: coverage anchors for a two-dimensional Gaussian law, their
Voronoi cells clipped to a hexagon, shaded deep amber at the centre and lighter outward. With many cells, the cells of an
optimal planar quantizer become regular hexagons; here thirty cells follow the bell of the law.

    PYTHONPATH=python python docs/generate_logo.py        # writes docs/_static/logo/
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon, RegularPolygon
from scipy.spatial import Voronoi
import honeycomb_uq as hc

OUT = Path(__file__).resolve().parent/"_static"/"logo"
HONEY = ["#F6C443", "#F2B233", "#EBA12A", "#E08E22", "#D27A1B", "#C06616"]
EDGE, DOT, INK, CREAM = "#5A3410", "#3B220A", "#3B220A", "#F0E6D8"
LATO = Path("/usr/share/fonts/truetype/lato")
plt.rcParams["svg.hashsalt"] = "honeycomb-uq-logo"


def mark_data(K=30, seed=0):
    """Anchors, their Voronoi cells (far guard points close every cell) and each cell's honey tone."""
    law = hc.Independent([hc.Normal(0., .42), hc.Normal(0., .42)])
    pts = hc.coverage_anchors(law, K, power=4., seed=seed, n_samples=60000).support
    guard = 60.*np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])
    vor = Voronoi(np.vstack([pts, guard]))
    polys = [vor.vertices[vor.regions[vor.point_region[i]]] for i in range(len(pts))]
    r = np.linalg.norm(pts, axis=1)
    tone = [HONEY[5-min(5, int(5*(1-np.exp(-ri**2/.5))))] for ri in r]
    return pts, polys, tone


def inside_hexagon(p, margin):
    """Points of the pointy-top unit hexagon at least `margin` inside its edges."""
    normals = np.array([[np.cos(a), np.sin(a)] for a in np.radians(60*np.arange(6))])
    return np.max(p @ normals.T, axis=1) <= np.cos(np.radians(30))-margin


def draw_mark(ax, data, lw, dots):
    pts, polys, tone = data
    clip = RegularPolygon((0, 0), numVertices=6, radius=1., orientation=0, transform=ax.transData,
                          facecolor="none", edgecolor="none")
    ax.add_patch(clip)
    for poly, colour in zip(polys, tone):
        cell = Polygon(poly, closed=True, facecolor=colour, edgecolor=EDGE, linewidth=lw, joinstyle="round")
        ax.add_patch(cell)
        cell.set_clip_path(clip)
    if dots:
        keep = inside_hexagon(pts, .07)
        ax.scatter(pts[keep, 0], pts[keep, 1], s=10*lw, color=DOT, zorder=5, linewidths=0)
    ax.add_patch(RegularPolygon((0, 0), numVertices=6, radius=1., orientation=0, facecolor="none", edgecolor=EDGE,
                                linewidth=3*lw, joinstyle="round"))
    ax.set_xlim(-1.06, 1.06); ax.set_ylim(-1.06, 1.06); ax.set_aspect("equal"); ax.axis("off")


def save(fig, name, **kw):
    fig.savefig(OUT/name, transparent=True, metadata={"Date": None} if name.endswith(".svg") else None, **kw)
    plt.close(fig)


def mark(data, inches, lw, dots, name, dpi=100):
    fig = plt.figure(figsize=(inches, inches))
    draw_mark(fig.add_axes([0, 0, 1, 1]), data, lw, dots)
    save(fig, name, dpi=dpi)


def lockup(data, ink, accent, name, stacked=False):
    bold = font_manager.FontProperties(fname=LATO/"Lato-Bold.ttf")
    light = font_manager.FontProperties(fname=LATO/"Lato-Light.ttf")
    if stacked:
        fig = plt.figure(figsize=(3.2, 3.6))
        draw_mark(fig.add_axes([.14, .26, .72, .72*3.2/3.6]), data, 1.5, True)
        fig.text(.5, .1, "Honeycomb UQ", fontproperties=bold, fontsize=24, color=ink, ha="center")
        save(fig, name)
        return
    fig = plt.figure(figsize=(7.6, 1.8))
    draw_mark(fig.add_axes([.01, .02, 1.76/7.6, .96]), data, 1.5, True)
    t = fig.text(.27, .5, "Honeycomb", fontproperties=bold, fontsize=50, color=ink, va="center")
    box = t.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(box.x1+.3*50/72/7.6, .5, "UQ", fontproperties=light, fontsize=50, color=accent, va="center")
    save(fig, name)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = mark_data()
    mark(data, 5.12, 2.6, True, "mark.svg")
    for px, lw, dots in ((512, 2.6, True), (128, 1.2, True), (64, .7, False), (32, .45, False)):
        mark(data, px/100, lw, dots, f"mark_{px}.png")
    lockup(data, INK, HONEY[4], "lockup_light.svg")
    lockup(data, CREAM, HONEY[1], "lockup_dark.svg")
    lockup(data, INK, HONEY[4], "lockup_stacked.svg", stacked=True)
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())), "in", OUT)
