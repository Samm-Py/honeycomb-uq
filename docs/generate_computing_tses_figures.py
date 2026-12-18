"""Draw the figures of docs/computing_tses.rst.

Run from the repository root: PYTHONPATH=python python docs/generate_computing_tses_figures.py

Both figures use the page's worked example, sqrt(x) at 4, which is exact: they run the methods' steps on truncated
power series (numpy for the residual method's steps, fractions for the Newton comparison). They explain the method;
they are not results.
"""
from fractions import Fraction
import os
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"honeycomb_uq_mpl"))

OUT = ROOT/"docs"/"_static"/"computing_tses"
BLUE, ORANGE, GREEN, PURPLE, INK, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#191919", "#8c8c8c"


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                         "axes.spines.right": False})


def residual_steps(degree=3):
    """The residual method on R(u, x) = u^2 - x at a = 4, on polynomials in eps truncated at `degree`: u_0 from the
    real solve, then J u_k = -[R(U_<k, 4 + eps)]_k. Returns the coefficients u_0..u_degree."""
    u0 = 2.0                                          # the real solve: u^2 = 4
    J = 2*u0
    u = np.zeros(degree+1)
    u[0] = u0
    x = np.zeros(degree+1)
    x[:2] = 4.0, 1.0                                  # 4 + eps
    for k in range(1, degree+1):
        r = (np.convolve(u, u)[:degree+1]-x)          # the residual at the state known so far (u_k.. still zero)
        assert np.allclose(r[:k], 0)                  # the lower degrees already vanish
        u[k] = -r[k]/J
    return u


def by_hand_figure(plt):
    """Three steps of the residual method on sqrt(x) at 4: the TSE so far against sqrt(x) (top) and the residual it
    leaves, which vanishes at the anchor to one more order each step (bottom)."""
    u = residual_steps(3)
    assert np.allclose(u, [2, 1/4, -1/64, 1/512])     # the page's numbers, and the next one
    x = np.linspace(0.3, 9.0, 600)
    eps = x-4.0
    leading = ["$-\\epsilon$", "$\\epsilon^2/16$", "$-\\epsilon^3/128+\\dots$"]
    found = ["$u_0=2$, $J=4$", "$u_1=1/4$", "$u_2=-1/64$"]
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.6), layout="constrained", sharex=True, sharey="row")
    for k in range(3):
        top, bottom = axes[0, k], axes[1, k]
        U = sum(u[j]*eps**j for j in range(k+1))
        top.plot(x, np.sqrt(x), color=GREY, lw=2.5, label="$\\sqrt{x}$, the solution of $R=0$")
        top.plot(x, U, color=BLUE, lw=1.8, label="the TSE so far")
        top.plot(4, 2, "o", color=INK, ms=4.5, label="the anchor")
        top.set_title(f"({'abc'[k]}) Degree {k}: {found[k]}")
        bottom.axhline(0, color=GREY, lw=0.8)
        bottom.plot(x, U**2-x, color=ORANGE, lw=1.8, label="the residual $R(U,x)=U^2-x$")
        bottom.plot(4, 0, "o", color=INK, ms=4.5)
        bottom.text(0.97, 0.95, f"$R=${leading[k]}", transform=bottom.transAxes, ha="right", va="top", fontsize=9)
        bottom.set_xlabel("$x$")
    axes[0, 0].set_ylabel("$u$")
    axes[1, 0].set_ylabel("$R$")
    axes[0, 0].set_ylim(0.4, 3.4)
    axes[1, 0].set_ylim(-5.5, 4.0)
    handles = [h for ax in (axes[0, 0], axes[1, 0]) for h in ax.get_legend_handles_labels()[0]]
    labels = [lab for ax in (axes[0, 0], axes[1, 0]) for lab in ax.get_legend_handles_labels()[1]]
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(OUT/"by_hand.png", dpi=150)
    plt.close(fig)
    return u


def _mul(a, b, n):
    """Product of two power series in eps (lists of Fractions), truncated after degree n."""
    return [sum(a[i]*b[k-i] for i in range(k+1)) for k in range(n+1)]


def _div(a, b, n):
    """Quotient a/b of two power series, truncated after degree n (b[0] != 0)."""
    q = []
    for k in range(n+1):
        q.append((a[k]-sum(q[i]*b[k-i] for i in range(k)))/b[0])
    return q


def newton_steps(n=7, iterations=7):
    """sqrt(4 + eps) to degree n from the real solution u = 2, by Newton's method in hypercomplex (truncated series)
    arithmetic, U <- U - R(U)/R'(U), and by the residual method's corrections, U <- U - (R(U) - R_0)/J. Returns, for
    each method, the highest degree whose coefficients are all exact after each iteration."""
    exact = [Fraction(2)]                                       # sqrt(4 + eps) = 2 (1 + eps/4)^(1/2)
    binomial = Fraction(1)
    for k in range(1, n+1):
        binomial *= (Fraction(1, 2)-k+1)/k
        exact.append(2*binomial/4**k)
    x = [Fraction(4), Fraction(1)]+[Fraction(0)]*(n-1)          # 4 + eps

    def residual(U):
        return [a-b for a, b in zip(_mul(U, U, n), x)]

    def reached(U):
        d = -1
        while d < n and U[d+1] == exact[d+1]:
            d += 1
        return d
    results = {}
    for name in ("newton", "residual"):
        U = [Fraction(2)]+[Fraction(0)]*n
        row = [reached(U)]
        for _ in range(iterations):
            R = residual(U)
            if name == "newton":
                step = _div(R, [2*u for u in U], n)             # R'(U) = 2U, in hypercomplex arithmetic
            else:
                step = [Fraction(0)]+[r/4 for r in R[1:]]        # the real Jacobian J = 4; the value stays 2
            U = [u-s for u, s in zip(U, step)]
            row.append(reached(U))
        results[name] = row
    assert exact[:4] == [2, Fraction(1, 4), Fraction(-1, 64), Fraction(1, 512)]
    return results


def newton_figure(plt):
    """Which coefficients of sqrt(4 + eps) are exact after each iteration: Newton's method in hypercomplex arithmetic
    (the exact degrees double) against the residual method (one degree per step)."""
    n, iterations = 7, 7
    reached = newton_steps(n, iterations)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.3), layout="constrained", sharey=True)
    titles = {"newton": "(a) Newton's method in hypercomplex numbers", "residual": "(b) The residual method"}
    for ax, name in zip(axes, ("newton", "residual")):
        for i, d in enumerate(reached[name]):
            for k in range(n+1):
                ax.add_patch(plt.Rectangle((k-0.42, i-0.42), 0.84, 0.84, color=BLUE if k <= d else "#e6e6e6", lw=0))
        ax.set(xlim=(-0.6, n+0.6), ylim=(iterations+0.6, -0.6), xticks=range(n+1), yticks=range(iterations+1),
               xlabel="degree", title=titles[name])
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("iterations")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color="#e6e6e6")]
    fig.legend(handles, ["exact", "not yet"], loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(OUT/"newton.png", dpi=150)
    plt.close(fig)
    return reached


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    OUT.mkdir(parents=True, exist_ok=True)
    u = by_hand_figure(plt)
    print("by hand: u =", u.tolist())
    reached = newton_figure(plt)
    print("highest exact degree after each iteration:", reached)


if __name__ == "__main__":
    main()
