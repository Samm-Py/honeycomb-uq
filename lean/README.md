# NestedChains: a Lean certificate for the nested-anchors rate

The nested-anchors proposition of the SROM-TSE paper's supplement (in preparation; Proposition B.1 in the
file comments, its number in an earlier draft): anchor chains that add `D^q`-sampled anchors, with steps in
between that keep the first anchor and do not increase `J_q`, satisfy
`E[J_q] <= (d kappa / q)^(-q/d) G^((q+d)/d) N^(-q/d)` after `N` steps, for anchors placed on the
input law. Draws and the RMSE are outside the statement, as they are outside the proposition.

## Files

- `NestedChains/Defs.lean`: the definitions the statement uses (trusted: read these).
- `Challenge.lean`: the statement, with the proof left as `sorry` (trusted: read this).
- `Solution.lean`: the same theorem with its proof, importing `Defs` and the proof modules, never
  `Challenge`.
- Proof modules in `NestedChains/`: `Measurability` (r_a, J_q, the density, appending),
  `Markov` (the kernels are Markov; the chain's law is a probability measure), `MicroMacro`
  (Lemma 1), `Holder` and `ExpectedGain` (Lemma 2), `Sequence` (Lemma 3), `Chain` (the first
  anchor stays put, the moment bound, Jensen, the expected recursion).
- `comparator.json`: what `lake comparator` checks: the theorem `NestedChains.nested_chain_rate`,
  proved with no axioms beyond `propext`, `Quot.sound` and `Classical.choice` (so no `sorry`).

The certificate is the comparator's verdict on `Solution.lean` against `Challenge.lean`. It vouches
for exactly the statement in `Challenge.lean` and `Defs.lean`, nothing more.

### The corollary: Proposition 1 of the paper (added 2026-11-16)

Proposition 1 of the paper is the simple case of the nested-anchors proposition, stated in the supplement as a
corollary. Its own certificate follows the same pattern; the trusted statement was reviewed by hand on 2026-11-16.

- `NestedChains/Defs2.lean`: the cone, the uniform interior cone condition, and the explicit constants `coneG` and
  `coneConstant` (trusted: read these, with `Defs.lean`).
- `Challenge2.lean`: `NestedChains.nested_chain_rate_cone`, with the proof left as `sorry` (trusted). Hypotheses: the
  law carried by a set S of diameter at most R with the cone condition (half-angle theta, length h), a density at least
  b on S (P(A) >= b vol(A cap S)), the first anchor a_1 in S, and the chain of `Challenge.lean`. Conclusion: the same
  bound with C = (q/(d kappa b))^(q/d) (2 max(1, cR/h)/sin theta)^q (closed form proved as `coneConstant_eq`).
- `Solution2.lean`: the proof, from `nested_chain_rate` through `NestedChains/Cone.lean` (a ball inside the cone;
  conditions (i)-(iii) of SM2.1) and `NestedChains/ConeConstant.lean`; also `nested_chain_rate_cone_of_dist_le`, the
  version without a_1 in S, whose constant grows like max(1, cR/h)^q.
- `Instance2.lean`: the uniform law on the unit ball satisfies every hypothesis, for every d >= 1 (not vacuous).
- `comparator2.json`: what `lake comparator --config comparator2.json` checks.

Not formalized: that a bounded support with a Lipschitz boundary satisfies the cone condition (Grisvard, Thm 1.2.2.2,
plus compactness for one angle and length), which the paper cites. Drafted with an AI coding assistant and brought in
after review; on 2026-11-16 the build, both comparators and `--paranoid` on the corollary (six kernels) passed.

## Commands

Lake needs a recent git, and `lake comparator` a bubblewrap with `--clearenv` (0.13.1 works; 0.4 does
not). Put both first on `PATH`, for example from a conda environment.

```bash
export PATH="$CONDA_PREFIX/bin:$HOME/.elan/bin:$PATH"   # git and bubblewrap from a conda environment
lake exe cache get          # prebuilt Mathlib (once)
lake build                  # typechecks Defs and Challenge (the `sorry` warning is expected)
lake comparator             # judges Solution against Challenge: "Your solution is okay!"
lake comparator --paranoid  # also replays the proof through Lean's bundled external checkers
lake comparator --config comparator2.json             # the corollary (Proposition 1)
lake comparator --config comparator2.json --paranoid
```
