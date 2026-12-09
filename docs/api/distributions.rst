Input distributions
=======================

The current families are independent products of normal, uniform, lognormal,
gamma, exponential, beta, triangular, Gumbel, and Weibull marginals, and nonsingular
multivariate Gaussians. All samples, anchors, and distance calculations use the
same physical input coordinates.

.. autoclass:: sparrow_srom.Normal
   :members:

``mean`` and ``std`` are the normal distribution's arithmetic mean and positive
standard deviation. Both must be finite.

.. autoclass:: sparrow_srom.Uniform
   :members:

``lower`` and ``upper`` must be finite and strictly increasing.

.. autoclass:: sparrow_srom.Lognormal
   :members: from_mean_std, from_mean_cv

``Lognormal(log_mean, log_std)`` takes the parameters of ``log X``, the usual
mathematical convention. The Borehole UQ variant's ``r ~ Lognormal(7.71, 1.0056)``
is written this way. Specifications by the arithmetic mean and spread of ``X``
itself use ``from_mean_std`` or ``from_mean_cv``. For example, the thermal fin's
conductivity ``k`` with mean 7.1 and coefficient of variation 0.2 is
``Lognormal.from_mean_cv(7.1, 0.2)``. Mixing the two conventions changes the
law silently, which is why the field names say ``log``.

.. autoclass:: sparrow_srom.Gamma
   :members: from_mean_std

.. autoclass:: sparrow_srom.Exponential

.. autoclass:: sparrow_srom.Beta
   :members: from_mean_std

.. autoclass:: sparrow_srom.Triangular
   :members: symmetric

A triangular law has three parameters, so a mean and spread do not determine it.
The library never assumes a shape: ``Triangular(lower, mode, upper)`` is the
general form. The only moment-based constructor, ``symmetric(mean, std)``, names
its assumption: mode at the mean, ends at :math:`\pm\sqrt 6` standard
deviations. The thermal fin's Case 2 uses it because its source paper assumes
symmetry.

.. autoclass:: sparrow_srom.Gumbel
   :members: from_mean_std

The Gumbel law of maxima (right-skewed, unbounded on both sides), the usual model
of extreme live loads. The steel column's variable loads, mean 600 000 N and
standard deviation 90 000 N, are ``Gumbel.from_mean_std(6e5, 9e4)``.

.. autoclass:: sparrow_srom.Weibull
   :members: from_mean_std

``Weibull(shape, scale)`` is supported on :math:`[0, \infty)`. ``from_mean_std``
solves for the shape that gives the coefficient of variation, then sets the scale
from the mean: the steel column's Young's modulus, mean 210 000 MPa and standard
deviation 4200 MPa, has shape about 63.4.

All families work wherever a marginal is accepted: in ``Independent`` laws for
sampling, CDFs, quantiles, raw and absolute moments, log densities, input-SROM
optimization, surrogate statistics, sensitivity indices (as independent inputs),
and ``SROM.save``. Correlated non-Gaussian laws are not supported; dependence is
available for multivariate normals only.

.. autoclass:: sparrow_srom.Independent
   :members: sample, transform_uniform, cdf, quantiles, raw_moments, absolute_moments, cross_moments, contains, bounds, logpdf

Supply a nonempty sequence of marginals: ``Normal``, ``Uniform``, ``Lognormal``,
``Gamma``, ``Exponential``, ``Beta``, ``Triangular``, ``Gumbel``, or ``Weibull``.
``sample(size, seed)`` returns an array of shape ``(size, dimension)``.
``cdf(grid)`` expects marginal grids shaped ``(dimension, grid_size)``.
``raw_moments(orders)`` returns ``(dimension, len(orders))``.
``cross_moments()`` returns :math:`\mathbb E[XX^T]`, not covariance.
``logpdf(x)`` returns the joint log density at points of shape ``(..., dimension)``
and ``-inf`` outside a bounded support; importance-sampling weights use it.
``MultivariateNormal.logpdf`` is the joint Gaussian density, never the product of
its marginal densities. ``transform_uniform(u)`` maps unit-cube points of shape
``(n, dimension)`` to the law (inverse marginal CDFs here; ``mean + L Phi^-1(u)``
for ``MultivariateNormal``), clipping ``u`` away from 0 and 1; randomized QMC and
the Sobol IID streams use it.

.. autoclass:: sparrow_srom.MultivariateNormal
   :members: sample, transform_uniform, cross_moments, logpdf

The covariance must be finite, symmetric, and positive definite. Singular input
laws are rejected. This class inherits the marginal-statistics and support
interfaces from ``Independent`` but overrides sampling and cross-moments to
preserve dependence. In particular,
:math:`\mathbb E[XX^T]=\Sigma+\mu\mu^T`.

Sampling accepts a seed or a NumPy generator. For reproducible experiments,
record the generator/seed and batching configuration, and use separate streams
for input fitting, output integration, and original-model validation.
