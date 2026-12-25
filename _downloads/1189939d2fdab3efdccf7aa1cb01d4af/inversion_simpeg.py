r"""
Inversion with SimPEG
=====================

A small 3D inversion of marine controlled-source electromagnetic (CSEM) data,
using emg3d as forward modeller within the new, modular inversion framework of
`SimPEG <https://simpeg.xyz>`_. The same example with pyGIMLi is given in
:ref:`sphx_glr_gallery_inversion_inversion_pygimli.py`.

We run two inversions:

1. **All subsurface cells are free**: 300 cells; a smooth inversion without any
   knowledge of the target.
2. **Only the target is free**: the background and the shape of the target are
   known, and we invert for the resistivity of the target.

The example is made to be small: two sources, 27 receivers, one frequency, and
coarse meshes. The observed data are computed on the same mesh as the data in
the inversion (an "inverse crime"), so the results are better than they would
be for real data.

.. warning::

    The new inversion framework is **not stable yet**. It is under development
    in the repository `simpeg/inversion-design-ideas
    <https://github.com/simpeg/inversion-design-ideas>`_, and will eventually
    land in SimPEG. Its interface can change at any time. This example was
    written with version ``v0.0.1``.

To install the framework:

.. code-block:: console

    pip install git+https://github.com/simpeg/inversion-design-ideas@v0.0.1

.. note::

    The functionality of the class ``Simulation`` in this example, which
    connects emg3d with SimPEG, will eventually land in
    ``emg3d.inversion.simpeg``; see the emg3d pull request `#341
    <https://github.com/emsig/emg3d/pull/341>`_.

"""
import warnings

import emg3d
import numpy as np
import inversion_ideas as ii
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from scipy.sparse import csr_array, eye_array
from scipy.sparse.linalg import LinearOperator
# sphinx_gallery_thumbnail_number = 3

# We limit the conjugate gradient iterations on purpose, no need for a warning.
warnings.filterwarnings('ignore', message='Conjugate gradient',
                        category=ii.errors.ConvergenceWarning)


###############################################################################
# Model and survey
# ----------------
#
# A deep-sea model: seawater (0.3 Ωm) above a background of 1 Ωm, with the
# seafloor at a depth of 2000 m. The target is a resistive block of 100 Ωm,
# 300 m below the seafloor. One layer of cells is enough for the water, as
# emg3d extends the outermost cells of the model as far as needed.

hx, hy, hz = np.full(10, 500.0), np.full(6, 500.0), np.full(6, 300.0)
grid = emg3d.TensorMesh([hx, hy, hz], origin=(-2500, -1500, -3500))

# Cell centers in the shape of the model
xx, yy, zz = np.meshgrid(grid.cell_centers_x, grid.cell_centers_y,
                         grid.cell_centers_z, indexing='ij')
subsurface = zz < -2000
target = (abs(xx) < 1000) & (abs(yy) < 500) & (zz > -2900) & (zz < -2300)

# Starting model and true model
res_start = np.where(subsurface, 1.0, 0.3)
res_true = np.where(target, 100.0, res_start)

# Two inline sources, 50 m above the seafloor
src_x = np.array([-2100, 2100])
sources = emg3d.surveys.txrx_coordinates_to_dict(
    emg3d.TxElectricDipole, (src_x, 0, -1950, 0, 0))

# Three lines of nine inline receivers on the seafloor
rec_x = np.arange(-2000, 2001, 500)
rec_y = np.array([-750, 0, 750])
receivers = emg3d.surveys.txrx_coordinates_to_dict(
    emg3d.RxElectricPoint,
    (np.tile(rec_x, rec_y.size), np.repeat(rec_y, rec_x.size), -2000, 0, 0))

survey = emg3d.Survey(
    sources=sources,
    receivers=receivers,
    frequencies=1.0,
    noise_floor=1e-15,
    relative_error=0.01,
)

###############################################################################
# The true model with the sources (stars) and receivers (triangles).

# Three colors for the three resistivities, from the colormap of the results
popts = {'norm': LogNorm(vmin=0.3, vmax=100), 'cmap': 'Spectral_r'}
ticks = [0.3, 1, 100]
labels = ['Water\n0.3 Ωm', 'Subsurface\n1 Ωm', 'Target\n100 Ωm']
colors = plt.get_cmap(popts['cmap'])(popts['norm'](ticks))
mopts = {'norm': BoundaryNorm([0, 0.6, 1.4, 198.6], 3),  # Centered at ticks
         'cmap': ListedColormap(colors)}

grid.plot_3d_slicer(
    res_true.ravel('F'), xslice=250, yslice=250, zslice=-2450,
    pcolor_opts=mopts)

# Add the survey
fig = plt.gcf()
fig.suptitle('True resistivity model')
fig.subplots_adjust(left=0.15, right=0.86)
axs = fig.get_children()
axs[3].collections[0].colorbar.set_ticks(ticks, labels=labels)
rec = survey.receiver_coordinates()
src = survey.source_coordinates()
for ax, i, j in [(axs[1], 0, 1), (axs[2], 0, 2), (axs[3], 2, 1)]:
    ax.plot(rec[i], rec[j], 'kv', ms=4)
    ax.plot(src[i], src[j], 'r*', ms=10)

###############################################################################
# Simulation
# ----------
#
# We invert for the logarithm of the resistivity, :math:`m = \ln\rho`, which
# keeps the resistivities positive. Here, emg3d takes the logarithm, including
# the chain rule, through its ``mapping``; in the pyGIMLi example, pyGIMLi
# does.
#
# To keep the run time low, the tolerances of the solver are loose and the
# computational mesh is coarse. The mesh is large enough, but its cells are too
# coarse for real data: the error of the computed data is larger than the
# noise. It does not matter here, as the observed data have the same error. For
# such small computations it is faster to run them serially (``max_workers=1``)
# than to start new processes.

simulation = emg3d.Simulation(
    survey=survey,
    model=emg3d.Model(grid, np.log(res_true), mapping='LnResistivity'),
    max_workers=1,
    gridding='single',
    gridding_opts={
        'center': (0, 0, -2000),
        'properties': [0.3, 1, 1, 0.3],
        'domain': ([-2300, 2300], [-1000, 1000], [-3100, -1900]),
        'min_width_limits': (200, 250, 100),
        'center_on_edge': True,
        'lambda_factor': 0.7,
        'mapping': 'Resistivity',
    },
    receiver_interpolation='linear',
    solver_opts={'tol': 1e-5, 'tol_gradient': 1e-2},
    tqdm_opts=False,
)
simulation

###############################################################################
# Model mesh and computational mesh
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The inversion uses the coarse model mesh, whereas emg3d computes the fields
# on a finer and larger computational mesh. emg3d interpolates the model to the
# computational mesh, and the gradient back to the model mesh. Where the edges
# of the two meshes do not coincide, the resistivities are averaged. We chose
# the cell widths such that the seafloor and the edges of the target lie on
# cell edges of both meshes. Outside the model mesh (magenta), the values of
# its outermost cells are used.

comp_grid = simulation.get_grid('TxED-1', 1.0)
comp_model = simulation.get_model('TxED-1', 1.0)

fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey='row',
                        constrained_layout=True)

for i, (name, mesh, res) in enumerate([
        ('Model mesh', grid, res_true),
        ('Computational mesh', comp_grid, np.exp(comp_model.property_x))]):
    axs[0, i].set_title(f"{name}: {mesh.n_cells:,} cells")

    # Sections through the target at y = 50 m and z = -2450 m
    iy = np.searchsorted(mesh.nodes_y, 50) - 1
    iz = np.searchsorted(mesh.nodes_z, -2450) - 1
    for ax, nodes, border, values in [
            (axs[0, i], mesh.nodes_z, grid.nodes_z, res[:, iy, :]),
            (axs[1, i], mesh.nodes_y, grid.nodes_y, res[:, :, iz])]:
        im = ax.pcolormesh(mesh.nodes_x/1e3, nodes/1e3, values.T,
                           edgecolors='k', linewidth=0.3, **mopts)
        x0, x1 = grid.nodes_x[[0, -1]]/1e3
        y0, y1 = border[[0, -1]]/1e3
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], 'm', lw=2)
    axs[1, i].set_xlabel('x (km)')

axs[0, 0].set_ylabel('z (km)')
axs[1, 0].set_ylabel('y (km)')
fig.colorbar(im, ax=axs, shrink=0.5).set_ticks(ticks, labels=labels)

###############################################################################
# Synthetic data
# ~~~~~~~~~~~~~~
#
# We compute the data of the true model and store them as observed data. emg3d
# adds random noise according to the noise floor and the relative error of the
# survey, and removes the data with offsets of less than 1 km. The noise
# differs in each run, so the results vary slightly.

simulation.compute(observed=True, min_offset=1000)
data = simulation.data.observed.data
std = survey.standard_deviation.data

###############################################################################
# emg3d as a simulation of the framework
# --------------------------------------
#
# A simulation in the framework needs the number of parameters and data, a
# ``__call__`` that returns the predicted data, and a ``jacobian``. The full
# Jacobian of a 3D problem is expensive, but we only need its products with
# vectors, which emg3d provides as ``jvec`` and ``jtvec``. Each of them costs
# one computation per source and frequency. We wrap them in a
# ``LinearOperator``.
#
# - The framework needs real data: we stack the real and imaginary parts of all
#   data that are not NaN.
# - The matrix ``P`` maps the free parameters to the cells of the model; its
#   transpose maps the result of ``jtvec`` back to the parameters. Cells that
#   are not mapped stay fixed.


class Simulation(ii.base.Simulation):
    """Simulation of the inversion framework using emg3d."""

    def __init__(self, simulation, res, P):
        """emg3d simulation, resistivities (for fixed cells), and mapping."""
        self.simulation = simulation
        self.shape = res.shape
        self.P = P
        self.fixed = np.where(P.sum(axis=1) > 0, 0, np.log(res.ravel('F')))
        self.finite = np.isfinite(simulation.data.observed.data)
        self.current = None

    @property
    def n_params(self):
        """Number of free parameters."""
        return self.P.shape[1]

    @property
    def n_data(self):
        """Number of data (real and imaginary parts)."""
        return 2*int(self.finite.sum())

    def to_real(self, data):
        """Complex data of emg3d to a real data vector."""
        return np.r_[data[self.finite].real, data[self.finite].imag]

    def to_complex(self, vector):
        """Real data vector to complex data of emg3d."""
        data = np.full(self.finite.shape, np.nan + 0j)
        real, imag = np.split(np.ravel(vector), 2)
        data[self.finite] = real + 1j*imag
        return data

    def log_res(self, model):
        """Return ln(resistivity) of all cells."""
        return (self.fixed + self.P @ model).reshape(self.shape, order='F')

    def update(self, model):
        """Compute the fields if the model changed."""
        if self.current is None or not np.array_equal(model, self.current):
            self.simulation.clean('computed')
            self.simulation.model.property_x = self.log_res(model)
            _ = self.simulation.misfit  # Computes fields and data weights
            self.current = model.copy()

    def __call__(self, model):
        """Return the predicted data."""
        self.update(model)
        return self.to_real(self.simulation.data.synthetic.data)

    def jacobian(self, model):
        """Return the Jacobian as a linear operator."""
        model = model.copy()

        def matvec(vector):
            self.update(model)
            cells = (self.P @ np.ravel(vector)).reshape(self.shape, order='F')
            return self.to_real(self.simulation.jvec(cells))

        def rmatvec(vector):
            self.update(model)
            cells = self.simulation.jtvec(self.to_complex(vector))
            return self.P.T @ cells.ravel('F')

        return LinearOperator(
            shape=(self.n_data, self.n_params),
            matvec=matvec,
            rmatvec=rmatvec,
            dtype=np.float64,
        )


###############################################################################
# The two simulations only differ in the mapping. Each gets its own copy of the
# emg3d simulation, as it is modified during the inversion.

# All subsurface cells are free
active = subsurface.ravel('F')
sim_all = Simulation(
    simulation=simulation.copy(),
    res=res_start,
    P=csr_array(eye_array(grid.n_cells, format='csc')[:, active]),
)

# One parameter: the resistivity of the target
sim_target = Simulation(
    simulation=simulation.copy(),
    res=res_start,
    P=csr_array(target.ravel('F')[:, None].astype(float)),
)

# Observed data and standard deviation as real vectors. The noise of emg3d has
# a fixed amplitude (std) and a random phase; the standard deviation of its
# real and imaginary parts is therefore std/sqrt(2).
d_obs = sim_all.to_real(data)
d_std = np.tile(std[sim_all.finite], 2)/np.sqrt(2)

# Starting models: 1 Ωm
m0_all = np.zeros(sim_all.n_params)
m0_target = np.zeros(sim_target.n_params)

###############################################################################
# Check the Jacobian
# ~~~~~~~~~~~~~~~~~~
#
# For any new simulation it is worth testing if ``rmatvec`` is the transpose of
# ``matvec``, :math:`w^T(Jv) = v^T(J^Tw)`. Here, the two can differ by a few
# percent, because of the loose tolerance of the solver
# (``tol_gradient=1e-2``); the difference vanishes with a tighter tolerance.

rng = np.random.default_rng(1848)
for name, sim, m0 in [('all', sim_all, m0_all),
                      ('target', sim_target, m0_target)]:
    jac = sim.jacobian(m0)
    v = rng.normal(size=sim.n_params)
    w = rng.normal(size=sim.n_data)/d_std
    print(f"{name:6s}: w'(Jv) = {w @ (jac @ v):9.3f}; "
          f"v'(J'w) = {v @ (jac.T @ w):9.3f}")

###############################################################################
# Inversion
# ---------
#
# We minimize
#
# .. math::
#
#     \phi(m) = \phi_d(m) + \beta\,\phi_m(m) ,
#
# where :math:`\phi_d` is the data misfit and :math:`\phi_m` the
# regularization, with one Gauss-Newton step per :math:`\beta`. Each step is
# solved approximately, with at most 20 iterations of the conjugate gradient
# method. The inversion stops when the data are fitted within the noise,
# :math:`\chi = \phi_d/N < 1`, when the model does not change any more, or
# after 30 iterations.


def invert(sim, regularization, m0, stop_at_chi=True):
    """Run the inversion; returns the final model and chi per iteration."""

    # Data misfit
    data_misfit = ii.DataMisfit(d_obs, d_std, sim)

    # Objective function; the starting beta balances the two terms
    beta_start = ii.utils.estimate_tradeoff_parameter(
        data_misfit, regularization, m0, seed=1234)
    beta = ii.hyperparams.CooledMultiplier(beta_start, cooling_factor=2)
    phi = data_misfit + beta*regularization

    # Stop if the model does not change or the target misfit is reached
    stopping_criterion = ii.conditions.ModelChanged(rtol=1e-3)
    if stop_at_chi:
        stopping_criterion = (
            stopping_criterion | ii.conditions.ChiTarget(data_misfit))

    inversion = ii.Inversion(
        phi,
        m0,
        minimizer=ii.minimize.GaussNewtonConjugateGradient(
            maxiter=1, cg_rtol=0.1, cg_kwargs={'maxiter': 20}),
        directives=[beta.update],
        stopping_criterion=stopping_criterion,
        max_iterations=30,
        log=False,
    )

    # Run the inversion; print and store the data misfit
    chi = []
    for model in inversion:
        chi.append(data_misfit.chi_factor(model))
        print(f"Iteration {inversion.counter:2d}: chi = {chi[-1]:7.2f}")

    return inversion.model, chi


###############################################################################
# All subsurface cells are free
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The regularization consists of the flatness in all directions and a small
# part of smallness (closeness to the starting model).
#
# The data are much more sensitive to shallow cells than to deep ones. To
# compensate for it, we weight the regularization of each cell with the square
# root of its sensitivity, so that cells with a low sensitivity are regularized
# less. The sensitivity is the norm of the corresponding column of the
# (error-weighted) Jacobian of the starting model. It needs one ``jtvec`` per
# datum, which is feasible for such a small data set.

jac = sim_all.jacobian(m0_all)
jac_rows = np.array([jac.rmatvec(row) for row in np.diag(1/d_std)])
sensitivity = np.linalg.norm(jac_rows, axis=0)
weights = np.sqrt(sensitivity/sensitivity.max())

reg_all = ii.create_tikhonov_regularization(
    grid, active_cells=active, cell_weights=weights, reference_model=m0_all,
    alpha_s=1e-6, alpha_x=1.0, alpha_y=1.0, alpha_z=1.0)

m_all, chi_all = invert(sim_all, reg_all, m0_all)

###############################################################################
# Only the target is free
# ~~~~~~~~~~~~~~~~~~~~~~~
#
# With only one parameter there is nothing to smooth, so smallness is enough.
# The misfit hardly changes close to the solution, so stopping at
# :math:`\chi=1` would be too early. We therefore run the inversion until the
# model does not change any more.

reg_target = ii.SimpleSmallness(1, reference_model=m0_target)

m_target, chi_target = invert(
    sim_target, reg_target, m0_target, stop_at_chi=False)

print(f"\nTarget resistivity: {np.exp(m_target[0]):.0f} Ωm (true: 100)")

###############################################################################
# Results
# -------
#
# With all cells free, the inversion finds the resistive target without knowing
# its position or shape. It recovers its top and its horizontal extent, but
# its lower half is hardly visible, and the resistivity is too low.
# More frequencies, for instance 0.25, 0.5, and 1 Hz, improve the result
# slightly, but the inversion takes several times longer.
#
# With only the target free, its resistivity is recovered well, as everything
# else is known. The remaining difference is due to the noise.
#
# The results of the examples with SimPEG and pyGIMLi are similar but not
# identical, mainly because the regularizations differ.

models = {
    'True model': res_true,
    'All cells free': np.exp(sim_all.log_res(m_all)),
    'Only target free': np.exp(sim_target.log_res(m_target)),
}

fig, axs = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True, sharey='row',
                        constrained_layout=True)

for i, (name, res) in enumerate(models.items()):

    # Vertical section through the target (0 < y < 500 m)
    ax = axs[0, i]
    ax.set_title(name)
    im = ax.pcolormesh(grid.nodes_x/1e3, grid.nodes_z/1e3, res[:, 3, :].T,
                       **popts)
    ax.plot([-1, 1, 1, -1, -1], [-2.9, -2.9, -2.3, -2.3, -2.9], 'k--')
    ax.plot(src_x/1e3, [-1.95, -1.95], 'r*', ms=10)
    ax.plot(rec_x/1e3, np.full(rec_x.size, -2.0), 'kv', ms=4)

    # Horizontal section through the target (-2600 < z < -2300 m)
    ax = axs[1, i]
    ax.pcolormesh(grid.nodes_x/1e3, grid.nodes_y/1e3, res[:, :, 3].T, **popts)
    ax.plot([-1, 1, 1, -1, -1], [-0.5, -0.5, 0.5, 0.5, -0.5], 'k--')
    ax.plot(src_x/1e3, [0, 0], 'r*', ms=10)
    ax.plot(*(c/1e3 for c in survey.receiver_coordinates()[:2]), 'kv', ms=4)
    ax.set_xlabel('x (km)')

axs[0, 0].set_ylabel('z (km)')
axs[1, 0].set_ylabel('y (km)')
fig.colorbar(im, ax=axs, label='Resistivity (Ωm)')

###############################################################################
# Data on the central receiver line for both sources, and the convergence of
# the two inversions.

responses = [
    ('Starting model', sim_all(m0_all), 'C7:'),
    ('All cells free', sim_all(m_all), 'C0-'),
    ('Only target free', sim_target(m_target), 'C1--'),
]
line = survey.receiver_coordinates()[1] == 0

fig, axs = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True)

for i, ax in enumerate(axs[:2]):
    ax.set_title(f"Source at x = {src_x[i]/1e3:.1f} km")
    ax.errorbar(rec_x/1e3, abs(data[i, line, 0]), yerr=std[i, line, 0],
                fmt='ko', ms=4, label='Observed')
    for name, response, style in responses:
        amplitude = abs(sim_all.to_complex(response)[i, line, 0])
        ax.plot(rec_x/1e3, amplitude, style, label=name)
    ax.set_yscale('log')
    ax.set_xlabel('Receiver x (km)')
axs[0].set_ylabel('Amplitude (V/m)')
axs[0].legend()

axs[2].set_title('Convergence')
axs[2].semilogy(chi_all, 'C0o-', label='All cells free')
axs[2].semilogy(chi_target, 'C1s--', label='Only target free')
axs[2].axhline(1, color='k', ls=':', label=r'$\chi=1$')
axs[2].set_xlabel('Iteration')
axs[2].set_ylabel(r'$\chi = \phi_d/N$')
axs[2].legend()

###############################################################################

emg3d.Report(['inversion_ideas', 'simpeg'])
