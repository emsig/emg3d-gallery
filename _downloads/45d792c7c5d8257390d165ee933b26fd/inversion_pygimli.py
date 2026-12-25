r"""
Inversion with pyGIMLi
======================

A small 3D inversion of marine controlled-source electromagnetic (CSEM) data,
using emg3d as forward modeller within the inversion framework of `pyGIMLi
<https://www.pygimli.org>`_. The same example with SimPEG is given in
:ref:`sphx_glr_gallery_inversion_inversion_simpeg.py`.

We run two inversions:

1. **All subsurface cells are free**: 300 cells; a smooth inversion without any
   knowledge of the target.
2. **Only the target is free**: the background and the shape of the target are
   known, and we invert for the resistivity of the target.

The example is made to be small: two sources, 27 receivers, one frequency, and
coarse meshes. The observed data are computed on the same mesh as the data in
the inversion (an "inverse crime"), so the results are better than they would
be for real data.

.. note::

    The functionality of the classes ``Jacobian`` and ``ForwardOperator`` in
    this example, which connect emg3d with pyGIMLi, will eventually land in
    ``emg3d.inversion.pygimli``; see the emg3d pull request `#340
    <https://github.com/emsig/emg3d/pull/340>`_.

"""
import emg3d
import numpy as np
import pygimli as pg
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from scipy.sparse import csr_array, eye_array
# sphinx_gallery_thumbnail_number = 3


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
# To keep the run time low, the tolerances of the solver are loose and the
# computational mesh is coarse. The mesh is large enough, but its cells are too
# coarse for real data: the error of the computed data is larger than the
# noise. It does not matter here, as the observed data have the same error. For
# such small computations it is faster to run them serially (``max_workers=1``)
# than to start new processes.

simulation = emg3d.Simulation(
    survey=survey,
    model=emg3d.Model(grid, res_true, mapping='Resistivity'),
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
        ('Computational mesh', comp_grid, comp_model.property_x)]):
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
# emg3d as a forward operator
# ---------------------------
#
# A forward operator in pyGIMLi needs a ``response``, which returns the
# predicted data, and a Jacobian. The full Jacobian of a 3D problem is
# expensive, but we only need its products with vectors, which emg3d provides
# as ``jvec`` and ``jtvec``. Each of them costs one computation per source and
# frequency. We wrap them in a matrix class with the methods ``mult`` and
# ``transMult``.
#
# - pyGIMLi needs real data: we stack the real and imaginary parts of all data
#   that are not NaN.
# - The data are scaled from V/m to pV/m. This is important: with values as
#   small as 1e-14, pyGIMLi underestimates the data misfit and stops too early.
# - The matrix ``P`` maps the free parameters to the cells of the model; its
#   transpose maps the result of ``jtvec`` back to the parameters. Cells that
#   are not mapped stay fixed.
#
# We invert for the logarithm of the resistivity, which keeps the resistivities
# positive. Here, pyGIMLi takes the logarithm, including the chain rule, so
# emg3d works with resistivities; in the SimPEG example, emg3d does.

scale = 1e12  # V/m => pV/m


class Jacobian(pg.Matrix):
    """Products with the Jacobian, computed with emg3d."""

    def __init__(self, fop):
        super().__init__()
        self.fop = fop

    def rows(self):
        """Number of data (real and imaginary parts)."""
        return 2*int(self.fop.finite.sum())

    def cols(self):
        """Number of free parameters."""
        return self.fop.P.shape[1]

    def mult(self, vector):
        """Jacobian times vector."""
        cells = self.fop.P @ np.asarray(vector)
        jvec = self.fop.simulation.jvec(
            cells.reshape(self.fop.shape, order='F'))
        return self.fop.to_real(jvec)

    def transMult(self, vector):
        """Transposed Jacobian times vector."""
        # `to_complex` divides by scale, but the transpose has to multiply
        data = scale**2*self.fop.to_complex(vector)
        return self.fop.P.T @ self.fop.simulation.jtvec(data).ravel('F')


class ForwardOperator(pg.Modelling):
    """Forward operator of pyGIMLi using emg3d."""

    def __init__(self, simulation, res, P, mesh):
        """emg3d simulation, resistivities (fixed cells), mapping, mesh."""
        super().__init__()
        self.simulation = simulation
        self.shape = res.shape
        self.P = P
        self.fixed = np.where(P.sum(axis=1) > 0, 0, res.ravel('F'))
        self.finite = np.isfinite(simulation.data.observed.data)
        self.current = None

        self.setMesh(mesh)  # Used for the regularization
        self.jac = Jacobian(self)
        self.setJacobian(self.jac)

    def to_real(self, data):
        """Complex data of emg3d (V/m) to a real data vector (pV/m)."""
        return scale*np.r_[data[self.finite].real, data[self.finite].imag]

    def to_complex(self, vector):
        """Real data vector (pV/m) to complex data of emg3d (V/m)."""
        data = np.full(self.finite.shape, np.nan + 0j)
        real, imag = np.split(np.asarray(vector), 2)
        data[self.finite] = (real + 1j*imag)/scale
        return data

    def resistivity(self, model):
        """Return the resistivity of all cells."""
        res = self.fixed + self.P @ np.asarray(model)
        return res.reshape(self.shape, order='F')

    def update(self, model):
        """Compute the fields if the model changed."""
        model = np.array(model)
        if self.current is None or not np.array_equal(model, self.current):
            self.simulation.clean('computed')
            self.simulation.model.property_x = self.resistivity(model)
            _ = self.simulation.misfit  # Computes fields and data weights
            self.current = model

    def response(self, model):
        """Return the predicted data."""
        self.update(model)
        return self.to_real(self.simulation.data.synthetic.data)

    def createJacobian(self, model):
        """Nothing to create, but the fields have to be up to date."""
        self.update(model)


###############################################################################
# The two forward operators only differ in the mapping and in the mesh for the
# regularization. Each gets its own copy of the emg3d simulation, as it is
# modified during the inversion.

# All subsurface cells are free; the water (marker 0) is background
active = subsurface.ravel('F')
mesh = pg.createGrid(x=grid.nodes_x, y=grid.nodes_y, z=grid.nodes_z)
mesh.setCellMarkers(active.astype(int))
fop_all = ForwardOperator(
    simulation=simulation.copy(),
    res=res_start,
    P=csr_array(eye_array(grid.n_cells, format='csc')[:, active]),
    mesh=mesh,
)
fop_all.setRegionProperties(0, background=True)

# One parameter: the resistivity of the target
fop_target = ForwardOperator(
    simulation=simulation.copy(),
    res=res_start,
    P=csr_array(target.ravel('F')[:, None].astype(float)),
    mesh=pg.meshtools.createMesh1D(1),
)

# Observed data and standard deviation as real vectors. The noise of emg3d has
# a fixed amplitude (std) and a random phase; the standard deviation of its
# real and imaginary parts is therefore std/sqrt(2).
d_obs = fop_all.to_real(data)
d_std = scale*np.tile(std[fop_all.finite], 2)/np.sqrt(2)

# Starting models: 1 Ωm
m0_all = np.ones(fop_all.P.shape[1])
m0_target = np.ones(1)

###############################################################################
# Check the Jacobian
# ~~~~~~~~~~~~~~~~~~
#
# For any new forward operator it is worth testing if ``transMult`` is the
# transpose of ``mult``, :math:`w^T(Jv) = v^T(J^Tw)`. Here, the two can differ
# by a few percent, because of the loose tolerance of the solver
# (``tol_gradient=1e-2``); the difference vanishes with a tighter tolerance.

rng = np.random.default_rng(1848)
for name, fop, m0 in [('all', fop_all, m0_all),
                      ('target', fop_target, m0_target)]:
    fop.createJacobian(m0)
    v = rng.normal(size=m0.size)
    w = rng.normal(size=d_obs.size)/d_std
    print(f"{name:6s}: w'(Jv) = {w @ fop.jac.mult(v):9.3f}; "
          f"v'(J'w) = {v @ fop.jac.transMult(w):9.3f}")

###############################################################################
# Inversion
# ---------
#
# pyGIMLi minimizes
#
# .. math::
#
#     \phi(m) = \phi_d(m) + \lambda\,\phi_m(m) ,
#
# where :math:`\phi_d` is the data misfit and :math:`\phi_m` the
# regularization, with a Gauss-Newton scheme and a line search; :math:`\lambda`
# is reduced after each step. Each step is solved approximately, with at most
# ten iterations of the conjugate gradient method. The inversion stops when the
# data are fitted within the noise, :math:`\chi^2 = \phi_d/N \le 1`, when the
# objective function hardly decreases any more, or after 30 iterations.


def invert(fop, m0, stop_at_chi=True, **regularization):
    """Run the inversion; returns the final model and chi^2 per iteration."""
    inversion = pg.Inversion(fop=fop)
    inversion.inv.setMaxCGLSIter(10)
    inversion.setRegularization(**regularization)
    model = inversion.run(
        d_obs,
        absoluteError=d_std,
        startModel=m0,
        isReference=True,  # Starting model is also the reference model
        lam=30,
        lambdaFactor=0.6,
        maxIter=30,
        stopAtChi1=stop_at_chi,
        verbose=False,
    )

    # Print the data misfit
    for i, chi2 in enumerate(inversion.chi2History):
        print(f"Iteration {i:2d}: chi^2 = {chi2:7.2f}")

    return np.array(model), inversion.chi2History


###############################################################################
# All subsurface cells are free
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The regularization is the first derivative (``cType=1``) in all directions,
# which yields a smooth model. In addition, we limit the resistivities to
# 0.5-500 Ωm; pyGIMLi then uses a logarithmic transform with these bounds. The
# limits are prior knowledge, but often available; without them, the inversion
# yields a conductive artefact below the target.

m_all, chi2_all = invert(fop_all, m0_all, cType=1, limits=[0.5, 500])

###############################################################################
# Only the target is free
# ~~~~~~~~~~~~~~~~~~~~~~~
#
# With only one parameter there is nothing to smooth, so we use damping
# (``cType=0``), the closeness to the starting model. The misfit hardly changes
# close to the solution, so stopping at :math:`\chi^2=1` would be too early. We
# therefore run the inversion until the objective function hardly decreases any
# more.

m_target, chi2_target = invert(
    fop_target, m0_target, stop_at_chi=False, cType=0)

print(f"\nTarget resistivity: {m_target[0]:.0f} Ωm (true: 100)")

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
    'All cells free': fop_all.resistivity(m_all),
    'Only target free': fop_target.resistivity(m_target),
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
    ('Starting model', fop_all.response(m0_all), 'C7:'),
    ('All cells free', fop_all.response(m_all), 'C0-'),
    ('Only target free', fop_target.response(m_target), 'C1--'),
]
line = survey.receiver_coordinates()[1] == 0

fig, axs = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True)

for i, ax in enumerate(axs[:2]):
    ax.set_title(f"Source at x = {src_x[i]/1e3:.1f} km")
    ax.errorbar(rec_x/1e3, abs(data[i, line, 0]), yerr=std[i, line, 0],
                fmt='ko', ms=4, label='Observed')
    for name, response, style in responses:
        amplitude = abs(fop_all.to_complex(response)[i, line, 0])
        ax.plot(rec_x/1e3, amplitude, style, label=name)
    ax.set_yscale('log')
    ax.set_xlabel('Receiver x (km)')
axs[0].set_ylabel('Amplitude (V/m)')
axs[0].legend()

axs[2].set_title('Convergence')
axs[2].semilogy(chi2_all, 'C0o-', label='All cells free')
axs[2].semilogy(chi2_target, 'C1s--', label='Only target free')
axs[2].axhline(1, color='k', ls=':', label=r'$\chi^2=1$')
axs[2].set_xlabel('Iteration')
axs[2].set_ylabel(r'$\chi^2 = \phi_d/N$')
axs[2].legend()

###############################################################################

emg3d.Report(['pygimli', 'pgcore'])
