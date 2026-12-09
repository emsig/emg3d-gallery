r"""
4. Adjoint-state vs. FD gradient
================================

The **gradient of the misfit function**, as implemented in `emg3d`, uses the
adjoint-state method following [PlMu08]_ (see
:attr:`emg3d.simulations.Simulation.gradient`). The method has the advantage
that it is very fast. However, it can be tricky to implement and it is always
good to verify the implementation against another method.

We compare in this example the adjoint-state gradient to a simple forward
finite-difference gradient. (See :ref:`sphx_glr_gallery_tutorials_gradient.py`
for more details regarding the adjoint-state gradient.)

"""
import emg3d
import operator
import itertools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LogNorm, SymLogNorm
# sphinx_gallery_thumbnail_number = 2


###############################################################################
# 1. Create a survey and a simple model
# -------------------------------------
#
# Create a simple block model and a survey for the comparison.
#
# Survey
# ''''''
# The survey consists of one source, one receiver, both electric, x-directed
# point-dipoles, where the receiver is on the seafloor and the source 50 m
# above. Offset is 3.2 km, and acquisition frequency is 1 Hz.

survey = emg3d.surveys.Survey(
    name='Gradient Test-Survey',
    sources=emg3d.TxElectricDipole((-1600, 0, -1950, 0, 0)),
    receivers=emg3d.RxElectricPoint((1600, 0, -2000, 0, 0)),
    frequencies=1.0,
    noise_floor=1e-15,
    relative_error=0.05,
)

###############################################################################
# Model
# '''''
#
# As `emg3d` internally computes with conductivities we use conductivities to
# compare the gradient in its purest implementation. Note that if we define our
# model in terms of resistivities or :math:`\log_{\{e;10\}}(\{\sigma;\rho\})`,
# the gradient would look differently.

# Create a simple block model.
hx = np.array([1000, 1500, 1000, 1500, 1000])
hy = np.array([1000, 1500, 1000, 1500, 1000])
hz = np.array([1800., 200., 200., 200., 300., 300., 2000.,  500.])
model_grid = emg3d.TensorMesh(
        [hx, hy, hz], origin=np.array([-3000, -3000, -5000]))

# Initiate model with conductivities of 1 S/m.
model = emg3d.Model(
        model_grid, np.ones(model_grid.n_cells), mapping='Conductivity')
model.property_x[:, :, -1] = 1e-8  # Add air layer.
model.property_x[:, :, -2] = 3.33  # Add seawater layer.
model_bg = model.copy()  # Make a copy for the background model.

# Add three blocks.
model.property_x[1, 1:3, 1:3] = 0.02
model.property_x[3, 2:4, 2:4] = 0.01
model.property_x[2, 1:4, 4] = 0.005

###############################################################################
# QC
# ''

model_grid.plot_3d_slicer(model.property_x.ravel('F'), zslice=-2900,
                          pcolor_opts={'norm': LogNorm(vmin=0.002, vmax=3.5)})

plt.suptitle('Conductivity (S/m)')
axs = plt.gcf().get_children()
rec_coords = survey.receiver_coordinates()
src_coords = survey.source_coordinates()
axs[1].plot(rec_coords[0], rec_coords[1], 'bv')
axs[2].plot(rec_coords[0], rec_coords[2], 'bv')
axs[3].plot(rec_coords[2], rec_coords[1], 'bv')
axs[1].plot(src_coords[0], src_coords[1], 'r*')
axs[2].plot(src_coords[0], src_coords[2], 'r*')
axs[3].plot(src_coords[2], src_coords[1], 'r*')


###############################################################################
# Generate synthetic data
# -----------------------

# Gridding options.
gridding_opts = {
    'frequency': survey.frequencies['f-1'],
    'properties': [3.33, 1, 1, 3.33],
    'center': (0, 0, -2000),
    'min_width_limits': 100,
    'domain': ([-2000, 2000], [-2000, 2000], [-3200, -2000]),
    'mapping': model.map,
    'center_on_edge': True,
}

data_grid = emg3d.construct_mesh(**gridding_opts)

# To run in parallel as a script, use an `if __name__ == "__main__":` guard.
# Define a simulation for the data.
simulation_data = emg3d.simulations.Simulation(
    name='Data for Gradient Test',
    survey=survey,
    model=model.interpolate_to_grid(data_grid),
    gridding='same',  # Same grid as for input model.
    max_workers=4,
)

# Simulate the data and store them as observed.
simulation_data.compute(observed=True)

# Let's print the survey to check that the observed data are now set.
survey

###############################################################################
# Adjoint-state gradient
# ----------------------
#
# For the actual comparison we use a very coarse mesh. The reason is that we
# have to compute an extra forward model for each cell for the forward
# finite-difference approximation, so we try to keep that number low (even
# though we only do a cross-section, not the entire cube).
#
# Our computational grid has only 16,384 cells, which should be fast enough to
# compute the FD gradient of a cross-section in a few minutes. A
# cross-section along the survey-line has :math:`32 \times 11 = 352` cells, so
# we need to compute an extra 352 forward models. (There are 16 cells in z, but
# only 11 below the seafloor.)

# Computational grid (min_width 200 instead of 100).
comp_grid_opts = {**gridding_opts, 'min_width_limits': 200}
comp_grid = emg3d.construct_mesh(**comp_grid_opts)

# Interpolate the background model onto the computational grid.
comp_model = model_bg.interpolate_to_grid(comp_grid)

# AS gradient simulation.
simulation_as = emg3d.simulations.Simulation(
    name='AS Gradient Test',
    survey=survey,
    model=comp_model,
    gridding='same',  # Same grid as for input model.
    max_workers=4,    # For parallel workers, adjust if you have more.
    receiver_interpolation='linear',  # For proper adjoint-state gradient
)

simulation_as

###############################################################################

# Get the misfit and the gradient of the misfit.
data_misfit = simulation_as.misfit
as_grad = simulation_as.gradient

# Set water and air gradient to NaN for the plots.
as_grad[:, :, comp_grid.cell_centers_z > -2000] = np.nan


###############################################################################
# Finite-Difference gradient
# --------------------------
#
# To test if the adjoint-state gradient indeed returns the gradient we can
# compare it to a one-sided finite-difference approximated gradient as given by
#
# .. math::
#         \left(\nabla_p J \left(\textbf{p}\right)\right)_{FD} =
#         \frac{J(\textbf{p}+\epsilon) - J(\textbf{p})}{\epsilon} \ .
#
# Define a fct to create a FD simulation for one cell
# '''''''''''''''''''''''''''''''''''''''''''''''''''

# Define epsilon (some small conductivity value, S/m).
epsilon = 0.0001

# Define the cross-section.
iy = comp_grid.shape_cells[1]//2


def fd_simulation(ixiz):
    """Create a simulation with epsilon added to one cell."""

    # Copy the computational model.
    fd_model = comp_model.copy()

    # Add conductivity-epsilon to this (ix, iy, iz) cell.
    fd_model.property_x[ixiz[0], iy, ixiz[1]] += epsilon

    # Create a new simulation with this model
    return emg3d.simulations.Simulation(
        name='FD Gradient Test',
        survey=survey, model=fd_model, gridding='same',
        max_workers=1, solver_opts={'verb': 1},
        receiver_interpolation='linear',  # For proper adjoint-state gradient
        tqdm_opts=False,  # Switch-off progress bar in this case
    )


###############################################################################
# Loop over all required cells
# ''''''''''''''''''''''''''''
#
# We create one simulation per cell, and compute their misfits in parallel.
# The function that runs in parallel is ``operator.attrgetter('misfit')``,
# which returns ``simulation.misfit``. It is not defined in this example, but
# in the standard library, so the worker processes can find it with any start
# method (``'fork'``, ``'forkserver'``, or ``'spawn'``), also if you run this
# example in a Jupyter notebook. (A function defined here, in the example, is
# not found by the worker processes if they are started with ``'spawn'``, the
# default on macOS and Windows, or with ``'forkserver'``, the default on Linux
# with Python 3.14+.)

# Initiate FD gradient.
fd_grad = np.zeros_like(as_grad)

# Get all ix-iz combinations (without air/water).
ixiz = list(itertools.product(
    range(comp_grid.shape_cells[0]),
    range(len(comp_grid.cell_centers_z[comp_grid.cell_centers_z < -2000])))
)

# Compute the misfits in parallel.
fd_misfit = emg3d._multiprocessing.process_map(
        operator.attrgetter('misfit'),
        [fd_simulation(i) for i in ixiz],
        max_workers=4,  # Adjust max worker here!
)

# Collect result
for i, (ix, iz) in enumerate(ixiz):
    fd_grad[ix, iy, iz] = (fd_misfit[i] - data_misfit)/epsilon


###############################################################################
# Compare the two gradients
# '''''''''''''''''''''''''

# Compute NRMSD between AS and FD (%).
nrmsd = 200*abs(as_grad-fd_grad)/(abs(as_grad)+abs(fd_grad))
nrmsd[fd_grad == 0] = np.nan

# Compute sign.
tiny = np.finfo(float).tiny  # Avoid division by zero.
diff_sign = np.sign(as_grad/np.where(abs(fd_grad) < tiny, tiny, fd_grad))


def plot_diff(ax, diff):
    """Helper routine to show cells of big NRMSD or different sign."""

    for ix in range(comp_grid.h[0].size):
        for iz in range(comp_grid.h[2].size):

            if diff_sign[ix, iy, iz] < 0:
                ax.add_patch(
                        Rectangle(
                            (comp_grid.nodes_x[ix], comp_grid.nodes_z[iz]),
                            comp_grid.h[0][ix], comp_grid.h[2][iz], fill=False,
                            color='k', lw=1))

            if nrmsd[ix, iy, iz] >= diff:
                ax.add_patch(
                        Rectangle(
                            (comp_grid.nodes_x[ix], comp_grid.nodes_z[iz]),
                            comp_grid.h[0][ix], comp_grid.h[2][iz], fill=False,
                            color='m', linestyle='--', lw=0.5))


def set_axis(axs, i):
    """Helper routine to adjust subplots."""

    # Show source and receiver.
    axs[i].plot(rec_coords[0], rec_coords[2], 'bv')
    axs[i].plot(src_coords[0], src_coords[2], 'r*')

    # x-label.
    axs[i].set_xlabel('Easting')

    # y-label depending on column.
    if i == 0:
        axs[i].set_ylabel('Depth')
    else:
        axs[i].set_ylabel('')
        axs[i].axes.yaxis.set_ticklabels([])

    # Set limits.
    axs[i].set_xlim(-3000, 3000)
    axs[i].set_ylim(-4000, -1900)


# Plotting options.
vmin, vmax = 1e-2, 1e1
pcolor_opts = {'cmap': 'RdBu_r',
               'norm': SymLogNorm(linthresh=vmin, base=10,
                                  vmin=-vmax, vmax=vmax)}

fig, axs = plt.subplots(
        figsize=(9, 6), nrows=1, ncols=2, constrained_layout=True)

# Adjoint-State Gradient
f0 = comp_grid.plot_slice(as_grad, normal='Y', ind=iy, ax=axs[0],
                          pcolor_opts=pcolor_opts)
axs[0].set_title("Adjoint-State Gradient")
set_axis(axs, 0)
plot_diff(axs[0], 1)

# Finite-Difference Gradient
f1 = comp_grid.plot_slice(fd_grad, normal='Y', ind=iy, ax=axs[1],
                          pcolor_opts=pcolor_opts)
axs[1].set_title("Finite-Difference Gradient")
set_axis(axs, 1)
plot_diff(axs[1], 1)

fig.colorbar(f0[0], ax=axs, orientation='horizontal', fraction=0.05)

###############################################################################
#
# Visually the two gradients are almost identical. This is amazing, given that
# the adjoint-state gradient requires one (1) extra forward computation for the
# entire cube, whereas the finite-difference gradient requires one extra
# forward computation for each cell, for this cross-section 352 (!).
#
# There are differences, and they are highlighted:
#
#   - Cells surrounded by a dashed, magenta line: NRMSD is bigger than 1 %.
#   - Cells surrounded by a black line: The two gradients have different signs.
#
# These differences only happen where the amplitude of the gradient is very
# small, and it therefore blows the NRMSD numerically up (inherit problem of
# the relative error when the signal approaches zero).

emg3d.Report()
