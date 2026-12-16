"""
Recovering a low-rank tensor with sparse outliers
=================================================

Use :func:`tensorly.decomposition.robust_pca` to separate a low-rank signal
from sparse corruption. The outliers are generated directly with NumPy;
the example needs no external data or noise helper.
"""

import matplotlib.pyplot as plt
import numpy as np

import tensorly as tl
from tensorly.decomposition import robust_pca

###############################################################################
# Synthesize observations
# -----------------------
# An outer product of three vectors gives a rank-one tensor. Add spikes
# at about 5% of its entries, sampled without replacement.

clean = np.einsum(
    "i,j,k->ijk",
    np.linspace(0.7, 1.2, 8),
    np.sin(np.linspace(0, 2 * np.pi, 12)),
    np.cos(np.linspace(0, 2 * np.pi, 16)),
)
rng = np.random.default_rng(0)
corruption = np.zeros_like(clean)
indices = rng.choice(clean.size, size=int(0.05 * clean.size), replace=False)
corruption.flat[indices] = rng.choice([-6.0, 6.0], size=indices.size)
observed = clean + corruption

###############################################################################
# Recover the low-rank signal
# ---------------------------
# The parameter ``reg_E`` penalizes the sparse component. The value below
# is suitable for this synthetic example. Since we know the clean signal,
# we can compare the relative error before and after recovery.

low_rank, sparse_error = robust_pca(
    tl.tensor(observed),
    reg_E=0.4,
    n_iter_max=160,
    learning_rate=1.2,
    verbose=0,
)
low_rank = tl.to_numpy(low_rank)
sparse_error = tl.to_numpy(sparse_error)

signal_norm = np.linalg.norm(clean)
before = np.linalg.norm(observed - clean) / signal_norm
print(f"Relative error before recovery: {before:.2e}")
after = np.linalg.norm(low_rank - clean) / signal_norm
print(f"Relative error after recovery: {after:.2e}")

###############################################################################
# Inspect one slice
# -----------------
# Use the same color limits for the observed and recovered signal so that
# their patterns can be compared. Values outside those limits are clipped.
# The sparse component has its own scale to show the magnitude of the spikes.

frame = 0
signal_limit = np.abs(clean[frame]).max()
sparse_limit = np.abs(sparse_error[frame]).max()

fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
for ax, values, title in zip(
    axes[:2], [observed, low_rank], ["Observed", "Recovered signal"]
):
    signal_image = ax.imshow(
        values[frame], cmap="RdBu_r", vmin=-signal_limit, vmax=signal_limit
    )
    ax.set_title(title)
fig.colorbar(signal_image, ax=axes[:2], label="Signal value", extend="both")

error_image = axes[2].imshow(
    sparse_error[frame], cmap="RdBu_r", vmin=-sparse_limit, vmax=sparse_limit
)
axes[2].set_title("Estimated sparse error")
fig.colorbar(error_image, ax=axes[2], label="Error value")

for ax in axes:
    ax.set_axis_off()
plt.show()
