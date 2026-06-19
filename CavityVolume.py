"""
Cavity's volume analysis (with Convex Hull)

Created with the help of ChatGPT
"""

##############
# Define all
##############
print("######################################")
print("### Running Cavity Volume analysis ###")
print("######################################\n\n")
print("Imports, definning Variables and Functions\n\n")


#%%
# Imports

import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from MDAnalysis.transformations import fit_rot_trans
import seaborn as sns


#%%
# Changble variables

# Set system infos
system_name = "LPC"
ligand_sel = "segid LPCA"
system_color = "#0c559f"
base_path = "/path/to/MD/replicas"

#you can use dessolvated trajectories
replicas = {
    "Rep. 1": [f"{base_path}/traj_lpc_nosolv_rep1.dcd"],
    "Rep. 2": [f"{base_path}/traj_lpc_nosolv_rep2.dcd"],
    "Rep. 3": [f"{base_path}/traj_lpc_nosolv_rep3.dcd"]
}

# Reference desolvated PSF
psf_path = f"{base_path}/system_lpc.psf"

# Output directory
out_dir = f"{base_path}/out_analyses/"

# Cavity definition
cavity_resids = "16 17 126 130 133 134 150 153 154 157 207 210 211 214 215 218 219 249 252 253 255 256 257 259 260 262 310 311 314 315 318" #modify for your cavity's residue numbers

# TM helices definition
tm_selection = "segid PROA and backbone and resid 44:64 114:136 149:170 179:201 211:228 240:267 312:330" #modify for your TM helices residue number ranges

# Handle simulation time correctly
timestep_fs = 2 #modify for your time step
dcdfreq = 5000  #modify for your save frenquecy


#%%
# Set variables

# Handle simulation time correctly
frame_dt_ns = timestep_fs * dcdfreq / 1e6   # 0.01 ns per frame
frame_dt_ps = frame_dt_ns * 1000.0          # 10 ps per frame

# Seaborn
sns.set_context("paper")
sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})


# Output names
out_cvolume_time = os.path.join(out_dir, f"CV_cavity_volume_time_{system_name}.png")

out_cvolume_time_csv = os.path.join(out_dir, f"CV_cavity_volume_timeseries_{system_name}.csv")

#%%
# Define functions

# Main function. Use convex hull to calculate the cavity's volume
def compute_cavity_hull_volume(u, cavity, frame_dt_ns, stride=1):
    records = []

    for ts in u.trajectory[::stride]:
        coords = cavity.positions.copy()

        # ConvexHull in 3D needs at least 4 non-coplanar points
        if coords.shape[0] < 4:
            vol = np.nan
        else:
            try:
                hull = ConvexHull(coords)
                vol = hull.volume   # Angstrom^3
            except Exception:
                vol = np.nan

        records.append({
            "frame": ts.frame,
            "time_ns": ts.frame * frame_dt_ns,
            "cavity_volume_A3": vol
        })

    return pd.DataFrame(records)

# Smoothing. Raw frame-by-frame values can be noisy
def add_smoothing(df, window=5):
    df = df.copy()
    df["cavity_volume_smooth_A3"] = (
        df["cavity_volume_A3"]
        .rolling(window=window, center=True, min_periods=1)
        .mean()
    )
    return df

# Align trajectory not in memory, not saving .dcd file
def apply_alignment_transform(u, ref_u, align_sel):
    """
    Apply on-the-fly alignment to the trajectory.

    This removes global rotation/translation during analysis
    without writing an aligned DCD to disk.
    """

    mobile_atoms = u.select_atoms(align_sel)
    ref_atoms = ref_u.select_atoms(align_sel)

    if mobile_atoms.n_atoms == 0:
        raise ValueError(f"Mobile alignment selection is empty: {align_sel}")
    if ref_atoms.n_atoms == 0:
        raise ValueError(f"Reference alignment selection is empty: {align_sel}")
    if mobile_atoms.n_atoms != ref_atoms.n_atoms:
        raise ValueError(
            f"Alignment atom mismatch: mobile={mobile_atoms.n_atoms}, "
            f"reference={ref_atoms.n_atoms}"
        )

    transform = fit_rot_trans(
        mobile_atoms,
        ref_atoms,
        weights=None
    )

    u.trajectory.add_transformations(transform)

    return u

def lighten_color(hex_color, factor=0.5):
    """
    Return a lightened version of a hex color.
    factor=0.0 returns the original color, factor=1.0 returns white.
    Used to generate per-replica line colors from the system base color.
    """
    hex_color = hex_color.lstrip("#")
    r, g, b = [int(hex_color[i:i+2], 16) for i in (0, 2, 4)]
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"

#%%
# Define Plotting Functions

def plot_cavity_volume(replica_dfs, mean_df, system_color, system_name, lighten_factors=(0.55, 0.40, 0.25)):
    """
    Plot cavity volume for all replicas, plus the mean ± std across replicas.

    Parameters
    ----------
    replica_dfs   : dict  {rep_name: DataFrame}  — one df per replica (smoothed)
    mean_df       : DataFrame with columns time_ns, mean_volume, std_volume
    system_color  : str   hex color for the mean line and std band
    system_name   : str   used in the plot title
    lighten_factors: tuple  how much to lighten the color for each replica line
    """
    sns.set_context("paper")

    fig, ax = plt.subplots(figsize=(10, 5))

    # Plot each replica with a lightened shade of system_color
    for (rep_name, df), factor in zip(replica_dfs.items(), lighten_factors):
        rep_color = lighten_color(system_color, factor=factor)
        sns.lineplot(
            data=df,
            x="time_ns",
            y="cavity_volume_smooth_A3",
            color=rep_color,
            linewidth=1.0,
            alpha=0.85,
            label=rep_name,
            ax=ax
        )

    # Plot mean line
    sns.lineplot(
        data=mean_df,
        x="time_ns",
        y="mean_volume",
        color=system_color,
        linewidth=2.0,
        label="Mean",
        ax=ax
    )

    # Plot std deviation band around the mean
    ax.fill_between(
        mean_df["time_ns"],
        mean_df["mean_volume"] - mean_df["std_volume"],
        mean_df["mean_volume"] + mean_df["std_volume"],
        color="#949494",
        alpha=0.50,
        label="Media ± SD",
        zorder=1
    )

    ax.set_xlabel("Tempo (ns)")
    ax.set_ylabel(r"Volume da cavidade ($\AA^3$)")
    ax.set_title(f"Volume da cavidade ao longo do tempo — {system_name}")
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(out_cvolume_time, dpi=300, bbox_inches="tight")
    plt.close()


##############
# Run the script
##############
#%%
# Run all replicas

print("Starting Replicas Analyses\n")

replica_dfs = {}  # Stores the smoothed DataFrame for each replica

for rep_name, dcd_path in replicas.items():
    print(f"=== Processing {rep_name} ===")

    # Load a fresh Universe for each replica (all replicas share the same PSF)
    u = mda.Universe(psf_path, dcd_path)

    # Build the reference Universe from the first frame of this replica
    ref = u.copy()

    # Select cavity atoms for this Universe
    cavity = u.select_atoms(
        f"segid PROA and resid {cavity_resids} "
        f"and not name H* and not backbone and not name OXT"
    )

    # Apply on-the-fly alignment to TM helices (no DCD written to disk)
    u = apply_alignment_transform(u, ref, tm_selection)

    # Compute convex hull volume per frame
    df = compute_cavity_hull_volume(
        u=u,
        cavity=cavity,
        frame_dt_ns=frame_dt_ns,
    )

    # Smooth the raw timeseries
    df = add_smoothing(df, window=7)

    replica_dfs[rep_name] = df
    print(f"    {rep_name} done — {len(df)} frames analysed\n")

print("\nFinished Replicas Analyses\n\n")


# Compute mean and std across replicas

print("Computing mean ± std across replicas\n")

# Align all replicas on a common time axis using the shortest trajectory
min_frames = min(len(df) for df in replica_dfs.values())

# Stack the smoothed volumes: shape (n_replicas, min_frames)
volume_matrix = np.stack(
    [df["cavity_volume_smooth_A3"].values[:min_frames] for df in replica_dfs.values()],
    axis=0
)

mean_df = pd.DataFrame({
    "time_ns":     list(replica_dfs.values())[0]["time_ns"].values[:min_frames],
    "mean_volume": np.nanmean(volume_matrix, axis=0),
    "std_volume":  np.nanstd(volume_matrix, axis=0),
})

# Save CSVs

# Save each replica
for rep_name, df in replica_dfs.items():
    rep_csv = os.path.join(out_dir, f"CV_cavity_volume_timeseries_{system_name}_{rep_name}.csv")
    df.to_csv(rep_csv, index=False)

# Save mean ± std
mean_df.to_csv(out_cvolume_time_csv, index=False)

print("Finished computing mean ± std across replicas\n")

#%%
#Plot the Graphs

print("Plotting\n\n")

plot_cavity_volume(replica_dfs, mean_df, system_color, system_name)

print(f"\nDone with Cavity Volume — {system_name}")
print(f"Outputs saved at {out_dir} as \"CV_[...]\"")
