"""
Membrane density along z (mass density profiles)
- All lipids contribute to membrane centering + tails/core density
- Phospholipid P atoms define midplane + leaflet split + headgroup peaks
- Leaflet-resolved density
- Peak-to-peak thickness (from headgroup peaks)
- Hydrophobic core width (from tail density half-max)
- Apo vs bound statistics (Welch t-test + Mann–Whitney + Cohen's d)
- Seaborn static plots + Plotly interactive HTML


conda activate mdanalyses
"""


##############
# Define all
##############
print("######################################")
print("###Running Membrane Density analysis###")
print("######################################\n\n")
print("Imports, definning Variables and Functions\n\n")

#%%
# Imports

import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.transformations import center_in_box
from scipy.stats import ttest_ind, mannwhitneyu
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from scipy.signal import find_peaks, savgol_filter


#%% 
# Set changable variables

# Set system infos
system_name = "APO"
system_color = "#f06510"
path_dcd = "/media/clara/HD_clara_4T/dinamica/apo_system/production_analyses"

# Reference PSF
psf_path = f"{path_dcd}/system_wi.psf"

replicas = {
        "Rep.1 ": [f"{path_dcd}/prod_apo_rep1_1-400ns.dcd"],
        "Rep. 2": [
            f"{path_dcd}/prod_apo_rep2_1.dcd",
            f"{path_dcd}/prod_apo_rep2_2.dcd",
            f"{path_dcd}/prod_apo_rep2_3.dcd",
            f"{path_dcd}/prod_apo_rep2_4.dcd",
            ],
        "Rep. 3": [f"{path_dcd}/prod_apo_rep3_1-400ns.dcd"],
    }

# Output directory
out_dir = f"{path_dcd}/out_analyses/"


#%%
# Set variables


## Define lipid groups + selections

# All membrane components (ALL contribute to membrane density + tails/core density + centering)
all_lipids = ["CHL1","SLPI","DSM","ERG","POPC","PLPS","DOPE","PSPG","CER2", "POGL"]

# Phospholipids only (used ONLY to define midplane + leaflet split + headgroup peaks via P atoms)
phospholipids = ["POPC","PLPS","DOPE","PSPG","SLPI"]

all_lipids_sel = f"resname {' '.join(all_lipids)}"
phosP_sel      = f"resname {' '.join(phospholipids)} and name P"

# Negatively charged phospholipids (anionic)
charged_phosP_sel  = "resname PLPS PSPG and name P"
# Neutral phospholipids
neutral_phosP_sel  = "resname POPC DOPE SLPI and name P"

# Tail/core density from ALL lipids (hydrocarbon atoms)
tails_sel      = all_lipids_sel + " and (name C* H*)"

# Other than lipids
water_sel      = f"resname TIP3"
protein_sel    = "protein"

# Sterols, ceramide, DSM and diaylglycerol
sterol_cer_head_sel = "resname CER2 CHL1 ERG and name O3"
dsm_head_sel = "resname DSM and name P"
pogl_head_sel = "resname POGL and name O11" # glycerol oxigens

## Density settings

# Set boxes size
Lz_apo = 81 - (-49)      # 130
Lz_bound = 69 - (-50)    # 119
Lz_common = min(Lz_apo, Lz_bound)
zmin_A, zmax_A = -0.45 * Lz_common, 0.45 * Lz_common # ~±53.5 Å for your system
#apo and bound box limits -- apo z: from -49 to 81 → Lz = 130 Å ; bound z: from -50 to 69 → Lz = 119 Å
#use the smaller box to define a shared safe window for both systems
#half boxes -- apo: 130 / 2 = 65 Å ; bound: 119 / 2 = 59.5 Å
#Using the same safety factor: 0.45×119=53.55 A˚ -> so zmin/max = 53.5
# ^ *0.45 ao invez de *0.5: ±0.5·Lz puts you exactly at the periodic boundaries. 0.45·Lz is a buffer: you stay ~10% away from the boundary

nbins = 180 # Δz ≈ 0.59 Å
stride = 1
n_boot = 5000

label_map = {
    "rho_total":            "Total",
    "rho_water":            "Água",
    "rho_protein":          "Proteína",
    "rho_headP":            "Cabeça Fosfatos",
    "rho_head_sterol_cer":  "Cabeça Esteróis/Ceramida",
    "rho_head_dsm":         "Cabeça DSM",
    "rho_tailCH":           "Cauda Colesterol",
    "rho_headP_charged":  "Cabeça Fosfatos aniônicos (PLPS/PSPG)",
    "rho_headP_neutral":  "Cabeça Fosfatos neutros (POPC/DOPE/SLPI)",
    "rho_head_pogl":      "Cabeça POGL",
}

label_map_leaflet = {
    "rho_headP_upper":            "Cabeça Fosfatos superior",
    "rho_headP_lower":            "Cabeça Fosfatos inferior",
    "rho_head_sterol_cer_upper":  "Cabeça Esteróis/Ceramida superior",
    "rho_head_sterol_cer_lower":  "Cabeça Esteróis/Ceramida inferior",
    "rho_head_dsm_upper":         "Cabeça DSM superior",
    "rho_head_dsm_lower":         "Cabeça DSM inferior",
    "rho_tailCH_upper":           "Cauda Colesterol superior",
    "rho_tailCH_lower":           "Cauda Colesterol inferior",
    "rho_headP_charged_upper":  "Fosfatos aniônicos superior",
    "rho_headP_charged_lower":  "Fosfatos aniônicos inferior",
    "rho_headP_neutral_upper":  "Fosfatos neutros superior",
    "rho_headP_neutral_lower":  "Fosfatos neutros inferior",
    "rho_head_pogl_upper":      "Cabeça POGL superior",
    "rho_head_pogl_lower":      "Cabeça POGL inferior",
}

main_components_compare = [
    "rho_headP",
    "rho_headP_charged",
    "rho_headP_neutral",
    "rho_head_pogl",
    "rho_tailCH",
    "rho_water",
    "rho_protein",
]

leaflet_components_compare = [
    "rho_headP_upper",
    "rho_headP_lower",
    "rho_headP_charged_upper",
    "rho_headP_charged_lower",
    "rho_headP_neutral_upper",
    "rho_headP_neutral_lower",
    "rho_head_sterol_cer_upper",
    "rho_head_sterol_cer_lower",
    "rho_head_dsm_upper",
    "rho_head_dsm_lower",
    "rho_head_pogl_upper",
    "rho_head_pogl_lower",
    "rho_tailCH_upper",
    "rho_tailCH_lower",
]



# Seaborn
sns.set_context("paper")
sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})


# Out names
out_density_profiles_csv = os.path.join(out_dir, f"MD_density_profiles_{system_name}.csv")
out_perframe_metrics_csv = os.path.join(out_dir, f"MD_per_frame_metrics_{system_name}.csv")
out_summary_density_metrics_csv = os.path.join(out_dir, f"MD_summary_density_metrics_{system_name}.csv")

out_density_main_current = os.path.join(out_dir, f"MD_density_main_{system_name}.png")
out_density_leafs_current = os.path.join(out_dir, f"MD_density_leaflets_{system_name}.png")

out_density_main_current_html = os.path.join(out_dir, f"MD_density_main_{system_name}.html")
out_density_leafs_current_html = os.path.join(out_dir, f"MD_density_leaflets_{system_name}.html")

out_metric_current_png_template = os.path.join(out_dir, f"MD_metric_{{metric}}_{system_name}.png")
out_metric_current_html_template = os.path.join(out_dir, f"MD_metric_{{metric}}_{system_name}.html")

out_density_main_apovsbound = os.path.join(out_dir, f"MD_density_main_apovsbound_{system_name}.png")
out_density_leafs_apovsbound = os.path.join(out_dir, f"MD_density_leaflets_apovsbound_{system_name}.png")


#%%
# Define functions

def robust_headgroup_peaks(z, rho_head, smooth_window=11, polyorder=3, prominence=0.002):
    z = np.asarray(z)
    y = np.asarray(rho_head)

    if smooth_window >= len(y):
        smooth_window = len(y) - 1 if len(y) % 2 == 0 else len(y)
    if smooth_window % 2 == 0:
        smooth_window += 1

    y_smooth = savgol_filter(y, window_length=smooth_window, polyorder=polyorder)

    neg_mask = z < 0
    pos_mask = z > 0
    zneg, yneg = z[neg_mask], y_smooth[neg_mask]
    zpos, ypos = z[pos_mask], y_smooth[pos_mask]

    peaks_neg, props_neg = find_peaks(yneg, prominence=prominence)
    peaks_pos, props_pos = find_peaks(ypos, prominence=prominence)

    if len(peaks_neg) == 0 or len(peaks_pos) == 0:
        return np.nan, (np.nan, np.nan), y_smooth

    i_neg = peaks_neg[np.argmax(props_neg["prominences"])]
    i_pos = peaks_pos[np.argmax(props_pos["prominences"])]

    zneg_peak = zneg[i_neg]
    zpos_peak = zpos[i_pos]
    return zpos_peak - zneg_peak, (zneg_peak, zpos_peak), y_smooth


def halfmax_core_width(z_centers, rho_tail):
    """Core width from tail density: width where rho_tail >= 0.5*max(rho_tail)."""
    z = np.asarray(z_centers)
    y = np.asarray(rho_tail)

    if not np.isfinite(y).any() or np.nanmax(y) <= 0:
        return np.nan, (np.nan, np.nan)

    hm = 0.5 * np.nanmax(y)
    mask = np.isfinite(y) & (y >= hm)
    if not np.any(mask):
        return np.nan, (np.nan, np.nan)

    zL = z[mask][0]
    zR = z[mask][-1]
    return (zR - zL), (zL, zR)


def cohens_d(x, y):
    x = np.asarray(x); y = np.asarray(y)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan
    vx = np.var(x, ddof=1)
    vy = np.var(y, ddof=1)
    sp = np.sqrt(((len(x)-1)*vx + (len(y)-1)*vy) / (len(x) + len(y) - 2))
    return np.nan if sp == 0 else (np.mean(x) - np.mean(y)) / sp

def hedges_g(x, y):
    d = cohens_d(x, y)

    x = np.asarray(x)
    y = np.asarray(y)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    n = len(x) + len(y)

    if n <= 3 or not np.isfinite(d):
        return np.nan

    correction = 1 - (3 / (4 * n - 9))
    return d * correction


def water_density_at_center(z, rho_water, center_width_A=2.0):
    z = np.asarray(z)
    y = np.asarray(rho_water)
    mask = np.abs(z) <= center_width_A
    return np.mean(y[mask]) if np.any(mask) else np.nan


def water_tail_overlap(z, rho_water, rho_tail):
    z = np.asarray(z)
    return np.trapz(np.minimum(rho_water, rho_tail), z)


def water_in_core(z, rho_water, core_left_A, core_right_A):
    z = np.asarray(z)
    mask = (z >= core_left_A) & (z <= core_right_A)
    return np.trapz(rho_water[mask], z[mask]) if np.any(mask) else np.nan

# Define main function
def run_membrane_density_z(
        u, system_label, replica_label, 
        all_lipids_sel, phosP_sel, tails_sel, sterol_cer_head_sel, dsm_head_sel, pogl_head_sel,
        charged_phosP_sel, neutral_phosP_sel, 
        water_sel, protein_sel,
        nbins, zmin_A, zmax_A,
        stride, verbose=True,
        ):

    membrane = u.select_atoms(all_lipids_sel)
    phosP    = u.select_atoms(phosP_sel)
    tails    = u.select_atoms(tails_sel)
    sterol_cer_head = u.select_atoms(sterol_cer_head_sel)
    dsm_head = u.select_atoms(dsm_head_sel)
    charged_phosP = u.select_atoms(charged_phosP_sel) if charged_phosP_sel else None
    neutral_phosP = u.select_atoms(neutral_phosP_sel) if neutral_phosP_sel else None
    pogl_head     = u.select_atoms(pogl_head_sel)     if pogl_head_sel     else None

    water    = u.select_atoms(water_sel)
    protein  = u.select_atoms(protein_sel)
    all_atoms = u.select_atoms("all")

    if membrane.n_atoms == 0:
        raise ValueError(f"[{system_label} {replica_label}] membrane selection empty: {all_lipids_sel}")
    if phosP.n_atoms == 0:
        raise ValueError(f"[{system_label} {replica_label}] phospholipid P selection empty: {phosP_sel}")
    if tails.n_atoms == 0:
        raise ValueError(f"[{system_label} {replica_label}] tails selection empty: {tails_sel}")

    # Center on ALL lipids (center and align the bilayer)
    u.trajectory.add_transformations(center_in_box(membrane, center="mass"))

    bins = np.linspace(zmin_A, zmax_A, nbins)
    z_centers = 0.5 * (bins[:-1] + bins[1:])
    dz = bins[1] - bins[0]

    dens = {
        "rho_total": np.zeros(nbins - 1),
        "rho_water": np.zeros(nbins - 1),
        "rho_protein": np.zeros(nbins - 1),

        "rho_headP": np.zeros(nbins - 1),     # phospho P only
        "rho_tailCH": np.zeros(nbins - 1),    # all lipids C/H

        "rho_head_sterol_cer": np.zeros(nbins - 1),
        "rho_head_dsm": np.zeros(nbins - 1),
        "rho_head_pogl":            np.zeros(nbins - 1),

        "rho_headP_upper": np.zeros(nbins - 1),
        "rho_headP_lower": np.zeros(nbins - 1),
        "rho_tailCH_upper": np.zeros(nbins - 1),
        "rho_tailCH_lower": np.zeros(nbins - 1),

        "rho_head_sterol_cer_upper": np.zeros(nbins - 1),
        "rho_head_sterol_cer_lower": np.zeros(nbins - 1),
        "rho_head_dsm_upper": np.zeros(nbins - 1),
        "rho_head_dsm_lower": np.zeros(nbins - 1),
        "rho_head_pogl_upper":      np.zeros(nbins - 1),
        "rho_head_pogl_lower":      np.zeros(nbins - 1),

        # Fosfatos carregados vs neutros (global + por folheto)
        "rho_headP_charged":        np.zeros(nbins - 1),
        "rho_headP_neutral":        np.zeros(nbins - 1),
        "rho_headP_charged_upper":  np.zeros(nbins - 1),
        "rho_headP_charged_lower":  np.zeros(nbins - 1),
        "rho_headP_neutral_upper":  np.zeros(nbins - 1),
        "rho_headP_neutral_lower":  np.zeros(nbins - 1),
    }

    # Precompute per-atom arrays used every frame
    phosP_m = phosP.masses
    tails_m = tails.masses
    sterol_cer_head_m = sterol_cer_head.masses if sterol_cer_head.n_atoms else None
    dsm_head_m = dsm_head.masses if dsm_head.n_atoms else None
    water_m = water.masses if water.n_atoms else None
    prot_m  = protein.masses if protein.n_atoms else None
    all_m   = all_atoms.masses
    charged_phosP_m      = charged_phosP.masses if (charged_phosP and charged_phosP.n_atoms) else None
    neutral_phosP_m      = neutral_phosP.masses if (neutral_phosP and neutral_phosP.n_atoms) else None
    pogl_head_m      = pogl_head.masses if (pogl_head and pogl_head.n_atoms) else None

    phosP_resids = phosP.resids
    tails_resids = tails.resids
    sterol_cer_head_resids = sterol_cer_head.resids if sterol_cer_head.n_atoms else np.array([], dtype=int)
    dsm_head_resids = dsm_head.resids if dsm_head.n_atoms else np.array([], dtype=int)
    charged_phosP_resids = charged_phosP.resids  if (charged_phosP and charged_phosP.n_atoms) else np.array([], dtype=int)
    neutral_phosP_resids = neutral_phosP.resids  if (neutral_phosP and neutral_phosP.n_atoms) else np.array([], dtype=int)
    pogl_head_resids = pogl_head.resids  if (pogl_head and pogl_head.n_atoms) else np.array([], dtype=int)


    # Precompute residue list for membrane residues (stable ordering)
    mem_resids = membrane.residues.resids  # array of residue IDs in the same order as COM(compound='residues')

    thickness_frames = []
    corewidth_frames = []
    n_frames = 0

    for ts in u.trajectory[::stride]:
        box_area = ts.dimensions[0] * ts.dimensions[1]
        vol_bin = box_area * dz
        z_shift = ts.dimensions[2] / 2.0

        # Shift coordinates so membrane is centered around z = 0
        zP = phosP.positions[:, 2] - z_shift
        ztail = tails.positions[:, 2] - z_shift
        zall = all_atoms.positions[:, 2] - z_shift

        if water.n_atoms:
            zwat = water.positions[:, 2] - z_shift
        if protein.n_atoms:
            zprot = protein.positions[:, 2] - z_shift

        if sterol_cer_head.n_atoms:
            z_sterol_cer = sterol_cer_head.positions[:, 2] - z_shift
        if dsm_head.n_atoms:
            z_dsm = dsm_head.positions[:, 2] - z_shift

        # Midplane from shifted phospho P atoms
        z0 = float(np.mean(zP))

        # Vectorized residue COM(z) for ALL membrane residues, also shifted
        mem_com_z = membrane.center_of_mass(compound="residues")[:, 2] - z_shift
        upper_res_mask = mem_com_z >= z0  # boolean over membrane.residues ordering

        # Build a fast resid->leaflet boolean map using numpy indexing trick:
        # We'll make a dict-like mapping via sorting mem_resids.
        # (This avoids slow np.isin repeatedly.)
        order = np.argsort(mem_resids)
        mem_resids_sorted = mem_resids[order]
        upper_sorted = upper_res_mask[order]

        # For each atom resid, find its position in sorted mem_resids and read upper_sorted
        # searchsorted is fast (O(logN) per atom).
        # Assumes all tail/phosP atoms belong to some membrane resid in mem_resids.
        idx_phos = np.searchsorted(mem_resids_sorted, phosP_resids)
        idx_tail = np.searchsorted(mem_resids_sorted, tails_resids)

        is_upper_phos = upper_sorted[idx_phos]
        is_upper_tail = upper_sorted[idx_tail]

        if sterol_cer_head.n_atoms:
            idx_sterol_cer = np.searchsorted(mem_resids_sorted, sterol_cer_head_resids)
            is_upper_sterol_cer = upper_sorted[idx_sterol_cer]

        if dsm_head.n_atoms:
            idx_dsm = np.searchsorted(mem_resids_sorted, dsm_head_resids)
            is_upper_dsm = upper_sorted[idx_dsm]

        if charged_phosP and charged_phosP.n_atoms:
            idx_charged = np.searchsorted(mem_resids_sorted, charged_phosP_resids)
            is_upper_charged = upper_sorted[idx_charged]

        if neutral_phosP and neutral_phosP.n_atoms:
            idx_neutral = np.searchsorted(mem_resids_sorted, neutral_phosP_resids)
            is_upper_neutral = upper_sorted[idx_neutral]

        if pogl_head and pogl_head.n_atoms:
            z_pogl = pogl_head.positions[:, 2] - z_shift
            idx_pogl = np.searchsorted(mem_resids_sorted, pogl_head_resids)
            is_upper_pogl = upper_sorted[idx_pogl]

        # Per-frame metrics for stats
        upP = zP[is_upper_phos]
        loP = zP[~is_upper_phos]
        thick = np.nan if (len(upP) == 0 or len(loP) == 0) else (np.mean(upP) - np.mean(loP))
        thickness_frames.append(thick)

        zt = ztail - z0
        corew = np.nan if len(zt) == 0 else 2.0 * np.percentile(np.abs(zt), 90)
        corewidth_frames.append(corew)

        # Histograms (mass-weighted)
        def hist_mass(z, m):
            h, _ = np.histogram(z, bins=bins, weights=m)
            return h / vol_bin

        dens["rho_total"]   += hist_mass(zall, all_m)
        if water.n_atoms:
            dens["rho_water"] += hist_mass(zwat, water_m)
        if protein.n_atoms:
            dens["rho_protein"] += hist_mass(zprot, prot_m)

        dens["rho_headP"]   += hist_mass(zP, phosP_m)
        dens["rho_tailCH"]  += hist_mass(ztail, tails_m)

        if sterol_cer_head.n_atoms:
            dens["rho_head_sterol_cer"] += hist_mass(z_sterol_cer, sterol_cer_head_m)

        if dsm_head.n_atoms:
            dens["rho_head_dsm"] += hist_mass(z_dsm, dsm_head_m)

        # Leaflet-resolved without select_atoms()
        dens["rho_headP_upper"] += hist_mass(zP[is_upper_phos], phosP_m[is_upper_phos])
        dens["rho_headP_lower"] += hist_mass(zP[~is_upper_phos], phosP_m[~is_upper_phos])

        if sterol_cer_head.n_atoms:
            dens["rho_head_sterol_cer_upper"] += hist_mass(z_sterol_cer[is_upper_sterol_cer], sterol_cer_head_m[is_upper_sterol_cer])
            dens["rho_head_sterol_cer_lower"] += hist_mass(z_sterol_cer[~is_upper_sterol_cer], sterol_cer_head_m[~is_upper_sterol_cer])

        if dsm_head.n_atoms:
            dens["rho_head_dsm_upper"] += hist_mass(z_dsm[is_upper_dsm], dsm_head_m[is_upper_dsm])
            dens["rho_head_dsm_lower"] += hist_mass(z_dsm[~is_upper_dsm], dsm_head_m[~is_upper_dsm])

        dens["rho_tailCH_upper"] += hist_mass(ztail[is_upper_tail], tails_m[is_upper_tail])
        dens["rho_tailCH_lower"] += hist_mass(ztail[~is_upper_tail], tails_m[~is_upper_tail])

        # Fosfatos carregados vs neutros
        if charged_phosP and charged_phosP.n_atoms:
            z_charged = charged_phosP.positions[:, 2] - z_shift
            dens["rho_headP_charged"]       += hist_mass(z_charged, charged_phosP_m)
            dens["rho_headP_charged_upper"] += hist_mass(z_charged[is_upper_charged], charged_phosP_m[is_upper_charged])
            dens["rho_headP_charged_lower"] += hist_mass(z_charged[~is_upper_charged], charged_phosP_m[~is_upper_charged])

        if neutral_phosP and neutral_phosP.n_atoms:
            z_neutral = neutral_phosP.positions[:, 2] - z_shift
            dens["rho_headP_neutral"]       += hist_mass(z_neutral, neutral_phosP_m)
            dens["rho_headP_neutral_upper"] += hist_mass(z_neutral[is_upper_neutral], neutral_phosP_m[is_upper_neutral])
            dens["rho_headP_neutral_lower"] += hist_mass(z_neutral[~is_upper_neutral], neutral_phosP_m[~is_upper_neutral])

        # POGL
        if pogl_head and pogl_head.n_atoms:
            dens["rho_head_pogl"]       += hist_mass(z_pogl, pogl_head_m)
            dens["rho_head_pogl_upper"] += hist_mass(z_pogl[is_upper_pogl], pogl_head_m[is_upper_pogl])
            dens["rho_head_pogl_lower"] += hist_mass(z_pogl[~is_upper_pogl], pogl_head_m[~is_upper_pogl])

        n_frames += 1

    for k in dens:
        dens[k] /= max(n_frames, 1)

    thick_pp, (zneg, zpos), rho_head_smooth = robust_headgroup_peaks(z_centers, dens["rho_headP"])
    core_w, (zL, zR) = halfmax_core_width(z_centers, dens["rho_tailCH"])
    
    water_center = water_density_at_center(z_centers, dens["rho_water"])
    water_overlap = water_tail_overlap(z_centers, dens["rho_water"], dens["rho_tailCH"])
    water_core = water_in_core(z_centers, dens["rho_water"], zL, zR)
    
    df_profile = pd.DataFrame({"system": system_label, "replica": replica_label, "z_A": z_centers, **dens})
    df_metrics = pd.DataFrame({
        "system": system_label,
        "replica": replica_label,
        "frame": np.arange(len(thickness_frames)),
        "thickness_meanP_A": thickness_frames,
        "core_width_q90_A": corewidth_frames
    })

    summary = {
        "system": system_label,
        "replica": replica_label,
        "n_frames": n_frames,
        "density_peak_to_peak_thickness_A": thick_pp,
        "density_head_peak_zneg_A": zneg,
        "density_head_peak_zpos_A": zpos,
        "density_halfmax_core_width_A": core_w,
        "density_core_left_A": zL,
        "density_core_right_A": zR,
        "mean_thickness_meanP_A": float(np.nanmean(df_metrics["thickness_meanP_A"])),
        "std_thickness_meanP_A": float(np.nanstd(df_metrics["thickness_meanP_A"])),
        "mean_core_width_q90_A": float(np.nanmean(df_metrics["core_width_q90_A"])),
        "std_core_width_q90_A": float(np.nanstd(df_metrics["core_width_q90_A"])),
        "water_density_center_amu_A3": water_center,
        "water_tail_overlap": water_overlap,
        "water_in_core": water_core
    }

    if verbose:
        print(f"[{system_label} {replica_label}] frames used: {n_frames}")
        print(f"[{system_label} {replica_label}] density peak-to-peak thickness: {thick_pp:.2f} Å")
        print(f"[{system_label} {replica_label}] density halfmax core width: {core_w:.2f} Å")

    return df_profile, df_metrics, summary

# Apo vs bound statistics
def block_average(data, block_size):
    """
    Split 1D data into consecutive blocks and return the mean of each block.
    Any leftover frames that do not fill a full block are discarded.
    """
    data = np.asarray(data)
    data = data[np.isfinite(data)]

    n_blocks = len(data) // block_size
    if n_blocks < 2:
        return np.array([])

    trimmed = data[:n_blocks * block_size]
    blocks = trimmed.reshape(n_blocks, block_size)
    return blocks.mean(axis=1)


def bootstrap_mean_diff(x, y, n_boot=5000, random_state=42):
    """
    Bootstrap the mean difference: mean(bound) - mean(apo)
    Returns:
        diff_mean, ci_low, ci_high
    """
    rng = np.random.default_rng(random_state)

    x = np.asarray(x)
    y = np.asarray(y)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan, np.nan

    diffs = np.empty(n_boot, dtype=float)

    for i in range(n_boot):
        xb = rng.choice(x, size=len(x), replace=True)
        yb = rng.choice(y, size=len(y), replace=True)
        diffs[i] = np.mean(yb) - np.mean(xb)   # bound - apo

    diff_mean = np.mean(diffs)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])

    return diff_mean, ci_low, ci_high


#%%
# Define Ploting Functions

def plot_main_density_profiles(df_profiles_plot, out_png, out_html, title="Perfis de densidades no eixo z", systems_to_plot=None, components_to_plot=None):
    if systems_to_plot is not None:
        df_profiles_plot = df_profiles_plot[df_profiles_plot["system"].isin(systems_to_plot)]

    if components_to_plot is None:
        components_to_plot = [
            "rho_total",
            "rho_water",
            "rho_protein",
            "rho_headP",
            "rho_head_sterol_cer",
            "rho_head_dsm",
            "rho_tailCH",
        ]

    plt.figure(figsize=(11, 6))

    for system in df_profiles_plot["system"].unique():
        sub_sys = df_profiles_plot[df_profiles_plot["system"] == system]

        for comp in components_to_plot:
            mean_col = f"{comp}_mean"
            sd_col = f"{comp}_sd"

            if mean_col not in sub_sys.columns:
                continue

            plt.plot(
                sub_sys["z_A"],
                sub_sys[mean_col],
                label=f"{label_map.get(comp, comp)}"
            )

            if sd_col in sub_sys.columns:
                plt.fill_between(
                    sub_sys["z_A"],
                    sub_sys[mean_col] - sub_sys[sd_col],
                    sub_sys[mean_col] + sub_sys[sd_col],
                    alpha=0.18
                )

    plt.xlabel("z (Å)")
    plt.ylabel("Densidade de massa(amu / Å³)")
    plt.title(title)
    plt.legend(fontsize=8, title="Densidades")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

    df_long = df_profiles_plot.melt(
        id_vars=["system", "z_A"],
        value_vars=[f"{c}_mean" for c in components_to_plot],
        var_name="component",
        value_name="rho"
    )
    df_long["component"] = df_long["component"].str.replace("_mean", "", regex=False)

    fig = px.line(
        df_long,
        x="z_A",
        y="rho",
        color="component",
        line_dash="system",
        labels={"z_A": "z (Å)", "rho": "Mass density (amu / Å³)"},
        title="Main structural density profiles along z"
    )
    fig.write_html(out_html)

def plot_leaflet_density_profiles(df_profiles_plot, out_png, out_html, title="Perfis de densidade nos folhetos no eixo z", systems_to_plot=None, components_to_plot=None):
    if systems_to_plot is not None:
        df_profiles_plot = df_profiles_plot[df_profiles_plot["system"].isin(systems_to_plot)]

    if components_to_plot is None:
        components_to_plot = [
            "rho_headP_upper",
            "rho_headP_lower",
            "rho_head_sterol_cer_upper",
            "rho_head_sterol_cer_lower",
            "rho_head_dsm_upper",
            "rho_head_dsm_lower",
            "rho_tailCH_upper",
            "rho_tailCH_lower",
        ]

    plt.figure(figsize=(11, 6))

    for system in df_profiles_plot["system"].unique():
        sub_sys = df_profiles_plot[df_profiles_plot["system"] == system]

        for comp in components_to_plot:
            mean_col = f"{comp}_mean"
            sd_col = f"{comp}_sd"

            if mean_col not in sub_sys.columns:
                continue

            plt.plot(
                sub_sys["z_A"],
                sub_sys[mean_col],
                label=f"{label_map_leaflet.get(comp, comp)}"
            )

            if sd_col in sub_sys.columns:
                plt.fill_between(
                    sub_sys["z_A"],
                    sub_sys[mean_col] - sub_sys[sd_col],
                    sub_sys[mean_col] + sub_sys[sd_col],
                    alpha=0.18
                )

    plt.xlabel("z (Å)")
    plt.ylabel("Mass density (amu / Å³)")
    plt.title(title)
    plt.legend(fontsize=8, title="Densidades")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

    df_long = df_profiles_plot.melt(
        id_vars=["system", "z_A"],
        value_vars=[f"{c}_mean" for c in components_to_plot],
        var_name="component",
        value_name="rho"
    )
    df_long["component"] = df_long["component"].str.replace("_mean", "", regex=False)

    fig = px.line(
        df_long,
        x="z_A",
        y="rho",
        color="component",
        line_dash="system",
        labels={"z_A": "z (Å)", "rho": "Mass density (amu / Å³)"},
        title="Leaflet-resolved density profiles along z"
    )
    fig.write_html(out_html)

def plot_metric_distributions_replicas(
    df_metric_rep_summary,
    out_png_template,
    out_html_template,
    systems_to_plot=None
):
    if systems_to_plot is not None:
        df_metric_rep_summary = df_metric_rep_summary[
            df_metric_rep_summary["system"].isin(systems_to_plot)
        ]

    for metric in ["thickness_meanP_A", "core_width_q90_A"]:
        out_png_metric = out_png_template.format(metric=metric)
        out_html_metric = out_html_template.format(metric=metric)

        plt.figure(figsize=(7.5, 5))

        sns.stripplot(
            data=df_metric_rep_summary,
            x="system",
            y=metric,
            color=system_color,
            size=8,
            alpha=0.8,
            legend=False
        )

        sns.pointplot(
            data=df_metric_rep_summary,
            x="system",
            y=metric,
            color="black",
            errorbar="sd",
            markers="_",
            linestyles="none"
        )

        plt.title(f"{metric} across replicas")
        plt.tight_layout()
        plt.savefig(out_png_metric, dpi=300)
        plt.close()

        fig = px.strip(
            df_metric_rep_summary,
            x="system",
            y=metric,
            color="system",
            hover_data=["replica"],
            color_discrete_sequence=[system_color],
            title=f"{metric} across replicas"
        )
        fig.write_html(out_html_metric)

def plot_metric_distributions(df_metrics, block_size=50, n_boot=5000,
                               out_png_template="MD_seaborn_block_bootstrap_stats_{metric}.png",
                               out_html_template="MD_{metric}_plotly.html"):
    for metric in ["thickness_meanP_A", "core_width_q90_A"]:
        plt.figure(figsize=(7.5, 5))
        sns.violinplot(data=df_metrics, x="system", y=metric, inner=None, cut=0)
        sns.stripplot(data=df_metrics, x="system", y=metric, color="k", size=2, alpha=0.35)

        apo   = df_metrics[df_metrics["system"] == "apo"][metric].to_numpy()
        bound = df_metrics[df_metrics["system"] == "bound"][metric].to_numpy()
        apo   = apo[np.isfinite(apo)]
        bound = bound[np.isfinite(bound)]

        apo_block   = block_average(apo, block_size)
        bound_block = block_average(bound, block_size)

        if len(apo_block) >= 2 and len(bound_block) >= 2:
            _, p_block = ttest_ind(apo_block, bound_block, equal_var=False)
            d_block    = cohens_d(apo_block, bound_block)
        else:
            p_block = np.nan
            d_block = np.nan

        boot_diff, ci_low, ci_high = bootstrap_mean_diff(apo, bound, n_boot=n_boot, random_state=42)

        y_max  = np.nanmax(df_metrics[metric])
        y_min  = np.nanmin(df_metrics[metric])
        y_text = y_max + 0.05 * (y_max - y_min)

        text = (
            f"p = {p_block:.2e}\n"
            f"Cohen's d = {d_block:.2f}\n"
            f"boot Δ(bound-apo) = {boot_diff:.3f} Å\n"
            f"95% CI = [{ci_low:.3f}, {ci_high:.3f}]"
        )
        plt.text(0.5, y_text, text, ha="center", va="bottom", fontsize=12)

        plt.title(metric)
        plt.tight_layout()
        out_png = out_png_template.format(metric=metric)
        plt.savefig(out_png, dpi=300)
        plt.close()

        out_html = out_html_template.format(metric=metric)
        fig = px.violin(df_metrics, x="system", y=metric, box=True, points="all",
                        title=f"{metric} distribution (interactive)")
        fig.write_html(out_html)




##############
# Run the script
##############

#%%
# Run for replicas

all_profiles = []
all_metrics = []
all_summaries = []

print("Starting Replicas Analyses\n\n")
for rep_name, traj_files in replicas.items():
    print(f"\n=== Running {rep_name} ===")

    u = mda.Universe(psf_path, *traj_files)

    print("membrane atoms:", u.select_atoms(all_lipids_sel).n_atoms)
    print("phospho P atoms:", u.select_atoms(phosP_sel).n_atoms)
    print("tails atoms:", u.select_atoms(tails_sel).n_atoms)
    print("sterol/ceramide head atoms:", u.select_atoms(sterol_cer_head_sel).n_atoms)
    print("DSM head atoms:", u.select_atoms(dsm_head_sel).n_atoms)
    print("water atoms:", u.select_atoms(water_sel).n_atoms)
    print("protein atoms:", u.select_atoms(protein_sel).n_atoms)

    df_prof, df_met, summary = run_membrane_density_z(
        u=u, system_label=system_name, replica_label=rep_name, 
        all_lipids_sel=all_lipids_sel, phosP_sel=phosP_sel, tails_sel=tails_sel, 
        sterol_cer_head_sel=sterol_cer_head_sel, dsm_head_sel=dsm_head_sel, pogl_head_sel=pogl_head_sel,
        charged_phosP_sel=charged_phosP_sel,
        neutral_phosP_sel=neutral_phosP_sel,
        water_sel=water_sel, protein_sel=protein_sel,
        nbins=nbins, zmin_A=zmin_A, zmax_A=zmax_A,
        stride=stride, verbose=True
    )

    all_profiles.append(df_prof)
    all_metrics.append(df_met)
    all_summaries.append(summary)
    print(f"\nFinished Running replica: {rep_name}\n")
print("\n\nFinished Replicas Analyses\n\n")

df_profiles_rep = pd.concat(all_profiles, ignore_index=True)
df_metrics_rep = pd.concat(all_metrics, ignore_index=True)
df_summary_rep = pd.DataFrame(all_summaries)



#%%
# Replica-averaged profiles

rows = []

print("Averaging\n\n")
density_cols = [
    col for col in df_profiles_rep.columns
    if col.startswith("rho_")]

df_profiles_mean = (
    df_profiles_rep
    .groupby(["system", "z_A"], as_index=False)[density_cols]
    .mean())

df_profiles_sd = (
    df_profiles_rep
    .groupby(["system", "z_A"], as_index=False)[density_cols]
    .std())

df_profiles_plot = df_profiles_mean.merge(
    df_profiles_sd,
    on=["system", "z_A"],
    suffixes=("_mean", "_sd"))

metric_cols = ["thickness_meanP_A", "core_width_q90_A"]

df_metric_rep_summary = (
    df_metrics_rep
    .groupby(["system", "replica"], as_index=False)[metric_cols]
    .mean())

df_metric_summary = (
    df_metric_rep_summary
    .groupby("system", as_index=False)[metric_cols]
    .agg(["mean", "std"]))

df_profiles_rep.to_csv(out_density_profiles_csv.replace(".csv", "_replicas.csv"), index=False)
df_profiles_mean.to_csv(out_density_profiles_csv.replace(".csv", "_mean.csv"), index=False)
df_profiles_sd.to_csv(out_density_profiles_csv.replace(".csv", "_sd.csv"), index=False)

df_metrics_rep.to_csv(out_perframe_metrics_csv.replace(".csv", "_replicas.csv"), index=False)
df_metric_rep_summary.to_csv(out_perframe_metrics_csv.replace(".csv", "_replica_summary.csv"), index=False)
df_summary_rep.to_csv(out_summary_density_metrics_csv, index=False)
df_metric_summary.to_csv(out_perframe_metrics_csv.replace(".csv", "_system_summary.csv"))
print("Done averaging\n\n")


#%%
# Summaries
print(df_summary_rep)
print(df_metric_rep_summary)


#%%
# Plot the Graphs
print("Plotting")

# Current system only: APO if analysis_name == APO, otherwise bound/ligand
plot_main_density_profiles(
    df_profiles_plot,
    out_density_main_current,
    out_density_main_current_html,
    title=f"Perfis de densidades no eixo z — {system_name}"
)

plot_leaflet_density_profiles(
    df_profiles_plot,
    out_density_leafs_current,
    out_density_leafs_current_html,
    title=f"Perfis de densidade nos folhetos no eixo z — {system_name}"
)

# plot_metric_distributions_replicas(
#     df_metric_rep_summary,
#     out_metric_current_png_template,
#     out_metric_current_html_template,
# )

print(f"\nDone with Membrane Density — {system_name}")
print(f"Outputs saved at {out_dir} as \"MD_[...]\"")
