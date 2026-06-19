#!/usr/bin/env python3
"""
Protein insertion depth in a planar bilayer
===========================================

Computes:
  1) Whole-protein global insertion Relative to the Midplane:
       z(COM_protein) - z(midplane)
  2) TM-helix insertion Relative to the Midplane:
       z(COM_helix_i) - z(midplane)

Assumptions:
  - Membrane is fairly flat
  - Membrane normal is approximately the simulation z-axis
  - Trajectory has already been made sensible for analysis
    (protein not catastrophically broken by PBC, ideally protein-centered/aligned)

Uses:
  - LiPyphilic AssignLeaflets as a sanity check for leaflet assignment
  - MDAnalysis for COM calculations

Outputs:
  - CSV with per-frame insertion depths
  - CSV with summary statistics
  - PNG plots:
      * protein insertion time series
      * all helices insertion time series
      * helix mean insertion bar plot

"""

##############
# Define all
##############
print("########################################")
print("###Running Protein Insertion analysis###")
print("########################################\n\n")
print("Imports, definning Variables and Functions\n\n")

#%%
# Imports

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import MDAnalysis as mda
from MDAnalysis.transformations import fit_rot_trans
from MDAnalysis.analysis.dssp import DSSP
from lipyphilic.leaflets.assign_leaflets import AssignLeaflets


#%%
# Changable variables

# Set system infos
system_name = "APO"
system_color = "#f06510"
path_dcd = "/media/clara/HD_clara_4T/dinamica/apo_system/production_analyses"

replicas = {
    "Rep. 1": [
        f"{path_dcd}/traj_nosolv-wi_rep1.dcd",
    ],
    "Rep. 2": [
        f"{path_dcd}/traj_nosolv-wi_rep2.dcd",
    ],
    "Rep. 3": [
        f"{path_dcd}/traj_nosolv-wi_rep3.dcd",
    ],
}

# Reference desolv PSF
psf_path = f"{path_dcd}/system.psf"

# Reference PDB (estrutura representativa do cluster principal vindo do PCA de todas as réplicas) 
pca_pdb_path = f"{path_dcd}/frame_represent_apo_35850_rep1_nosolv.pdb"

# Output directory
out_dir = f"{path_dcd}/out_analyses/"


#%%
# Set fixed variables

# Protein selections
segid = "PROA"
protein_sel = f"segid {segid} and protein"
align_sel = f"segid {segid} and protein and backbone"
ca_sel = f"segid {segid} and protein and name CA"

# Membrane lipids
lipid_resnames = ("CER2", "POGL", "POPC", "DOPE", "PSPG", "SLPI", "PLPS", "DSM", "CHL1", "ERG")

# Analysis parameters
frame_stride = 10
tm_stride = 10

helix_frac_cutoff = 0.5
z_cutoff_A = 15.0
min_tm_len = 14
merge_gap = 6

run_leaflet_check = True


# Handling simulation time
timestep_fs = 2
dcdfreq = 5000
frame_dt_ns = timestep_fs * dcdfreq / 1e6   # 0.01 ns per frame
frame_dt_ps = frame_dt_ns * 1000.0          # 10 ps per frame


# Seaborn
sns.set_context("paper")
sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})

# Out Names
out_protein_insertion = os.path.join(out_dir, f"PI_protein_insertion_{system_name}.png")
out_helix_insertion = os.path.join(out_dir, f"PI_helix_insertion_{system_name}.png")
out_helix_mean_insertion = os.path.join(out_dir, f"PI_helix_mean_insertion_{system_name}.png")
out_helix_insertion_boxplot = os.path.join(out_dir, f"PI_helix_insertion_boxplot_{system_name}.png")
out_protein_buried_depth = os.path.join(out_dir, f"PI_protein_buried_depth_{system_name}.png")
out_helix_buried_depth = os.path.join(out_dir, f"PI_helix_buried_depth_{system_name}.png")
out_helix_depth_to_upper_lowe = os.path.join(out_dir, f"PI_helix_depth_to_upper_lowe_{system_name}.png")
out_per_residue_buried_depth_profile = os.path.join(out_dir, f"PI_per_residue_buried_depth_profile_{system_name}.png")
out_per_residue_upper_lower_depth_profile = os.path.join(out_dir, f"PI_per_residue_upper_lower_depth_profile_{system_name}.png")

out_insertion_csv = os.path.join(out_dir, f"PI_protein_and_helix_insertion_to_midplane_{system_name}.csv")
out_insertion_summary_csv = os.path.join(out_dir, f"PI_protein_and_helix_insertion_to_midplane_summary_{system_name}.csv")
out_headgroups_depths_csv = os.path.join(out_dir, f"PI_protein_and_helix_depth_to_headgroups_{system_name}.csv")
out_headgroups_summary_csv = os.path.join(out_dir, f"PI_protein_and_helix_depth_to_headgroups_summary_{system_name}.csv")
out_per_residue_csv = os.path.join(out_dir, f"PI_per_residue_depth_to_headgroups_profile_{system_name}.csv")
out_per_residue_timeseries_csv = os.path.join(out_dir, f"PI_per_residue_depth_to_headgroups_timeseries_{system_name}.csv")


#%%
# Define functions

# Align trajectory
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

# Get membrane headgroup proxy atoms
def get_membrane_headgroup_atoms(u):
    phospho_heads = u.select_atoms("(resname POGL POPC DOPE PSPG SLPI PLPS DSM) and name P")

    sterol_ceramide_heads = u.select_atoms("(resname CHL1 ERG CER2) and name O3")

    headgroups = (phospho_heads + sterol_ceramide_heads).unique

    if headgroups.n_atoms == 0:
        raise ValueError("No membrane headgroup atoms found. Check atom names in your topology.")

    print("Headgroup atoms selected:")
    print("  phospholipids + DSM (P):", phospho_heads.n_atoms)
    print("  sterols + ceramide (O3):", sterol_ceramide_heads.n_atoms)
    print("  total:", headgroups.n_atoms)

    return headgroups

# LiPyphylic leaflet sanity check
def run_leaflet_sanity_check(u, lipid_resnames, stride=10):
    lipid_sel = "resname " + " ".join(lipid_resnames)

    leaflets = AssignLeaflets(
        universe=u,
        lipid_sel=lipid_sel,
        n_bins=1
    )
    leaflets.run(step=stride, verbose=True)

    print("LiPyphilic leaflet assignment finished.")
    return leaflets

# Get TM segments from DSSP + membrane midplane
def get_tm_ranges_from_dssp_and_membrane(
    u,
    segid = "PROA",
    ca_sel = None,
    stride = 10,
    helix_frac_cutoff = 0.6,
    z_cutoff_A = 15.0,
    min_len = 18,
    merge_gap = 2,
    verbose = True,
):
    """
    Returns TM helix residue ranges as [(start_resid, end_resid), ...].

    Requirements:
      - trajectory should be aligned on the protein (global motion removed)
      - DSSP must be available (mkdssp installed)

    Strategy:
      1) DSSP helix fraction per residue (H/G/I)
      2) Membrane midplane z0 from lipid headgroup proxy atoms
      3) CA z relative to midplane -> mean z per residue
      4) TM mask = helix_frac >= cutoff AND |z_mean| <= z_cutoff
      5) Convert mask to ranges, filter by min_len, merge close segments
    """

    if ca_sel is None:
        ca_sel = f"segid {segid} and protein and name CA"

    prot = u.select_atoms(f"segid {segid} and protein")
    ca = u.select_atoms(ca_sel)

    if prot.n_atoms == 0:
        raise ValueError(f"Protein selection empty for segid {segid}")
    if ca.n_atoms == 0:
        raise ValueError(f"CA selection empty: {ca_sel}")

    # --- Lipid headgroup proxy selection ---
    # Phospholipids (POPC/DOPE/PSPG/PLPS/POGL/SLPI/DSM etc): typically have atom name P
    # Sterols (CHL1/ERG): use O3 as a proxy if present
    phospho_heads = u.select_atoms("(resname POGL POPC DOPE PSPG SLPI PLPS DSM) and name P")
    sterol_ceramide_heads = u.select_atoms("(resname CHL1 ERG CER2) and name O3")
    headgroup_atoms = (phospho_heads + sterol_ceramide_heads).unique


    # --- DSSP helix fraction (computed on a trajectory; DSSP runs per frame) ---
    # DSSP expects a protein AtomGroup.
    dssp = DSSP(prot).run(step=stride)
    ss = dssp.results.dssp  # (n_frames, n_residues) DSSP codes per residue

    # DSSP codes: H (alpha), G (3-10), I (pi)
    helix_codes = np.isin(ss, ["H", "G", "I"])
    helix_frac = helix_codes.mean(axis=0)  # (n_residues,)

    # We must match DSSP residue order to CA residue order.
    # Using CA atoms: one per residue typically. If your protein has missing residues, be careful.
    # We'll trust that CA residues correspond to protein residues in DSSP order.
    resids = ca.resids.copy()
    if len(resids) != helix_frac.shape[0]:
        raise RuntimeError(
            f"Residue count mismatch: CA residues={len(resids)} vs DSSP residues={helix_frac.shape[0]}. "
            "This usually means missing residues/altlocs or the selection doesn't match DSSP's residue list. "
            "Fix by selecting the same residue set for DSSP and CA (e.g., protein and backbone)."
        )

    # --- Mean z relative to membrane midplane ---
    z_rel_list = []

    for ts in u.trajectory[::stride]:
        z0 = headgroup_atoms.positions[:, 2].mean()
        z_rel_list.append(ca.positions[:, 2] - z0)

    z_rel = np.stack(z_rel_list, axis=0)          # (n_frames_sub, n_res)
    z_mean = z_rel.mean(axis=0)                   # (n_res,)

    # --- TM mask ---
    tm_mask = (helix_frac >= helix_frac_cutoff) & (np.abs(z_mean) <= z_cutoff_A)

    # --- Convert mask to ranges ---
    ranges = []
    in_seg = False
    start = None

    for i, ok in enumerate(tm_mask):
        if ok and not in_seg:
            in_seg = True
            start = resids[i]
        elif not ok and in_seg:
            end = resids[i - 1]
            ranges.append((start, end))
            in_seg = False

    if in_seg:
        ranges.append((start, resids[-1]))

    # --- Filter short segments ---
    def seg_len(r):
        return r[1] - r[0] + 1

    ranges = [r for r in ranges if seg_len(r) >= min_len]

    # --- Merge segments separated by small gaps (merge_gap residues) ---
    if merge_gap is not None and merge_gap > 0 and len(ranges) > 1:
        merged = [ranges[0]]
        for (a, b) in ranges[1:]:
            pa, pb = merged[-1]
            if a - pb - 1 <= merge_gap:
                merged[-1] = (pa, b)
            else:
                merged.append((a, b))
        ranges = merged

    if verbose:
        print("TM helix candidates:")
        for (a, b) in ranges:
            print(f"  {a}-{b} (len {seg_len((a,b))})")
        print(f"Total segments: {len(ranges)}")
        print(f"Helix_frac cutoff: {helix_frac_cutoff} | z_cutoff: ±{z_cutoff_A} Å | stride: {stride}")

    return ranges, resids, helix_frac, z_mean, tm_mask


# Compute protein and helix insertion relative to bilayer midplane (how close the helix is to the midplane)
## Analisa se a hélice tá bem retinha (próxima de 0(midplane)) ou torta
def compute_protein_and_helix_insertion_to_midplane(u, protein_sel, tm_ranges, headgroup_atoms, stride=10):
    protein = u.select_atoms(protein_sel)

    if protein.n_atoms == 0:
        raise ValueError(f"Protein selection empty: {protein_sel}")

    helix_groups = {}
    for i, (a, b) in enumerate(tm_ranges, start=1):
        helix = protein.select_atoms(f"resid {a}:{b}")
        if helix.n_atoms == 0:
            print(f"[WARN] TM{i} ({a}-{b}) selects 0 atoms. Skipping.")
            continue
        helix_groups[f"TM{i}_{a}_{b}"] = helix

    if len(helix_groups) == 0:
        raise ValueError("No valid TM helices found for COM calculation.")

    rows = []

    for ts in u.trajectory[::stride]:
        z_mid = headgroup_atoms.positions[:, 2].mean()
        z_protein = protein.center_of_mass()[2]

        row = {
            "frame": ts.frame,
            "time_ns": ts.time / 1000.0 if ts.time is not None else ts.frame,
            "z_mid_A": z_mid,
            "z_protein_com_A": z_protein,
            "protein_depth_A": z_protein - z_mid,
        }

        for helix_label, helix in helix_groups.items():
            z_helix = helix.center_of_mass()[2]
            row[f"{helix_label}_z_com_A"] = z_helix
            row[f"{helix_label}_depth_A"] = z_helix - z_mid

        rows.append(row)

    df = pd.DataFrame(rows)
    return df

# Get global upper/lower headgroup planes from current frame
def get_global_headgroup_planes(headgroup_atoms):
    z_all = headgroup_atoms.positions[:, 2]
    z_mid = z_all.mean()

    upper_atoms = headgroup_atoms[z_all > z_mid]
    lower_atoms = headgroup_atoms[z_all < z_mid]

    if upper_atoms.n_atoms == 0 or lower_atoms.n_atoms == 0:
        raise ValueError("Could not split headgroup atoms into upper/lower planes.")

    z_upper = upper_atoms.positions[:, 2].mean()
    z_lower = lower_atoms.positions[:, 2].mean()

    return z_mid, z_upper, z_lower

# Compute protein burial/exposure and helix depth relative to headgroup planes
def compute_protein_and_helix_depth_to_headgroups(u, protein_sel, tm_ranges, headgroup_atoms, stride=10):
    protein = u.select_atoms(protein_sel)

    if protein.n_atoms == 0:
        raise ValueError(f"Protein selection empty: {protein_sel}")

    helix_groups = {}
    for i, (a, b) in enumerate(tm_ranges, start=1):
        helix = protein.select_atoms(f"resid {a}:{b}")
        if helix.n_atoms == 0:
            print(f"[WARN] TM{i} ({a}-{b}) selects 0 atoms. Skipping.")
            continue
        helix_groups[f"TM{i}_{a}_{b}"] = helix

    if len(helix_groups) == 0:
        raise ValueError("No valid TM helices found for COM calculation.")

    rows = []

    for ts in u.trajectory[::stride]:
        z_mid, z_upper, z_lower = get_global_headgroup_planes(headgroup_atoms)

        z_protein = protein.center_of_mass()[2]
        protein_dist_to_upper = z_upper - z_protein
        protein_dist_to_lower = z_protein - z_lower
        protein_buried_depth = min(protein_dist_to_upper, protein_dist_to_lower)

        row = {
            "frame": ts.frame,
            "time_ns": ts.time / 1000.0 if ts.time is not None else ts.frame,
            "z_mid_A": z_mid,
            "z_upper_headgroup_A": z_upper,
            "z_lower_headgroup_A": z_lower,
            "z_protein_com_A": z_protein,
            "protein_dist_to_upper_A": protein_dist_to_upper,
            "protein_dist_to_lower_A": protein_dist_to_lower,
            "protein_buried_depth_A": protein_buried_depth,
        }

        for helix_label, helix in helix_groups.items():
            z_helix = helix.center_of_mass()[2]
            helix_dist_to_upper = z_upper - z_helix
            helix_dist_to_lower = z_helix - z_lower
            helix_buried_depth = min(helix_dist_to_upper, helix_dist_to_lower)

            row[f"{helix_label}_z_com_A"] = z_helix
            row[f"{helix_label}_dist_to_upper_A"] = helix_dist_to_upper
            row[f"{helix_label}_dist_to_lower_A"] = helix_dist_to_lower
            row[f"{helix_label}_buried_depth_A"] = helix_buried_depth

        rows.append(row)

    df = pd.DataFrame(rows)
    return df

# Compute per-residue depth relative to headgroup planes
def compute_per_residue_depth_to_headgroups(u, protein_sel, headgroup_atoms, stride=10):
    protein = u.select_atoms(protein_sel)

    residues = protein.residues
    resids = residues.resids.copy()
    resnames = residues.resnames.copy()

    upper_all = []
    lower_all = []
    buried_all = []

    time_ns = []

    for ts in u.trajectory[::stride]:
        z_mid, z_upper, z_lower = get_global_headgroup_planes(headgroup_atoms)

        upper_frame = []
        lower_frame = []
        buried_frame = []

        for res in residues:
            z_res = res.atoms.center_of_mass()[2]

            dist_to_upper = z_upper - z_res
            dist_to_lower = z_res - z_lower
            buried_depth = min(dist_to_upper, dist_to_lower)

            upper_frame.append(dist_to_upper)
            lower_frame.append(dist_to_lower)
            buried_frame.append(buried_depth)

        upper_all.append(upper_frame)
        lower_all.append(lower_frame)
        buried_all.append(buried_frame)

        time_ns.append(ts.time / 1000.0 if ts.time is not None else ts.frame)

    upper_all = np.asarray(upper_all, dtype=float)
    lower_all = np.asarray(lower_all, dtype=float)
    buried_all = np.asarray(buried_all, dtype=float)

    df_profile = pd.DataFrame({
        "resid": resids,
        "resname": resnames,
        "mean_dist_to_upper_A": upper_all.mean(axis=0),
        "mean_dist_to_lower_A": lower_all.mean(axis=0),
        "mean_buried_depth_A": buried_all.mean(axis=0),
        "std_buried_depth_A": buried_all.std(axis=0, ddof=1),
    })

    df_timeseries = pd.DataFrame(buried_all, columns=resids)
    df_timeseries.insert(0, "time_ns", time_ns)

    return df_profile, df_timeseries

# Summarize protein/helix insertion relative to midplane
def summarize_protein_and_helix_insertion_to_midplane(df):
    depth_cols = [c for c in df.columns if c.endswith("_depth_A")]

    rows = []
    for col in depth_cols:
        vals = df[col].values
        rows.append({
            "metric": col,
            "mean_A": np.mean(vals),
            "std_A": np.std(vals, ddof=1),
            "median_A": np.median(vals),
            "min_A": np.min(vals),
            "max_A": np.max(vals),
            "abs_mean_A": np.mean(np.abs(vals)),
        })

    summary = pd.DataFrame(rows)
    return summary

# Summarize protein/helix depth relative to headgroups
def summarize_protein_and_helix_depth_to_headgroups(df):
    value_cols = [
        c for c in df.columns
        if c.endswith("_dist_to_upper_A")
        or c.endswith("_dist_to_lower_A")
        or c.endswith("_buried_depth_A")
    ]

    rows = []
    for col in value_cols:
        vals = df[col].values
        rows.append({
            "metric": col,
            "mean_A": np.mean(vals),
            "std_A": np.std(vals, ddof=1),
            "median_A": np.median(vals),
            "min_A": np.min(vals),
            "max_A": np.max(vals),
        })

    summary = pd.DataFrame(rows)
    return summary


#%%
# Define Plotting Functions

def plot_protein_insertion_seaborn(df, system_name, system_color, out_png):
    sns.set_context("paper")
    plt.figure(figsize=(8, 4))
    
    # 1. Plota réplicas individuais mais claras
    sns.lineplot(data=df, x="time_ns", y="protein_depth_A", hue="replica", 
                 palette=[system_color]*3, alpha=0.3, legend=False)
    
    # 2. Plota a média combinada (Seaborn faz isso automaticamente se ignorarmos o hue do subgrupo)
    sns.lineplot(data=df, x="time_ns", y="protein_depth_A", 
                 color=system_color, linewidth=2.5, label="Média")
    
    plt.axhline(0, ls="--", lw=1, c="grey")
    plt.xlabel("Tempo (ns)")
    plt.ylabel("Inserção da proteína relativo ao plano médio (Å)")
    plt.title(f"Inserção do centro de massa da protéina em relação ao plano médio da membrana — {system_name}")
    
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def plot_helix_insertion_seaborn(df, system_name, out_png):
    sns.set_context("paper")
    sns.set_style("whitegrid", {"grid.color": "#FFFFFF"})
    
    helix_cols = [c for c in df.columns if c.startswith("TM") and c.endswith("_depth_A")]
    
    plot_df = df[["time_ns", "replica"] + helix_cols].copy()
    plot_df = plot_df.melt(id_vars=["time_ns", "replica"], var_name="Helix", value_name="Insertion (Å)")
    plot_df["Helix"] = plot_df["Helix"].str.replace("_depth_A", "", regex=False)

    plt.figure(figsize=(10, 5))
    
    # Plota a média e a área sombreada do desvio padrão (errorbar="sd") para cada hélice
    ax = sns.lineplot(data=plot_df, x="time_ns", y="Insertion (Å)", hue="Helix", errorbar="sd", linewidth=2)

    plt.axhline(0, ls="--", lw=1, c="grey")
    plt.xlabel("Tempo (ns)")
    plt.ylabel("Inserção (Å)")
    plt.title(f"Inserção do centro de massa das Hélices-TM (Média ± DP) — {system_name}")
    
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.02, 1), title="Hélice", borderaxespad=0.)
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def plot_helix_mean_insertion_seaborn(df_insertion_summary, system_color, out_png):
    helix_summary = df_insertion_summary[df_insertion_summary["metric"].str.startswith("TM")].copy()
    helix_summary["Helix"] = helix_summary["metric"].str.replace("_depth_A", "", regex=False)

    sns.set_context("paper")
    sns.set_style("whitegrid", {"grid.color": "#FFFFFF"})
    plt.figure(figsize=(10, 4))
    
    # Usando a cor exata definida nas variáveis mutáveis
    ax = sns.barplot(data=helix_summary, x="Helix", y="mean_A", color=system_color)
    
    # Adiciona barras de erro manuais usando o desvio padrão da tabela
    ax.errorbar(x=range(len(helix_summary)), y=helix_summary["mean_A"], yerr=helix_summary["std_A"], 
                fmt='none', c='black', capsize=4)

    plt.axhline(0, ls="--", lw=1, c="grey")
    plt.ylabel("Profundidade média de inserção (Å)")
    plt.xlabel("Alfa-Hélice Transmembranar")
    plt.title(f" Inserção média das Hélices-TM em relação ao plano médio da membrana — {system_name}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def plot_helix_insertion_boxplot_seaborn(df_all, system_color, out_png):
    helix_cols = [c for c in df_all.columns if c.startswith("TM") and c.endswith("_depth_A")]

    # Mantemos a réplica no id_vars por segurança ao derreter o dataframe
    plot_df = df_all[["replica"] + helix_cols].copy()
    plot_df = plot_df.melt(id_vars=["replica"], var_name="Helix", value_name="Insertion Relative to Midplane (Å)")
    plot_df["Helix"] = plot_df["Helix"].str.replace("_depth_A", "", regex=False)

    sns.set_context("paper")
    sns.set_style("whitegrid", {"grid.color": "#FFFFFF"})
    plt.figure(figsize=(10, 4.5))
    
    # color=system_color deixa todas as caixas na cor do seu sistema
    ax = sns.boxplot(data=plot_df, x="Helix", y="Insertion Relative to Midplane (Å)", color=system_color)

    plt.axhline(0, ls="--", lw=1, c="grey")
    plt.ylabel("Inserção relativa ao plano médio (Å)")
    plt.xlabel("Alfa-Hélice Transmembranar")
    plt.title(f"Distribuição de hélice TM relativo ao plano médio da membrana — {system_name}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def plot_protein_buried_depth_seaborn(df_all, system_color, out_png):
    sns.set_context("paper")
    sns.set_style("whitegrid", {"grid.color": "#FFFFFF"})
    plt.figure(figsize=(8, 4))
    
    # Réplicas individuais claras
    sns.lineplot(data=df_all, x="time_ns", y="protein_buried_depth_A", hue="replica", 
                 palette=[system_color]*3, alpha=0.3, legend=False)
    
    # Média escura
    sns.lineplot(data=df_all, x="time_ns", y="protein_buried_depth_A", 
                 color=system_color, linewidth=2.5, label="Média")

    plt.axhline(0, ls="--", lw=1, c="gray")
    plt.xlabel("Tempo (ns)")
    plt.ylabel("Profundidade inserção (Å)")
    plt.title(f"Profundidade de inserção do centro de massa da proteína relativo ao plano de cabeças fosfoslipídicas mais próixmo — {system_name}")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def plot_helix_buried_depth_seaborn(df_all, out_png):
    sns.set_context("paper")
    sns.set_style("whitegrid", {"grid.color": "#FFFFFF"})
    
    helix_cols = [c for c in df_all.columns if c.startswith("TM") and c.endswith("_buried_depth_A")]

    plot_df = df_all[["time_ns", "replica"] + helix_cols].copy()
    plot_df = plot_df.melt(id_vars=["time_ns", "replica"], var_name="Helix", value_name="Buried depth (Å)")
    plot_df["Helix"] = plot_df["Helix"].str.replace("_buried_depth_A", "", regex=False)

    sns.set_theme(style="whitegrid")
    
    # Média das réplicas com sombreamento de desvio padrão para cada hélice (hue="Helix")
    ax = sns.lineplot(data=plot_df, x="time_ns", y="Buried depth (Å)", hue="Helix", errorbar="sd", linewidth=1.5)

    plt.axhline(0, ls="--", lw=1, c="grey")
    plt.xlabel("Tempo (ns)")
    plt.ylabel("Profundidade de inserção (Å)")
    plt.title(f"Profundidade de inserção das Hélices-TM relativo ao plano das cabeças fosfolipídicas mais próximas — {system_name}")
    
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.02, 1), title="Hélice", borderaxespad=0.)
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def plot_helix_depth_to_upper_lower_seaborn(df_all, out_png):
    upper_cols = [c for c in df_all.columns if c.startswith("TM") and c.endswith("_dist_to_upper_A")]
    lower_cols = [c for c in df_all.columns if c.startswith("TM") and c.endswith("_dist_to_lower_A")]

    rows = []
    for col in upper_cols:
        helix = col.replace("_dist_to_upper_A", "")
        # Extraímos os valores mantendo a informação da réplica
        for _, row in df_all[["replica", col]].iterrows():
            rows.append({"Helix": helix, "Surface": "Upper", "Depth (Å)": row[col]})

    for col in lower_cols:
        helix = col.replace("_dist_to_lower_A", "")
        for _, row in df_all[["replica", col]].iterrows():
            rows.append({"Helix": helix, "Surface": "Lower", "Depth (Å)": row[col]})

    plot_df = pd.DataFrame(rows)

    sns.set_context("paper")
    sns.set_style("whitegrid", {"grid.color": "#FFFFFF"})
    plt.figure(figsize=(10, 4.5))
    
    # O Seaborn agrega os dados das réplicas e calcula o erro sozinho aqui
    ax = sns.barplot(data=plot_df, x="Helix", y="Depth (Å)", hue="Surface")

    plt.axhline(0, ls="--", lw=1, c="grey")
    
    plt.xlabel("Alfa-hélice transmembranar")
    plt.ylabel("Profundidade (Å)")
    plt.title(f"Profundidade média de inserção das Hélices-TM em relação ao plano das cabeças fosfolipídicas dos folhetos — {system_name}")
    plt.xticks(rotation=45)
    
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.02, 1), title="Folheto", borderaxespad=0.)
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def plot_per_residue_buried_depth_profile_seaborn(df_profile_all, system_color, out_png):
    sns.set_context("paper")
    sns.set_style("whitegrid", {"grid.color": "#FFFFFF"})
    plt.figure(figsize=(12, 4.5))
    
    # errorbar="sd" calcula o desvio padrão entre as réplicas automaticamente por resíduo
    sns.lineplot(data=df_profile_all, x="resid", y="mean_buried_depth_A", color=system_color, errorbar="sd", linewidth=2)

    plt.axhline(0, ls="--", lw=1, c="grey")
    plt.xlabel("Resíduo")
    plt.ylabel("Profundidade de inserção média (Å)")
    plt.title(f"Profundidade de inserção média dos resíduos em relação ao plano das cabeças fosfolipídicas da membrana — {system_name}")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def plot_per_residue_upper_lower_depth_profile_seaborn(df_profile_all, out_png):
    plot_df = df_profile_all[["resid", "replica", "mean_dist_to_upper_A", "mean_dist_to_lower_A"]].copy()
    plot_df = plot_df.melt(id_vars=["resid", "replica"], var_name="Surface", value_name="Mean depth (Å)")

    plot_df["Surface"] = plot_df["Surface"].replace({
        "mean_dist_to_upper_A": "Upper",
        "mean_dist_to_lower_A": "Lower"
    })

    sns.set_context("paper")
    sns.set_style("whitegrid", {"grid.color": "#FFFFFF"})
    plt.figure(figsize=(12, 4.5))
    
    # Plota a média dos resíduos com a banda de desvio padrão para Upper e Lower separadamente
    ax = sns.lineplot(data=plot_df, x="resid", y="Mean depth (Å)", hue="Surface", errorbar="sd", linewidth=2)

    plt.axhline(0, ls="--", lw=1, c="grey")
    plt.xlabel("Resíduo")
    plt.ylabel("Profundidade média (Å)")
    plt.title(f"Profundidade média dos resíduos em relação ao plano das cabeças fosfolipídicas da membrana — {system_name}")
    
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.02, 1), title="Folheto", borderaxespad=0.)
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()




##############
# Run the script
##############

#%%
# Run all replicas

# Dicionários para guardar os dados de cada réplica
all_insertion_dfs = []
all_headgroup_dfs = []
all_residue_profiles = []

# Carrega a referência uma única vez fora do loop
ref_u = mda.Universe(psf_path, pca_pdb_path)

for rep_name, traj_list in replicas.items():
    print(f"\n>>> Processando: {rep_name} <<<")
    
    # Carrega a trajetória da réplica atual (pega o primeiro arquivo da lista)
    u = mda.Universe(psf_path, traj_list[0])
    
    # 1. Alinhamento On-the-fly
    uA = apply_alignment_transform(u, ref_u, align_sel)
    
    # 2. Seleção de headgroups para ESTA réplica
    headgroup_atoms = get_membrane_headgroup_atoms(uA)
    
    # 3. Identificação de Hélices (Feito na Rep 1 ou em cada uma. Recomenda-se usar a mesma definição)
    if rep_name == "Rep. 1":
        print("Definindo intervalos de TM a partir da Réplica 1...")
        tm_ranges, tm_resids, helix_frac, z_mean, tm_mask = get_tm_ranges_from_dssp_and_membrane(
            uA, segid=segid, stride=tm_stride, helix_frac_cutoff=helix_frac_cutoff,
            z_cutoff_A=z_cutoff_A, min_len=min_tm_len, merge_gap=merge_gap, verbose=True
        )
    
    # 4. Cálculos frame-a-frame
    df_ins = compute_protein_and_helix_insertion_to_midplane(
        uA, protein_sel=protein_sel, tm_ranges=tm_ranges, headgroup_atoms=headgroup_atoms, stride=frame_stride
    )
    df_ins["replica"] = rep_name
    all_insertion_dfs.append(df_ins)
    
    df_hg = compute_protein_and_helix_depth_to_headgroups(
        uA, protein_sel=protein_sel, tm_ranges=tm_ranges, headgroup_atoms=headgroup_atoms, stride=frame_stride
    )
    df_hg["replica"] = rep_name
    all_headgroup_dfs.append(df_hg)
    
    df_res, _ = compute_per_residue_depth_to_headgroups(
        uA, protein_sel=protein_sel, headgroup_atoms=headgroup_atoms, stride=frame_stride
    )
    df_res["replica"] = rep_name
    all_residue_profiles.append(df_res)


# Concatenando os dados de todas as réplicas
df_insertion_all = pd.concat(all_insertion_dfs, ignore_index=True)
df_headgroup_all = pd.concat(all_headgroup_dfs, ignore_index=True)
df_residue_profile_all = pd.concat(all_residue_profiles, ignore_index=True)


#%%
# Save tables 
# Gerar resumos globais (combinando réplicas)
df_insertion_summary = summarize_protein_and_helix_insertion_to_midplane(df_insertion_all)
df_headgroup_summary = summarize_protein_and_helix_depth_to_headgroups(df_headgroup_all)

# Média por resíduo combinando as réplicas
df_residue_profile_mean = df_residue_profile_all.groupby(["resid", "resname"]).mean(numeric_only=True).reset_index()

# Salvar tabelas
df_insertion_all.to_csv(out_insertion_csv, index=False)
df_insertion_summary.to_csv(out_insertion_summary_csv, index=False)
df_headgroup_all.to_csv(out_headgroups_depths_csv, index=False)
df_headgroup_summary.to_csv(out_headgroups_summary_csv, index=False)
df_residue_profile_mean.to_csv(out_per_residue_csv, index=False)



#%%
# Keeping track
print("Variables ready for insertion-based plots:")
print("df_insertion_all (all replicas):", df_insertion_all.shape)
print("df_insertion_summary:", df_insertion_summary.shape)
print("tm_ranges:", tm_ranges)
# Mostra o tempo máximo de simulação baseado em uma única réplica
print("simulation time per replica (ns):", df_insertion_all["time_ns"].max())

print("\nVariables ready for headgroup-based plots:")
print("df_headgroup_all (all replicas):", df_headgroup_all.shape)
print("df_headgroup_summary:", df_headgroup_summary.shape)
print("df_residue_profile_all:", df_residue_profile_all.shape)
print("number of TM helices:", len(tm_ranges))
print("tm_ranges:", tm_ranges)
# Como agrupamos o df_residue_profile_mean por resíduo, o shape[0] dará o número exato de resíduos da proteína
print("number of protein residues in profile:", df_residue_profile_mean.shape[0])
print("simulation time per replica (ns):", df_headgroup_all["time_ns"].max())
print("\n########################################")


#%%
# Plot the Graphs
print("Plotting\n\n")

# Gráficos baseados em Inserção (Midplane)
plot_protein_insertion_seaborn(df_insertion_all, system_name, system_color, out_png=out_protein_insertion)
plot_helix_insertion_seaborn(df_insertion_all, system_name, out_png=out_helix_insertion)
plot_helix_mean_insertion_seaborn(df_insertion_summary, system_color, out_png=out_helix_mean_insertion)
plot_helix_insertion_boxplot_seaborn(df_insertion_all, system_color, out_png=out_helix_insertion_boxplot)

# Gráficos baseados em Headgroups (Planes)
plot_protein_buried_depth_seaborn(df_headgroup_all, system_color, out_png=out_protein_buried_depth)
plot_helix_buried_depth_seaborn(df_headgroup_all, out_png=out_helix_buried_depth)
plot_helix_depth_to_upper_lower_seaborn(df_headgroup_all, out_png=out_helix_depth_to_upper_lowe)

# Gráficos de Per-Residue Profiles
plot_per_residue_buried_depth_profile_seaborn(df_residue_profile_all, system_color, out_png=out_per_residue_buried_depth_profile)
plot_per_residue_upper_lower_depth_profile_seaborn(df_residue_profile_all, out_png=out_per_residue_upper_lower_depth_profile)

print(f"\nDone with Protein Insertion — {system_name}")
print(f"Outputs saved at {out_dir} as \"PI_[...]\"")

# %%
