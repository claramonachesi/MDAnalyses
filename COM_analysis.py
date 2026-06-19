"""
Análise da distância entre os centros de massa (COM)
da cavidade e do ligante
alinhamento da trajetória às hélices TM para retirar o noise da reotação e translação da hélices
"""
##############
# Define all
##############
print("######################################")
print("###Running Center of Mass analysis###")
print("######################################\n\n")
print("Imports, definning Variables and Functions\n\n")

#%%
# Imports

import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.analysis import rms
from MDAnalysis.lib.distances import distance_array
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from MDAnalysis.transformations import fit_rot_trans
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D


#%%
# Changable variables

# Set system infos
system_name = "LPC"
ligand_sel = "segid LPCA"
system_color = "#0c559f"
path_dcd = "/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses"

replicas = {
    "Rep. 1": [f"{path_dcd}/traj_lpc_nosolv-wi_rep1.dcd"],
    "Rep. 2": [f"{path_dcd}/traj_lpc_nosolv-wi_rep2.dcd"],
    "Rep. 3": [f"{path_dcd}/traj_lpc_nosolv-wi_rep3.dcd"]
}

# Reference desolv PSF
psf_path = f"{path_dcd}/system_lpc.psf"


# Output directory
out_dir = "/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses/out_analyses/"


#%%
# Set variables

# Cutoff
contact_cutoff_A = 4.5
max_heatmap_cols = 500

#cavity definition
cavity_resids = "16 17 126 130 133 134 150 153 154 157 207 210 211 214 215 218 219 249 252 253 255 256 257 259 260 262 310 311 314 315 318"
cavity_sel = f"segid PROA and resid {cavity_resids}"

# TM helices definition
tm_selection = "segid PROA and backbone and resid 44:64 114:136 149:170 179:201 211:228 240:267 312:330"

# Headgroups selection
lipid_heads_sel = ("(resname POPC PLPS DOPE PSPG SLPI POGL DSM and name P) or (resname CER2 CHL1 ERG and name O3)")

# Intrecellular resids
intracellular_sel = "segid PROA and resid 280:297"
#i used the helix that is laying on the membrane (same one used in heliquest)

# Handle simulation time correctly
timestep_fs = 2
dcdfreq = 5000
frame_dt_ns = timestep_fs * dcdfreq / 1e6   # 0.01 ns per frame
frame_dt_ps = frame_dt_ns * 1000.0          # 10 ps per frame

# Seaborn settings
sns.set_context("paper")
sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})

# Residue classes
residue_class = {
    # Nonpolar / hydrophobic
    "ALA": "apolar", "VAL": "apolar", "LEU": "apolar", "ILE": "apolar",
    "PRO": "apolar", "PHE": "apolar", "TRP": "apolar", "MET": "apolar",
    "GLY": "apolar",
    # CHARMM histidine variants (nonpolar when neutral)
    "HSE": "apolar", "HSD": "apolar",
    # Polar-uncharged
    "SER": "polar-sem-carga", "THR": "polar-sem-carga", "TYR": "polar-sem-carga",
    "CYS": "polar-sem-carga", "ASN": "polar-sem-carga", "GLN": "polar-sem-carga",
    # Charged
    "ASP": "polar-com-carga", "GLU": "polar-com-carga",
    "LYS": "polar-com-carga", "ARG": "polar-com-carga",
    "HIS": "polar-com-carga", "HSP": "polar-com-carga",   # HSP = doubly protonated HIS (charged)
}

# Colorblind-friendly palette for the three residue classes
class_colors = {
    "apolar":        "#E69F00",   # amber
    "polar-sem-carga": "#56B4E9",   # sky blue
    "polar-com-carga":         "#009E73",   # teal
    "desconhecido":         "#999999",   # neutral gray for non-standard residues
}

class_order = ["apolar", "polar-sem-carga", "polar-com-carga", "desconhecido"]


# Out Names
out_distance_timeseries = os.path.join(out_dir, f"COM_distance_vs_time_{system_name}.png")
out_distance_distribution = os.path.join(out_dir, f"COM_distance_distribution_{system_name}.png")
out_radial_axial = os.path.join(out_dir, f"COM_radial_vs_axial_bio_annotated_{system_name}.png")
out_ligand_rmsd = os.path.join(out_dir, f"COM_ligand_rmsd_vs_time_{system_name}.png")
out_contact_time = os.path.join(out_dir, f"COM_total_contacts_vs_time_heavy_sidechain_{system_name}.png")
out_contact_occ = os.path.join(out_dir, f"COM_contact_occupancy_by_residue_heavy_sidechain_{system_name}.png")
out_contact_heatmap = os.path.join(out_dir, f"COM_contact_heatmap_heavy_sidechain_{system_name}.png")
out_mean_min_distance = os.path.join(out_dir, f"COM_mean_min_distance_by_residue_heavy_sidechain_{system_name}.png")
out_median_min_distance = os.path.join(out_dir, f"COM_median_min_distance_by_residue_heavy_sidechain_{system_name}.png")
out_median_vs_mean = os.path.join(out_dir, f"COM_mean_vs_median_min_distance_by_residue_heavy_sidechain_{system_name}.png")

out_ligand_cavity_dist_csv = os.path.join(out_dir, f"COM_ligand_cavity_com_distance_tmfit_{system_name}")
out_ligand_rmsd_csv = os.path.join(out_dir, f"COM_ligand_rmsd_tmfit_{system_name}")
out_ligand_cavity_total_contacts_csv = os.path.join(out_dir, f"COM_ligand_cavity_total_contacts_heavy_sidechain_{system_name}")
out_ligand_cavity_contacts_by_res_csv = os.path.join(out_dir, f"COM_ligand_cavity_contacts_by_residue_heavy_sidechain_long_{system_name}")
out_ligand_cavity_contacts_occ_csv = os.path.join(out_dir, f"COM_ligand_cavity_contact_occupancy_heavy_sidechain_{system_name}")
out_ligand_mean_min_dist_csv = os.path.join(out_dir, f"COM_ligand_cavity_mean_min_distance_by_residue_heavy_sidechain_{system_name}")
out_ligand_median_min_dist_csv = os.path.join(out_dir, f"COM_ligand_cavity_median_min_distance_by_residue_heavy_sidechain_{system_name}")
out_ligand_mean_vs_median_dist_csv = os.path.join(out_dir, f"COM_ligand_cavity_mean_vs_median_min_distance_by_residue_heavy_sidechain_{system_name}")
out_contact_heatmap_csv = os.path.join(out_dir, f"COM_contact_heatmap_heavy_sidechain_matrix_{system_name}")

out_class_contact_time = os.path.join(out_dir, f"COM_class_contacts_vs_time_{system_name}.png")
out_class_heatmap = os.path.join(out_dir, f"COM_class_contact_heatmap_{system_name}.png")
out_class_occ_stacked = os.path.join(out_dir, f"COM_class_occupancy_stacked_{system_name}.png")
out_class_donut = os.path.join(out_dir, f"COM_class_contact_fraction_donut_{system_name}.png")


#%%
# Define Functions

def load_universe(psf_path, traj_list):
    u = mda.Universe(psf_path, *traj_list)
    ref_u = mda.Universe(psf_path, traj_list[0])
    ref_u.trajectory[0]
    return u, ref_u

def validate_replica_frame_count(u, replica_name, target_frames=40000):
    n_frames = len(u.trajectory)

    if n_frames < target_frames:
        raise ValueError(f"replica {replica_name} has less than {target_frames} frames")

    return min(n_frames, target_frames)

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

def get_selections(u):
    ligand = u.select_atoms(ligand_sel)
    cavity = u.select_atoms(cavity_sel)
    tm_atoms = u.select_atoms(tm_selection)
    lipid_heads = u.select_atoms(lipid_heads_sel)
    intracellular_atoms = u.select_atoms(intracellular_sel)

    ligand_contacts = u.select_atoms(f"({ligand_sel}) and not name H*")
    cavity_contacts = u.select_atoms(f"({cavity_sel}) and not name H* and not backbone and not name OXT")

    print("Ligand atoms:", ligand.n_atoms)
    print("Cavity atoms:", cavity.n_atoms)
    print("TM atoms for fit:", tm_atoms.n_atoms)
    print("Lipid head atoms:", lipid_heads.n_atoms)
    print("Ligand heavy atoms for contacts:", ligand_contacts.n_atoms)
    print("Cavity side-chain heavy atoms for contacts:", cavity_contacts.n_atoms)

    if ligand.n_atoms == 0:
        raise ValueError("Ligand selection is empty.")
    if cavity.n_atoms == 0:
        raise ValueError("Cavity selection is empty.")
    if tm_atoms.n_atoms == 0:
        raise ValueError("TM alignment selection is empty.")
    if lipid_heads.n_atoms == 0:
        raise ValueError("Lipid headgroup selection is empty.")
    if intracellular_atoms.n_atoms == 0:
        raise ValueError("Intracellular selection is empty.")
    if ligand_contacts.n_atoms == 0:
        raise ValueError("Ligand heavy-atom contact selection is empty.")
    if cavity_contacts.n_atoms == 0:
        raise ValueError("Cavity side-chain heavy-atom contact selection is empty.")

    return {
        "ligand": ligand,
        "cavity": cavity,
        "tm_atoms": tm_atoms,
        "lipid_heads": lipid_heads,
        "intracellular_atoms": intracellular_atoms,
        "ligand_contacts": ligand_contacts,
        "cavity_contacts": cavity_contacts,
    }


def align_and_get_membrane_reference(u, ref_u, sels):
    print("\nAligning trajectory to reference")
    u = apply_alignment_transform(u, ref_u, tm_selection)

    u.trajectory[0]

    z_center = sels["lipid_heads"].positions[:, 2].mean()
    z_ic = sels["intracellular_atoms"].center_of_mass()[2]

    upper_leaflet = sels["lipid_heads"].select_atoms(f"prop z > {z_center}")
    lower_leaflet = sels["lipid_heads"].select_atoms(f"prop z < {z_center}")

    print(f"Intracellular COM Z: {z_ic:.2f}")
    print(f"Membrane center (Z): {z_center:.2f}")
    print(f"Upper leaflet Z mean: {upper_leaflet.positions[:, 2].mean():.2f}")
    print(f"Lower leaflet Z mean: {lower_leaflet.positions[:, 2].mean():.2f}")

    if z_ic < z_center:
        sign = 1.0
    else:
        sign = -1.0

    intracellular_side_label = "Intracellular (-)"
    extracellular_side_label = "Extracellular (+)"

    return {
        "z_center": z_center,
        "z_ic": z_ic,
        "sign": sign,
        "intracellular_side_label": intracellular_side_label,
        "extracellular_side_label": extracellular_side_label,
    }

def add_basic_derived_quantities(df, membrane_ref):
    z_center = membrane_ref["z_center"]
    sign = membrane_ref["sign"]

    df = df.copy()

    df["axial_z_A"] = df["lig_z"] - df["cav_z"]

    df["radial_xy_A"] = np.sqrt(
        (df["lig_x"] - df["cav_x"])**2 +
        (df["lig_y"] - df["cav_y"])**2
    )

    df["lig_z_rel_mem"] = df["lig_z"] - z_center
    df["cav_z_rel_mem"] = df["cav_z"] - z_center
    df["axial_z_membrane"] = df["lig_z_rel_mem"] - df["cav_z_rel_mem"]

    # negative = intracellular ; positive = extracellular
    df["axial_z_bio_A"] = sign * df["lig_z_rel_mem"]

    return df

def run_com_analysis(u, sels, membrane_ref, replica_name, n_frames_to_use):
    ligand = sels["ligand"]
    cavity = sels["cavity"]

    results = []

    for ts in u.trajectory[:n_frames_to_use]:
        lig_com = ligand.center_of_mass(unwrap=True)
        cav_com = cavity.center_of_mass(unwrap=True)

        distance = np.linalg.norm(lig_com - cav_com)

        time_ns = ts.frame * frame_dt_ns
        time_ps = ts.frame * frame_dt_ps

        results.append({
            "replica": replica_name,
            "frame": ts.frame,
            "time_ps": time_ps,
            "time_ns": time_ns,
            "lig_x": lig_com[0],
            "lig_y": lig_com[1],
            "lig_z": lig_com[2],
            "cav_x": cav_com[0],
            "cav_y": cav_com[1],
            "cav_z": cav_com[2],
            "distance_A": distance,
        })

    df = pd.DataFrame(results)
    df = add_basic_derived_quantities(df, membrane_ref)
    return df


def run_rmsd_analysis(u, ref_u, replica_name, n_frames_to_use):
    R = rms.RMSD(
        u,
        ref_u,
        select=ligand_sel,
        ref_frame=0
    ).run()

    rmsd_arr = R.results.rmsd
    rmsd_frames = rmsd_arr[:, 0].astype(int)

    df_rmsd = pd.DataFrame({
        "replica": replica_name,
        "frame": rmsd_frames,
        "time_ns": rmsd_frames * frame_dt_ns,
        "time_ps": rmsd_frames * frame_dt_ps,
        "ligand_rmsd_A": rmsd_arr[:, 2]
    })
    df_rmsd = df_rmsd[df_rmsd["frame"] < n_frames_to_use].copy() # make sure there are 400 ns

    return df_rmsd


def run_contact_analysis(u, sels, replica_name, n_frames_to_use):
    ligand_contacts = sels["ligand_contacts"]
    cavity_contacts = sels["cavity_contacts"]

    cavity_residue_groups = []
    cavity_residue_labels = []

    for res in cavity_contacts.residues:
        res_atoms = res.atoms.select_atoms("not name H* and not backbone and not name OXT")
        if res_atoms.n_atoms > 0:
            cavity_residue_groups.append(res_atoms)
            cavity_residue_labels.append(f"{res.resname}{res.resid}")

    contact_records = []
    residue_contact_matrix = []

    for ts in u.trajectory[:n_frames_to_use]:
        lig_pos = ligand_contacts.positions
        box = ts.dimensions

        row_binary = []

        time_ns = ts.frame * frame_dt_ns
        time_ps = ts.frame * frame_dt_ps

        for res_group, res_label in zip(cavity_residue_groups, cavity_residue_labels):
            dmat = distance_array(lig_pos, res_group.positions, box=box)
            in_contact = np.any(dmat <= contact_cutoff_A)
            min_dist = float(np.min(dmat))

            row_binary.append(int(in_contact))

            contact_records.append({
                "replica": replica_name,
                "frame": ts.frame,
                "time_ps": time_ps,
                "time_ns": time_ns,
                "residue": res_label,
                "contact": int(in_contact),
                "min_distance_A": min_dist
            })

        residue_contact_matrix.append(row_binary)

    df_contacts = pd.DataFrame(contact_records)

    df_total_contacts = (
        df_contacts.groupby(["replica", "frame", "time_ps", "time_ns"], as_index=False)["contact"]
        .sum()
        .rename(columns={"contact": "n_contacts"})
    )

    df_occ = (
        df_contacts.groupby(["replica", "residue"], as_index=False)["contact"]
        .mean()
        .rename(columns={"contact": "occupancy"})
    )

    df_mean_min_dist = (
        df_contacts.groupby(["replica", "residue"], as_index=False)["min_distance_A"]
        .mean()
        .rename(columns={"min_distance_A": "mean_min_distance_A"})
    )

    df_median_min_dist = (
        df_contacts.groupby(["replica", "residue"], as_index=False)["min_distance_A"]
        .median()
        .rename(columns={"min_distance_A": "median_min_distance_A"})
    )

    df_mean_vs_median = pd.merge(
        df_mean_min_dist,
        df_median_min_dist,
        on=["replica", "residue"],
        how="inner"
    )

    heatmap_df = pd.DataFrame(
        np.array(residue_contact_matrix).T,
        index=cavity_residue_labels,
        columns=np.arange(len(residue_contact_matrix))
    )

    return {
        "df_contacts": df_contacts,
        "df_total_contacts": df_total_contacts,
        "df_occ": df_occ,
        "df_mean_min_dist": df_mean_min_dist,
        "df_median_min_dist": df_median_min_dist,
        "df_mean_vs_median": df_mean_vs_median,
        "heatmap_df": heatmap_df,
        "cavity_residue_labels": cavity_residue_labels,
    }


def analyze_replica(replica_name, traj_list):
    print(f"\n===== Running {replica_name} =====")

    u, ref_u = load_universe(psf_path, traj_list)
    n_frames_to_use = validate_replica_frame_count(u, replica_name, target_frames=40000) # make sure there are 400 ns

    sels = get_selections(u)
    membrane_ref = align_and_get_membrane_reference(u, ref_u, sels)

    df_com = run_com_analysis(u, sels, membrane_ref, replica_name, n_frames_to_use)
    df_rmsd = run_rmsd_analysis(u, ref_u, replica_name, n_frames_to_use)
    contact_results = run_contact_analysis(u, sels, replica_name, n_frames_to_use)

    print(f"\nFinished Running {replica_name}\n")
    return {
        "df_com": df_com,
        "df_rmsd": df_rmsd,
        "df_contacts": contact_results["df_contacts"],
        "df_total_contacts": contact_results["df_total_contacts"],
        "df_occ": contact_results["df_occ"],
        "df_mean_min_dist": contact_results["df_mean_min_dist"],
        "df_median_min_dist": contact_results["df_median_min_dist"],
        "df_mean_vs_median": contact_results["df_mean_vs_median"],
        "heatmap_df": contact_results["heatmap_df"],
        "cavity_residue_labels": contact_results["cavity_residue_labels"],
        "membrane_ref": membrane_ref,
    }

def save_replica_outputs(replica_name, results):
    results["df_com"].to_csv(f"{out_ligand_cavity_dist_csv}_{replica_name}.csv", index=False)
    results["df_rmsd"].to_csv(f"{out_ligand_rmsd_csv}_{replica_name}.csv", index=False)
    results["df_contacts"].to_csv(f"{out_ligand_cavity_contacts_by_res_csv}_{replica_name}.csv", index=False)
    results["df_total_contacts"].to_csv(f"{out_ligand_cavity_total_contacts_csv}_{replica_name}.csv", index=False)
    results["df_occ"].to_csv(f"{out_ligand_cavity_contacts_occ_csv}_{replica_name}.csv", index=False)
    results["df_mean_min_dist"].to_csv(f"{out_ligand_mean_min_dist_csv}_{replica_name}.csv", index=False)
    results["df_median_min_dist"].to_csv(f"{out_ligand_median_min_dist_csv}_{replica_name}.csv", index=False)
    results["df_mean_vs_median"].to_csv(f"{out_ligand_mean_vs_median_dist_csv}_{replica_name}.csv", index=False)
    results["heatmap_df"].to_csv(f"{out_contact_heatmap_csv}_{replica_name}.csv")

def aggregate_timeseries(replica_results, key, value_col):
    df_all = pd.concat([replica_results[r][key] for r in replica_results], ignore_index=True)

    df_summary = (
        df_all.groupby("time_ns", as_index=False)
        .agg(
            **{
                f"{value_col}_mean": (value_col, "mean"),
                f"{value_col}_sd": (value_col, "std"),
            }
        )
    )

    return df_all, df_summary

def aggregate_per_residue(replica_results, key, value_col):
    df_all = pd.concat([replica_results[r][key] for r in replica_results], ignore_index=True)

    df_summary = (
        df_all.groupby("residue", as_index=False)
        .agg(
            **{
                f"{value_col}_mean": (value_col, "mean"),
                f"{value_col}_sd": (value_col, "std"),
            }
        )
    )

    return df_all, df_summary

def aggregate_mean_vs_median(replica_results):
    df_all = pd.concat([replica_results[r]["df_mean_vs_median"] for r in replica_results], ignore_index=True)

    df_summary = (
        df_all.groupby("residue", as_index=False)
        .agg(
            mean_min_distance_A_mean=("mean_min_distance_A", "mean"),
            mean_min_distance_A_sd=("mean_min_distance_A", "std"),
            median_min_distance_A_mean=("median_min_distance_A", "mean"),
            median_min_distance_A_sd=("median_min_distance_A", "std"),
        )
    )

    return df_all, df_summary

def aggregate_heatmaps(replica_results):
    min_cols = min(replica_results[r]["heatmap_df"].shape[1] for r in replica_results)
    labels = replica_results[list(replica_results.keys())[0]]["cavity_residue_labels"]

    stack = []
    for rep in replica_results:
        hm = replica_results[rep]["heatmap_df"].iloc[:, :min_cols].values
        stack.append(hm)

    mean_heatmap = np.mean(np.stack(stack, axis=0), axis=0)

    mean_heatmap_df = pd.DataFrame(
        mean_heatmap,
        index=labels,
        columns=np.arange(min_cols)
    )

    return mean_heatmap_df


def save_aggregated_outputs(
    df_com_all, df_com_summary,
    df_rmsd_all, df_rmsd_summary,
    df_total_contacts_all, df_total_contacts_summary,
    df_occ_all, df_occ_summary,
    df_mean_min_all, df_mean_min_summary,
    df_median_min_all, df_median_min_summary,
    df_mean_vs_median_all, df_mean_vs_median_summary,
    mean_heatmap_df
):

    df_com_all.to_csv(f"{out_ligand_cavity_dist_csv}_ALLREPS.csv", index=False)
    df_com_summary.to_csv(f"{out_ligand_cavity_dist_csv}_tmfit_summary_ALLREPS.csv", index=False)

    df_rmsd_all.to_csv(f"{out_ligand_rmsd_csv}_ALLREPS.csv", index=False)
    df_rmsd_summary.to_csv(f"{out_ligand_rmsd_csv}_summary_ALLREPS.csv", index=False)

    df_total_contacts_all.to_csv(f"{out_ligand_cavity_total_contacts_csv}_ALLREPS.csv", index=False)
    df_total_contacts_summary.to_csv(f"{out_ligand_cavity_total_contacts_csv}_summary_ALLREPS.csv", index=False)

    df_occ_all.to_csv(f"{out_ligand_cavity_contacts_occ_csv}_ALLREPS.csv", index=False)
    df_occ_summary.to_csv(f"{out_ligand_cavity_contacts_occ_csv}_summary_ALLREPS.csv", index=False)

    df_mean_min_all.to_csv(f"{out_ligand_mean_min_dist_csv}_ALLREPS.csv", index=False)
    df_mean_min_summary.to_csv(f"{out_ligand_mean_min_dist_csv}_summary_ALLREPS.csv", index=False)

    df_median_min_all.to_csv(f"{out_ligand_median_min_dist_csv}_ALLREPS.csv", index=False)
    df_median_min_summary.to_csv(f"{out_ligand_median_min_dist_csv}_summary_ALLREPS.csv", index=False)

    df_mean_vs_median_all.to_csv(f"{out_ligand_mean_vs_median_dist_csv}_ALLREPS.csv", index=False)
    df_mean_vs_median_summary.to_csv(f"{out_ligand_mean_vs_median_dist_csv}_summary_ALLREPS.csv", index=False)

    mean_heatmap_df.to_csv(f"{out_contact_heatmap_csv}_ALLREPS.csv")


# Residue classification
#   Standard biochemistry 3-class scheme.
#   NOTE: CHARMM force fields use HSE/HSD/HSP for histidine protonation states.
#   If your system uses those variants, add them to RESIDUE_CLASS below.
def classify_residue(res_label):
    """
    Extract the 3-letter residue name from a label like 'SER253' or 'HSE130'
    and return its biochemical class.

    Returns 'desconhecido' for any residue not in RESIDUE_CLASS (e.g. non-standard
    or modified residues). These are kept in all plots with a neutral gray color
    so they are never silently dropped.
    """
    name = res_label.rstrip("0123456789")
    return residue_class.get(name, "desconhecido")



#%%
# Define Plotting Functions

def plot_timeseries_with_replicas(df_all, df_summary, value_col, ylabel, title, out_png):
    sns.set_context("paper")
    
    fig, ax = plt.subplots(figsize=(12, 5.5))

    replica_handles = []
    replica_labels = []


    for rep, rep_df in df_all.groupby("replica"):
        line, = ax.plot(
            rep_df["time_ns"],
            rep_df[value_col],
            color=system_color,
            alpha=0.25,
            linewidth=1.2,
            label=rep
        )
        replica_handles.append(line)
        replica_labels.append(rep)

    mean_line, = ax.plot(
        df_summary["time_ns"],
        df_summary[f"{value_col}_mean"],
        color=system_color,
        linewidth=2.15,
        label="Mean"
    )

    sd = df_summary[f"{value_col}_sd"].fillna(0.0)
    sd_patch = ax.fill_between(
        df_summary["time_ns"],
        df_summary[f"{value_col}_mean"] - sd,
        df_summary[f"{value_col}_mean"] + sd,
        color="#7e7e7e",
        alpha=0.15,
        label="± SD"
    )

    ax.set_xlabel("Tempo (ns)")
    ax.set_ylabel(ylabel, labelpad=10)
    ax.set_title(title)

    handles = replica_handles + [mean_line, sd_patch]
    labels = replica_labels + ["Mean", "± SD"]
    ax.legend(
        handles, labels,
        frameon=True,
        title="Séries",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0
    )
    fig.subplots_adjust(left=0.22, right=0.78)
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    # plt.show()


def plot_distance_distribution(df_all, out_png):
    sns.set_context("paper")
    
    fig, ax = plt.subplots(figsize=(8, 5))

    linestyles = ["--", "-.", ":"]
    replicas_sorted = sorted(df_all["replica"].unique())

    for ls, rep in zip(linestyles, replicas_sorted):
        rep_df = df_all[df_all["replica"] == rep]
        sns.kdeplot(
            data=rep_df,
            x="distance_A",
            ax=ax,
            color=system_color,
            linestyle=ls,
            alpha=0.85,
            linewidth=1.8,
            label=rep
            )

    sns.histplot(
        data=df_all,
        x="distance_A",
        bins=50,
        stat="density",
        kde=True,
        color=system_color,
        alpha=0.20,
        edgecolor=None,
        ax=ax
    )

    # Adicionar o KDE global à legenda
    handles, labels = ax.get_legend_handles_labels()
    kde_handle = Line2D([0], [0], color=system_color, linestyle="-", linewidth=1.8, alpha=0.85)
    handles = [kde_handle] + handles
    labels = ["KDE"] + labels


    ax.set_xlabel("Distância de COM ligante-cavidade (Å)")
    ax.set_ylabel("Densidade")
    ax.set_title("Distribuição das distâncias de COM ligante-cavidade")
    ax.legend(handles=handles, labels=labels, title="Séries")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    # plt.show()


def plot_radial_axial_by_replica(replica_results, out_png):
    sns.set_context("paper")
    
    n_rep = len(replica_results)
    fig, axes = plt.subplots(1, n_rep, figsize=(7 * n_rep, 6), sharey=True)

    if n_rep == 1:
        axes = [axes]

    for ax, rep in zip(axes, replica_results.keys()):
        df = replica_results[rep]["df_com"]
        membrane_ref = replica_results[rep]["membrane_ref"]

        norm = Normalize(vmin=df["time_ns"].min(), vmax=df["time_ns"].max())

        sns.scatterplot(
            data=df,
            x="radial_xy_A",
            y="axial_z_bio_A",
            hue=df["time_ns"],
            palette="viridis",
            hue_norm=norm,
            s=20,
            alpha=0.8,
            linewidth=0,
            legend=False,
            ax=ax
        )

        sm = ScalarMappable(norm=norm, cmap="viridis")
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label("Tempo (ns)")

        ax.axhline(0, color="black", linestyle="--", linewidth=1.2, alpha=0.9)

        ax.set_xlabel("Deslocamento radial no plano XY (Å)")
        ax.set_title(rep)

        if ax is axes[0]:
            ax.set_ylabel("Posição axial relativa ao centro da membrana (Å)")

        xmax = df["radial_xy_A"].max()
        ymin = df["axial_z_bio_A"].min()
        ymax = df["axial_z_bio_A"].max()
        ypad = 0.08 * (ymax - ymin if ymax > ymin else 1.0)

        ax.text(
            xmax * 0.98,
            ymax - ypad,
            membrane_ref["extracellular_side_label"],
            ha="right",
            va="top",
            fontsize=10
        )

        ax.text(
            xmax * 0.98,
            ymin + ypad,
            membrane_ref["intracellular_side_label"],
            ha="right",
            va="bottom",
            fontsize=10
        )

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    # plt.show()

def plot_per_residue_mean_sd(df_summary, mean_col, sd_col, xlabel, title, out_png, ascending=True):
    sns.set_context("paper")
    
    df_plot = df_summary.sort_values(mean_col, ascending=ascending).copy()

    means = df_plot[mean_col].to_numpy()
    sds = df_plot[sd_col].fillna(0.0).to_numpy()

    # If this is an occupancy plot, clip error bars to [0, 1]
    if "occupancy" in mean_col.lower():
        lower = np.maximum(0.0, means - sds)
        upper = np.minimum(1.0, means + sds)
        xerr = np.vstack([means - lower, upper - means])
    else:
        xerr = sds

    fig, ax = plt.subplots(figsize=(10, max(6, len(df_plot) * 0.22)))
    ax.barh(
        df_plot["residue"],
        means,
        xerr=xerr,
        color=system_color,
        error_kw={"elinewidth": 1.3, "capsize": 0}
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Resíduo da cavidade")
    ax.set_title(title)
    ax.tick_params(axis="y", labelsize=8)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    # plt.show()

def plot_mean_vs_median_mean_sd(df_summary, out_png):
    sns.set_context("paper")
    
    df_plot = df_summary.sort_values("mean_min_distance_A_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(11, max(6, len(df_plot) * 0.24)))

    y = np.arange(len(df_plot))
    h = 0.38

    ax.barh(
        y - h/2,
        df_plot["mean_min_distance_A_mean"],
        xerr=df_plot["mean_min_distance_A_sd"].fillna(0.0),
        height=h,
        color=system_color,
        label="Distância média mínima"
    )

    ax.barh(
        y + h/2,
        df_plot["median_min_distance_A_mean"],
        xerr=df_plot["median_min_distance_A_sd"].fillna(0.0),
        height=h,
        color=system_color,
        alpha=0.6,
        label="Distância mediana mínima"
    )

    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["residue"], fontsize=9)
    ax.set_xlabel("Distância (Å)")
    ax.set_ylabel("Resíduo da cavidade")
    ax.set_title("Distância média vs meadiana mínima entre ligante-resíduo")
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    # plt.show()


def plot_contact_heatmap(mean_heatmap_df, out_png):
    sns.set_context("paper")
    
    heatmap_df = mean_heatmap_df.copy()

    if heatmap_df.shape[1] > max_heatmap_cols:
        idx = np.linspace(0, heatmap_df.shape[1] - 1, max_heatmap_cols, dtype=int)
        heatmap_df = heatmap_df.iloc[:, idx]

    # Color map de system_color para o branco
    custom_cmap = LinearSegmentedColormap.from_list("sys_color", ["white", system_color])

    # Modifica o nome dos resíduos no eixo Y para incluir " -"
    heatmap_df.index = [f"{res} -" for res in heatmap_df.index]

    fig_w = max(12, heatmap_df.shape[1] * 0.03)
    fig_h = max(6, len(heatmap_df.index) * 0.25)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        heatmap_df,
        cmap=custom_cmap,
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Ocupância média de contato entre as réplicas"},
        ax=ax
    )

    # X-axis ticks every 10 ns (works correctly even after downsampling)
    times_ns = heatmap_df.columns.to_numpy() * frame_dt_ns
    tick_times = np.arange(10, times_ns[-1] + 10, 10)  # 10, 20, 30, ... ns
    tick_col_idx = [np.argmin(np.abs(times_ns - t)) for t in tick_times]
    tick_labels = [f"{times_ns[i]:.0f}" for i in tick_col_idx]

    ax.set_xticks(np.array(tick_col_idx) + 0.5)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Tempo (ns)")
    ax.set_ylabel("Resíduo da cavidade")
    ax.set_title(f"Heatmap de contatos ligante-resíduos\ncutoff = {contact_cutoff_A:.1f} Å")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    # plt.show()


# Residue-class analysis functions

def build_class_contact_timeseries(df_contacts_all):
    """
    Compute per-class contact counts over time, averaged across replicas.

    Input : df_contacts_all  — aggregated long-format contacts DataFrame
                               (columns: replica, frame, time_ns, residue, contact)
    Output: df_class_time    — long-format DataFrame with columns:
                               time_ns, residue_class, n_contacts_mean, n_contacts_sd
    """
    sns.set_context("paper")
    
    df = df_contacts_all.copy()
    df["residue_class"] = df["residue"].apply(classify_residue)

    # Sum contacts per (replica, frame, time_ns, class)
    df_per_rep = (
        df.groupby(["replica", "frame", "time_ns", "residue_class"], as_index=False)["contact"]
        .sum()
        .rename(columns={"contact": "n_contacts"})
    )

    # Average across replicas
    df_class_time = (
        df_per_rep.groupby(["time_ns", "residue_class"], as_index=False)
        .agg(
            n_contacts_mean=("n_contacts", "mean"),
            n_contacts_sd=("n_contacts", "std"),
        )
    )

    return df_class_time

def build_class_occupancy(df_occ_all):
    """
    Attach residue class to the per-residue occupancy table and average across replicas.

    Input : df_occ_all   — aggregated occupancy DataFrame
                           (columns: replica, residue, occupancy)
    Output: df_class_occ — DataFrame with columns:
                           residue, residue_class, occupancy_mean
                           sorted by class order then occupancy descending
    """
    sns.set_context("paper")
    
    df = df_occ_all.copy()
    df["residue_class"] = df["residue"].apply(classify_residue)

    df_class_occ = (
        df.groupby(["residue", "residue_class"], as_index=False)["occupancy"]
        .mean()
        .rename(columns={"occupancy": "occupancy_mean"})
    )

    # Sort: class order first, then occupancy descending within each class
    class_order_map = {c: i for i, c in enumerate(class_order)}
    df_class_occ["_class_rank"] = df_class_occ["residue_class"].map(class_order_map).fillna(len(class_order))
    df_class_occ = (
        df_class_occ
        .sort_values(["_class_rank", "occupancy_mean"], ascending=[True, False])
        .drop(columns="_class_rank")
        .reset_index(drop=True)
    )

    return df_class_occ

def build_class_fraction(df_class_occ):
    """
    Compute the fraction of total contact weight attributable to each residue class.

    Input : df_class_occ   — output of build_class_occupancy
    Output: df_frac        — DataFrame with columns: residue_class, fraction
    """
    sns.set_context("paper")
    
    df_frac = (
        df_class_occ.groupby("residue_class", as_index=False)["occupancy_mean"]
        .sum()
        .rename(columns={"occupancy_mean": "total_weight"})
    )
    total = df_frac["total_weight"].sum()
    df_frac["fraction"] = df_frac["total_weight"] / total if total > 0 else 0.0

    # Enforce display order
    class_order_map = {c: i for i, c in enumerate(class_order)}
    df_frac["_rank"] = df_frac["residue_class"].map(class_order_map).fillna(len(class_order))
    df_frac = df_frac.sort_values("_rank").drop(columns="_rank").reset_index(drop=True)

    return df_frac


# Residue-class plotting functions

def plot_class_contact_timeseries(df_class_time, out_png):
    """
    Time series of contacts split by residue class (nonpolar / polar-uncharged / charged).
    Each class gets its own line with +/- SD shading.
    """
    sns.set_context("paper")
    
    fig, ax = plt.subplots(figsize=(12, 5.5))

    present_classes = df_class_time["residue_class"].unique()
    ordered_classes = [c for c in class_order if c in present_classes]

    for cls in ordered_classes:
        sub = df_class_time[df_class_time["residue_class"] == cls].sort_values("time_ns")
        color = class_colors[cls]
        sd = sub["n_contacts_sd"].fillna(0.0)

        ax.plot(sub["time_ns"], sub["n_contacts_mean"],
                color=color, linewidth=2, label=cls)
        ax.fill_between(
            sub["time_ns"],
            sub["n_contacts_mean"] - sd,
            sub["n_contacts_mean"] + sd,
            color=color, alpha=0.18
        )

    ax.set_xlabel("Tempo (ns)")
    ax.set_ylabel(f"Quantidade de resíduos em contato\n(<= {contact_cutoff_A:.1f} Å)", labelpad=10)
    ax.set_title("Contatos do ligante ao longo do tempo por classe de resíduo")
    ax.legend(
        title="Classe de resíduo",
        frameon=True,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0
    )
    fig.subplots_adjust(right=0.78)
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    # plt.show()


def plot_class_heatmap(mean_heatmap_df, out_png):
    """
    Contact heatmap with residues reordered by class (nonpolar -> polar-uncharged -> charged)
    and a color-coded row sidebar indicating the class of each residue.
    """
    sns.set_context("paper")
    
    heatmap_df = mean_heatmap_df.copy()

    # Color map de system_color para o branco
    custom_cmap = LinearSegmentedColormap.from_list("sys_color", ["white", system_color])
    
    # Downsample columns if needed
    if heatmap_df.shape[1] > max_heatmap_cols:
        idx = np.linspace(0, heatmap_df.shape[1] - 1, max_heatmap_cols, dtype=int)
        heatmap_df = heatmap_df.iloc[:, idx]

    # Build row-class series and reorder rows
    row_classes = pd.Series(
        {label: classify_residue(label) for label in heatmap_df.index},
        name="residue_class"
    )
    # class_order_map = {c: i for i, c in enumerate(class_order)}
    # row_order = row_classes.map(class_order_map).fillna(len(class_order)).sort_values().index
    # heatmap_df = heatmap_df.loc[row_order]
    # row_classes = row_classes.loc[row_order]

    # Row colors for the sidebar
    row_colors = row_classes.map(class_colors).fillna(class_colors["desconhecido"])

    g = sns.clustermap(
        heatmap_df,
        row_cluster=False,
        col_cluster=False,
        row_colors=row_colors,
        cmap=custom_cmap,
        vmin=0, # mínimo e máximo do valor da escala (0 a 1)
        vmax=1,
        cbar_kws={"label": "Ocupância média de contatos entre as réplicas"},
        cbar_pos=(1.02, 0.3, 0.02, 0.4),        # (left, bottom, width, height) — right side
        figsize=(max(12, heatmap_df.shape[1] * 0.03), max(6, len(heatmap_df.index) * 0.28)),
        yticklabels=True,
        xticklabels=True,
    )

    # Remove the "residue_class" label under the sidebar
    g.ax_row_colors.set_xlabel("")
    g.ax_row_colors.set_xticklabels([])

    # Reduce x-axis tick density so numbers don't overlap
    # X-axis ticks as time in ns
    # X-axis ticks every 10 ns (works correctly even after downsampling)
    times_ns = heatmap_df.columns.to_numpy() * frame_dt_ns
    tick_times = np.arange(10, times_ns[-1] + 10, 10)  # 10, 20, 30, ... ns
    tick_col_idx = [np.argmin(np.abs(times_ns - t)) for t in tick_times]
    tick_labels = [f"{times_ns[i]:.0f}" for i in tick_col_idx]
    g.ax_heatmap.set_xticks(np.array(tick_col_idx) + 0.5)
    g.ax_heatmap.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    
    # # Smaller residue name font
    # g.ax_heatmap.set_yticklabels(
    #     g.ax_heatmap.get_yticklabels(), fontsize=7
    # )
 
    g.ax_heatmap.set_xlabel("Tempo (ns)")
    g.ax_heatmap.set_ylabel("Resíduos da cavidade")
    g.fig.suptitle(
        f"Heatmap de contatos ligante-resíduos por classe\ncutoff = {contact_cutoff_A:.1f} Å",
        y=1.01
    )

    # Add class legend below the heatmap
    legend_patches = [
        mpatches.Patch(color=class_colors[c], label=c)
        for c in class_order
        if c in row_classes.values
    ]
    g.fig.legend(
        handles=legend_patches,
        title="Classe de resíduos",
        loc="lower center",
        ncol=len(legend_patches),
        bbox_to_anchor=(0.5, -0.03),
        frameon=True,
    )

    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    # plt.show()


def plot_class_occupancy_stacked(df_class_occ, out_png):
    """
    Horizontal stacked bar chart of per-residue contact occupancy,
    colored by residue class. Residues sorted by total occupancy descending.
    """
    sns.set_context("paper")
    
    # Pivot to wide format: rows = residues, columns = classes
    df_pivot = df_class_occ.pivot_table(
        index="residue", columns="residue_class", values="occupancy_mean", fill_value=0.0
    )

    # Sort residues by total occupancy descending
    df_pivot["_total"] = df_pivot.sum(axis=1)
    df_pivot = df_pivot.sort_values("_total", ascending=True).drop(columns="_total")

    # Keep only classes that are present, in canonical order
    present_classes = [c for c in class_order if c in df_pivot.columns]
    df_pivot = df_pivot[present_classes]

    fig, ax = plt.subplots(figsize=(10, max(6, len(df_pivot) * 0.26)))

    left = np.zeros(len(df_pivot))
    for cls in present_classes:
        vals = df_pivot[cls].to_numpy()
        ax.barh(
            df_pivot.index,
            vals,
            left=left,
            color=class_colors[cls],
            alpha=0.88,
            label=cls,
            edgecolor="none"
        )
        left += vals

    ax.set_xlabel("Ocupância de contatos")
    ax.set_ylabel("Resíduo da cavidade")
    ax.set_title(
        f"Ocupância de contatos de resíduos por classe de resíduos\ncutoff = {contact_cutoff_A:.1f} Å"
    )
    ax.set_xlim(0, 1)
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(
        title="Classe de resíduo",
        frameon=True,
        loc="lower right",
    )

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    # plt.show()


def plot_class_donut(df_class_frac, out_png):
    """
    Donut chart showing the overall fraction of contact weight
    attributable to each residue class, averaged across replicas.
    """
    sns.set_context("paper")
    
    present = df_class_frac[df_class_frac["fraction"] > 0].copy()
    colors  = present["residue_class"].map(class_colors).tolist()
    labels  = [
        f"{row['residue_class']}\n{row['fraction']*100:.1f}%"
        for _, row in present.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(7, 7))
    wedges, _ = ax.pie(
        present["fraction"],
        colors=colors,
        startangle=90,
        wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 1.5},
    )

    ax.legend(
        wedges,
        labels,
        title="Classe de resíduos",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=True,
    )

    ax.set_title("Frações de contatos para cada classe de resíduo")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    # plt.show()





##############
# Run the script
##############

#%%
# Run all replicas analyses

replica_results = {}

print("Starting Replicas Analyses\n\n")
for replica_name, traj_list in replicas.items():
    results = analyze_replica(replica_name, traj_list)
    replica_results[replica_name] = results
    save_replica_outputs(replica_name, results)
print("\n\nFinished Replicas Analyses\n\n")

print("Aggregating\n\n")
# Aggregate
df_com_all, df_com_summary = aggregate_timeseries(replica_results, "df_com", "distance_A")
df_rmsd_all, df_rmsd_summary = aggregate_timeseries(replica_results, "df_rmsd", "ligand_rmsd_A")
df_total_contacts_all, df_total_contacts_summary = aggregate_timeseries(replica_results, "df_total_contacts", "n_contacts")

df_occ_all, df_occ_summary = aggregate_per_residue(replica_results, "df_occ", "occupancy")
df_mean_min_all, df_mean_min_summary = aggregate_per_residue(replica_results, "df_mean_min_dist", "mean_min_distance_A")
df_median_min_all, df_median_min_summary = aggregate_per_residue(replica_results, "df_median_min_dist", "median_min_distance_A")
df_mean_vs_median_all, df_mean_vs_median_summary = aggregate_mean_vs_median(replica_results)

mean_heatmap_df = aggregate_heatmaps(replica_results)

save_aggregated_outputs(
    df_com_all, df_com_summary,
    df_rmsd_all, df_rmsd_summary,
    df_total_contacts_all, df_total_contacts_summary,
    df_occ_all, df_occ_summary,
    df_mean_min_all, df_mean_min_summary,
    df_median_min_all, df_median_min_summary,
    df_mean_vs_median_all, df_mean_vs_median_summary,
    mean_heatmap_df
)

print("COM time range (ns):", df_com_all["time_ns"].min(), df_com_all["time_ns"].max())
print("RMSD time range (ns):", df_rmsd_all["time_ns"].min(), df_rmsd_all["time_ns"].max())
print("Contacts time range (ns):", df_total_contacts_all["time_ns"].min(), df_total_contacts_all["time_ns"].max())

#%%
print("\nResidue-class contact analysis")

df_contacts_all = pd.concat(
    [replica_results[r]["df_contacts"] for r in replica_results], ignore_index=True
)

df_class_time = build_class_contact_timeseries(df_contacts_all)
df_class_occ  = build_class_occupancy(df_occ_all)
df_class_frac = build_class_fraction(df_class_occ)


#%%
# Plot the Graphs
print("Plotting")

plot_timeseries_with_replicas(
    df_com_all,
    df_com_summary,
    value_col="distance_A",
    ylabel="Distância de COM ligante-cavidade (Å)",
    title="Distância de COM ligante-cavidade ao longo do tempo",
    out_png=out_distance_timeseries
)

plot_distance_distribution(
    df_com_all,
    out_png=out_distance_distribution
)

plot_radial_axial_by_replica(
    replica_results,
    out_png=out_radial_axial
)

plot_timeseries_with_replicas(
    df_rmsd_all,
    df_rmsd_summary,
    value_col="ligand_rmsd_A",
    ylabel="RMSD do ligante (Å)",
    title="RMSD do ligante relativo à pose inicial",
    out_png=out_ligand_rmsd
)

plot_timeseries_with_replicas(
    df_total_contacts_all,
    df_total_contacts_summary,
    value_col="n_contacts",
    ylabel=f"Quantidade de resíduos da cavidade\nem contato (<= {contact_cutoff_A:.1f} Å)",
    title="Contatos ligante-cavidade ao longo do tempo",
    out_png=out_contact_time
)

plot_per_residue_mean_sd(
    df_occ_summary,
    mean_col="occupancy_mean",
    sd_col="occupancy_sd",
    xlabel="Ocupância de contatos",
    title=f"Ocupância de contatos de resíduos\ncutoff = {contact_cutoff_A:.1f} Å",
    out_png=out_contact_occ,
    ascending=True
)

plot_contact_heatmap(
    mean_heatmap_df,
    out_png=out_contact_heatmap
)

plot_per_residue_mean_sd(
    df_mean_min_summary,
    mean_col="mean_min_distance_A_mean",
    sd_col="mean_min_distance_A_sd",
    xlabel="Distância média mínima entre átomos pesados (Å)",
    title="Distância média mínima entre ligante-resíduos",
    out_png=out_mean_min_distance,
    ascending=True
)

plot_per_residue_mean_sd(
    df_median_min_summary,
    mean_col="median_min_distance_A_mean",
    sd_col="median_min_distance_A_sd",
    xlabel="Distância mediana mínima entre átomos pesados (Å)",
    title=f"Distância mediana mínima entre ligante-resíduos — {system_name}",
    out_png=out_median_min_distance,
    ascending=True
)

plot_mean_vs_median_mean_sd(
    df_mean_vs_median_summary,
    out_png=out_median_vs_mean
)

plot_class_contact_timeseries(df_class_time,  out_class_contact_time)
plot_class_heatmap(mean_heatmap_df,           out_class_heatmap)
plot_class_occupancy_stacked(df_class_occ,    out_class_occ_stacked)
plot_class_donut(df_class_frac,               out_class_donut)


print(f"\nDone with Center of Mass — {system_name}")
print(f"Outputs saved at {out_dir} as \"COM_[...]\"")
