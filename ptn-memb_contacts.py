"""
Análise de contatos poroteína-membrana
"""

##############
# Define all
##############
print("################################################")
print("###Running Protein-Membrane Contacts analysis###")
print("################################################\n\n")
print("Imports, definning Variables and Functions\n\n")

#%%
# Imports

import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.transformations import fit_rot_trans
from MDAnalysis.lib.distances import capped_distance   # fast PBC-aware distance computation
from lipyphilic import AssignLeaflets  # leaflet classification
from scipy import stats as scipy_stats                 # used for leaflet mode across frames
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors
from matplotlib.patches import Patch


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

# Reference PDB (last minimization frame) 
ref_pdb_path = f"{path_dcd}/lastframe_min_apo_nosolv.pdb"


# Output directory
out_dir = f"{path_dcd}/out_analyses/"


#%%
# Set variables

# Build eference
ref_u = mda.Universe(psf_path, ref_pdb_path, format='XPDB')
ref_u.trajectory[0]  # ensure it’s positioned

# Set protein selections
segid = "PROA"
align_sel = f"segid {segid} and protein and backbone"
ca_sel = f"segid {segid} and protein and name CA"
prot_sel = f"segid {segid} and protein"

# All membrane components
all_lipids = ["CHL1","SLPI","DSM","ERG","POPC","PLPS","DOPE","PSPG","CER2","POGL"]
# Phospholipids 
phospholipids = ["POPC","PLPS","DOPE","PSPG","SLPI", "POGL"]
# LiPyPhilic leaflet selection
# Selects one representative heavy atom per lipid for the leaflet classifier.
# Phospholipids and DSM/POGL use their phosphate (P); sterols and ceramide use O3.
leaflet_sel = (f"(resname {' '.join(phospholipids)} DSM POGL and name P) or (resname CHL1 ERG CER2 and name O3)")
# Headgroup heavy-atom names per lipid type (CHARMM36 naming)
# IMPORTANT: verify these against your actual PSF with:
#   u.select_atoms("resname POPC").residues[0].atoms.names
# Tail atoms = all heavy atoms (not H*) in the residue NOT in this list.
headgroup_atoms = {
    # PC: phosphocholine head + glycerol backbone + ester oxygens
    "POPC": ["P","O11","O12","O13","O14","N",
             "C11","C12","C13","C14","C15",
             "C1","C2","C3","O21","O22","O31","O32"],
    # PE: phosphoethanolamine (no choline methyl groups)
    "DOPE": ["P","O11","O12","O13","O14","N",
             "C11","C12","C13",
             "C1","C2","C3","O21","O22","O31","O32"],
    # PS: phosphoserine (extra carboxyl oxygens OC1-OC3)
    "PLPS": ["P","O11","O12","O13","O14","N",
             "C11","C12","C13",
             "C1","C2","C3","O21","O22","O31","O32",
             "OC1","OC2","OC3"],
    # PG: phosphoglycerol head (no N; glycerol head = C11-C13, OC1-OC3)
    "PSPG": ["P","O11","O12","O13","O14",
             "C11","C12","C13",
             "C1","C2","C3","O21","O22","O31","O32",
             "OC1","OC2","OC3"],
    # SM: sphingomyelin — phosphocholine + sphingosine C1-C2 + C3-OH
    "SLPI": ["P","O11","O12","O13","O14","N",
             "C11","C12","C13","C14","C15",
             "C1","C2","O3"],
    # DSM: dihydrosphingomyelin — same headgroup as SM
    "DSM":  ["P","O11","O12","O13","O14","N",
             "C11","C12","C13","C14","C15",
             "C1","C2","O3"],
    # POGL: phosphatidylglycerol — same as PSPG head layout
    "POGL": ["P","O11","O12","O13","O14",
             "C11","C12","C13",
             "C1","C2","C3","O21","O22","O31","O32",
             "OC1","OC2","OC3"],
    # Sterols: only the hydroxyl oxygen is the "headgroup"
    "CHL1": ["O3"],
    "ERG":  ["O3"],
    # Ceramide: amide N + C1 hydroxyl + C2 + C2 hydroxyl
    "CER2": ["N","O1","C1","C2","O2"],
}

# Intra and extracelular residues
ec_selection = "segid PROA and resid 62:110"
ic_selection1 = "segid PROA and resid 1:28"
ic_selection2 = "segid PROA and resid 266:303"

# TM helix residue ranges (for alignment)
tm_selection = "segid PROA and backbone and resid 44:64 114:136 149:170 179:201 211:228 240:261 312:330"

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
    # Charged Positive
    "LYS": "polar-positivo", "ARG": "polar-positivo",
    "HIS": "polar-positivo", "HSP": "polar-positivo",   # HSP = doubly protonated HIS (charged)
    # Charged Negative
    "ASP": "polar-negativo", "GLU": "polar-negativo",
}

# Contact analysis parameters
direct_cutoff = 4.5   # Å  — direct contact
near_cutoff    = 6.0   # Å  — near-contact ceiling (exclusive with direct)
max_frames     = 40000 # Only analyse the first 40 000 frames per replica

# Sliding-window parameters (contact persistence plot)
window_size    = 1000  # frames (= 10 ns at 10 ps/frame)
window_step    = 200   # frames between window starts
top_n_residues = 10    # Number of top residues shown in persistence plot

# Physicochemical class colours (used in bar/breakdown plots)
class_colors = {
    "apolar":                "#A0A0A0",
    "polar-sem-carga":          "#5BB4D9",
    "positivamente-carregado":  "#E84040",
    "negativamente-carregado":  "#4040E8",
}

# Protein regions to analyse
protein_regions = {
    "Extracelular":   ec_selection,
    "Intracelular - braço da cavidade": ic_selection1,
    "Intracelular - alfa-hélice": ic_selection2,
}

# Handling simulation time
timestep_fs = 2
dcdfreq = 5000
frame_dt_ns = timestep_fs * dcdfreq / 1e6   # 0.01 ns per frame
frame_dt_ps = frame_dt_ns * 1000.0          # 10 ps per frame

# Seaborn
sns.set_context("paper")
sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})

# Out Names
out_plot1  = os.path.join(out_dir, f"PM_01_residue_profile_{system_name}.png")
out_plot2  = os.path.join(out_dir, f"PM_02_heatmap_{system_name}.png")
out_plot3  = os.path.join(out_dir, f"PM_03_residue_bar_{system_name}.png")
out_plot4  = os.path.join(out_dir, f"PM_04_lipidtype_bar_{system_name}.png")
out_plot5  = os.path.join(out_dir, f"PM_05_timeseries_{system_name}.png")
out_plot6  = os.path.join(out_dir, f"PM_06_class_breakdown_{system_name}.png")
out_plot7  = os.path.join(out_dir, f"PM_07_z_position_{system_name}.png")
out_plot8  = os.path.join(out_dir, f"PM_08_persistence_{system_name}.png")

out_csv    = os.path.join(out_dir, f"PM_contacts_{system_name}.csv")
out_ts_csv = os.path.join(out_dir, f"PM_timeseries_{system_name}.csv")
out_z_csv  = os.path.join(out_dir, f"PM_zposition_{system_name}.csv")


#%%
# Define functions

def assign_leaflets_replica(u, leaflet_sel, max_frames):
    """
    Run LiPyPhilic AssignLeaflets for the first max_frames of the trajectory.

    Returns
    -------
    leaflet_results : np.ndarray, shape [n_head_atoms, n_frames]
        Leaflet assignment per lipid (one row per head atom) per frame.
        Values: 1 = upper leaflet, -1 = lower leaflet, 0 = midplane.
    head_resids : np.ndarray, shape [n_head_atoms]
        Residue ID of each row in leaflet_results.
    leaflet_labels : dict  {resid: "upper" | "lower" | "midplane"}
        Most-common leaflet across frames (mode). Used for per-lipid labelling
        in the contact DataFrame.
    """
    head_ag = u.select_atoms(leaflet_sel)
    head_resids = head_ag.resids.copy()

    leaflets = AssignLeaflets(universe=u, lipid_sel=leaflet_sel)
    leaflets.run(start=0, stop=max_frames, step=1, verbose=False)

    # leaflets.results.leaflets: shape [n_head_atoms, n_frames]
    leaflet_results = leaflets.results.leaflets  

    # Modal leaflet (across frames) for each lipid — robust to rare flip-flop
    mode_vals = scipy_stats.mode(leaflet_results, axis=1).mode.flatten()
    leaflet_labels = {
        resid: ("upper" if m == 1 else "lower" if m == -1 else "midplane")
        for resid, m in zip(head_resids, mode_vals)
    }

    return leaflet_results, head_resids, leaflet_labels

def build_analysis_groups(u, all_lipids, headgroup_atoms_dict, protein_regions, residue_class):
    """
    Pre-build all AtomGroups and index arrays needed for the frame loop.
    Doing this once outside the loop avoids repeated string-based selections.

    Returns
    -------
    prot_ag : AtomGroup — all heavy atoms of the protein residues in the
              combined region selections (no H).
    prot_res_info : list of dicts with keys resid, resname, region, res_class, res_idx.
    prot_atom_to_res : np.ndarray [n_prot_atoms] — maps each atom in prot_ag
                       to its index in prot_res_info.

    hg_ag   : AtomGroup — headgroup heavy atoms for all lipid residues.
    tail_ag : AtomGroup — tail heavy atoms for all lipid residues.
    lip_res_info : list of dicts with keys lipid_resid, lipid_resname.
    hg_atom_to_lip   : np.ndarray [n_hg_atoms]   — maps each hg atom to its
                        index in lip_res_info.
    tail_atom_to_lip : np.ndarray [n_tail_atoms]  — maps each tail atom.

    ca_ag : AtomGroup — CA atoms of the protein residues (for Z analysis).
    phos_ag : AtomGroup — all phosphate (P) atoms in the membrane
              (upper leaflet reference for Z calculation).
    """
    # ── Protein ──────────────────────────────────────────────────────────────
    prot_atoms_list = []
    prot_res_info   = []
    prot_atom_to_res = []

    for region_name, sel_str in protein_regions.items():
        region_ag = u.select_atoms(sel_str)
        for res in region_ag.residues:
            res_heavy = res.atoms.select_atoms("not name H*")
            if res_heavy.n_atoms == 0:
                continue
            res_class = residue_class.get(res.resname, "desconhecido")
            res_idx = len(prot_res_info)
            prot_res_info.append({
                "resid":     res.resid,
                "resname":   res.resname,
                "region":    region_name,
                "res_class": res_class,
                "res_idx":   res_idx,
            })
            prot_atoms_list.append(res_heavy)
            prot_atom_to_res.extend([res_idx] * res_heavy.n_atoms)

    prot_ag = sum(prot_atoms_list)  # mda concatenation
    prot_atom_to_res = np.array(prot_atom_to_res, dtype=np.int32)

    # CA atoms for Z-position analysis (one per residue, same order as prot_res_info)
    ca_list = []
    for info in prot_res_info:
        ca = u.select_atoms(f"resid {info['resid']} and name CA")
        ca_list.append(ca[0] if ca.n_atoms > 0 else None)

    ca_ag = u.select_atoms(
        "(" + " or ".join(f"resid {i['resid']}" for i in prot_res_info) + ") and name CA"
    )

    # ── Lipids ───────────────────────────────────────────────────────────────
    hg_atoms_list    = []
    tail_atoms_list  = []
    lip_res_info     = []
    hg_atom_to_lip   = []
    tail_atom_to_lip = []

    lipid_ag = u.select_atoms("resname " + " ".join(all_lipids))

    for res in lipid_ag.residues:
        resname = res.resname
        hg_names = headgroup_atoms_dict.get(resname, [])
        if not hg_names:
            # Lipid type not in dict — skip with a warning (fix dict if needed)
            print(f"  WARNING: no headgroup atoms defined for {resname}, skipping.")
            continue

        lip_idx = len(lip_res_info)
        lip_res_info.append({
            "lipid_resid":   res.resid,
            "lipid_resname": resname,
        })

        # Headgroup: atoms whose name is in hg_names, no hydrogens
        hg_sel = res.atoms.select_atoms(
            f"name {' '.join(hg_names)} and not name H*"
        )
        # Tail: all heavy atoms NOT in headgroup name list
        tail_sel = res.atoms.select_atoms(
            "not name " + " ".join(hg_names) + " and not name H*"
        )

        if hg_sel.n_atoms > 0:
            hg_atoms_list.append(hg_sel)
            hg_atom_to_lip.extend([lip_idx] * hg_sel.n_atoms)
        if tail_sel.n_atoms > 0:
            tail_atoms_list.append(tail_sel)
            tail_atom_to_lip.extend([lip_idx] * tail_sel.n_atoms)

    hg_ag   = sum(hg_atoms_list)
    tail_ag = sum(tail_atoms_list)
    hg_atom_to_lip   = np.array(hg_atom_to_lip,   dtype=np.int32)
    tail_atom_to_lip = np.array(tail_atom_to_lip, dtype=np.int32)

    # Phosphate atoms for membrane Z reference (phospholipids + DSM + POGL)
    phos_ag = u.select_atoms(
        f"resname {' '.join(phospholipids)} DSM POGL and name P"
    )

    return (prot_ag, prot_res_info, prot_atom_to_res, ca_ag,
            hg_ag, tail_ag, lip_res_info, hg_atom_to_lip, tail_atom_to_lip,
            phos_ag)

def _accumulate_contacts(prot_pos, lipid_pos, box,
                          prot_atom_to_res, lip_atom_to_lip,
                          n_pres, n_lres,
                          direct_count, near_count,
                          per_frame_res_row,
                          direct_cutoff, near_cutoff):
    """
    For one frame and one lipid part (hg or tail):
    - Find atom pairs within near_cutoff (PBC-aware).
    - Collapse to per-(residue, lipid) minimum distances.
    - Increment direct_count or near_count accordingly.
    - Mark per_frame_res_row (bool array [n_pres]) for any-contact tracking.

    Modifies direct_count, near_count, and per_frame_res_row in place.
    """
    if lipid_pos.shape[0] == 0:
        return

    pairs, dists = capped_distance(
        prot_pos, lipid_pos,
        max_cutoff=near_cutoff,
        min_cutoff=0.0,
        box=box,
        return_distances=True,
    )

    if len(pairs) == 0:
        return

    # Map atom indices → residue/lipid indices
    p_res_idx = prot_atom_to_res[pairs[:, 0]]
    l_lip_idx = lip_atom_to_lip[pairs[:, 1]]

    # Minimum distance per (protein residue, lipid residue) pair
    # Use np.minimum.at on a temporary flat array (fast, avoids pandas overhead)
    tmp = np.full(n_pres * n_lres, np.inf, dtype=np.float32)
    flat_idx = p_res_idx * n_lres + l_lip_idx
    np.minimum.at(tmp, flat_idx, dists.astype(np.float32))

    # Direct contacts
    direct_mask = tmp <= direct_cutoff
    direct_count += direct_mask.reshape(n_pres, n_lres)

    # Near-contacts (exclusive: > direct but ≤ near)
    near_mask = (tmp > direct_cutoff) & (tmp <= near_cutoff)
    near_count += near_mask.reshape(n_pres, n_lres)

    # Mark residues as "in contact this frame" (any type)
    contact_res_idx = np.unique(p_res_idx[dists <= near_cutoff])
    per_frame_res_row[contact_res_idx] = 1

# Alignment not on dcd nor in memory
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

def lighten_color(color, amount):
    """Mistura a cor com branco. amount=1.0 → cor original, amount=0.0 → branco puro."""
    c = np.array(mcolors.to_rgb(color))
    return mcolors.to_hex(c * amount + (1 - amount))  # retorna string hex

def run_contact_analysis(u, prot_ag, prot_atom_to_res, ca_ag,
                          hg_ag, tail_ag, lip_res_info,
                          hg_atom_to_lip, tail_atom_to_lip,
                          phos_ag,
                          leaflet_results, head_resids,
                          direct_cutoff, near_cutoff, max_frames):
    """
    Iterate the trajectory (up to max_frames) and accumulate contact statistics.

    Returns
    -------
    direct_hg_count, near_hg_count   : np.ndarray [n_pres, n_lres] int32
    direct_tail_count, near_tail_count: np.ndarray [n_pres, n_lres] int32
    timeseries : dict with keys "direct_hg", "near_hg", "direct_tail", "near_tail"
                 each a 1D array of total contacts per frame.
    per_frame_res : np.ndarray [n_frames, n_pres] uint8
                    1 if residue had any contact in that frame, else 0.
    z_sum   : np.ndarray [n_pres]  — sum of (CA_z − membrane_center_z) when in contact.
    z_count : np.ndarray [n_pres]  — frames in which residue was in any contact.
    n_analysed_frames : int
    """
    n_pres = len(prot_ag.residues)   # number of protein residues in analysis
    # Recount because we built prot_atom_to_res from prot_res_info length
    n_pres_info = int(prot_atom_to_res.max()) + 1
    n_lres = len(lip_res_info)

    # Count matrices (int32 to avoid overflow at 40 000 frames)
    direct_hg_count   = np.zeros((n_pres_info, n_lres), dtype=np.int32)
    near_hg_count     = np.zeros((n_pres_info, n_lres), dtype=np.int32)
    direct_tail_count = np.zeros((n_pres_info, n_lres), dtype=np.int32)
    near_tail_count   = np.zeros((n_pres_info, n_lres), dtype=np.int32)

    # Time-series: total contact count per frame
    ts_direct_hg   = np.zeros(max_frames, dtype=np.int32)
    ts_near_hg     = np.zeros(max_frames, dtype=np.int32)
    ts_direct_tail = np.zeros(max_frames, dtype=np.int32)
    ts_near_tail   = np.zeros(max_frames, dtype=np.int32)

    # Per-frame per-residue any-contact flag (for sliding window)
    per_frame_res = np.zeros((max_frames, n_pres_info), dtype=np.uint8)

    # Z-position accumulators
    z_sum   = np.zeros(n_pres_info, dtype=np.float64)
    z_count = np.zeros(n_pres_info, dtype=np.int32)

    # Mapping for leaflet-based phosphate Z reference per frame
    resid_to_leaflet_row = {resid: idx for idx, resid in enumerate(head_resids)}

    n_analysed = 0
    for frame_idx, ts in enumerate(u.trajectory[:max_frames]):
        if frame_idx % 2000 == 0:
            print(f"    Frame {frame_idx}/{max_frames}", flush=True)

        box = ts.dimensions

        # ── Membrane Z reference ───────────────────────────────────────────
        # Use upper-leaflet phosphate mean Z as the reference plane.
        # Leaflet for this frame from LiPyPhilic results.
        frame_leaflets = leaflet_results[:, frame_idx]  # shape [n_head_atoms]
        upper_phos_z = phos_ag.positions[:, 2][
            # filter: phos atoms whose residue is in upper leaflet at this frame
            np.array([
                frame_leaflets[resid_to_leaflet_row[rid]] == 1
                if rid in resid_to_leaflet_row else False
                for rid in phos_ag.resids
            ])
        ]
        membrane_ref_z = upper_phos_z.mean() if len(upper_phos_z) > 0 else phos_ag.positions[:, 2].mean()

        # ── Positions (already transformed / aligned by on-the-fly transform) ──
        prot_pos = prot_ag.positions   # [n_prot_atoms, 3]
        hg_pos   = hg_ag.positions     # [n_hg_atoms,   3]
        tail_pos = tail_ag.positions   # [n_tail_atoms,  3]

        per_frame_res_row = per_frame_res[frame_idx]  # view into the array

        # ── Headgroup contacts ──────────────────────────────────────────────
        _accumulate_contacts(
            prot_pos, hg_pos, box,
            prot_atom_to_res, hg_atom_to_lip,
            n_pres_info, n_lres,
            direct_hg_count, near_hg_count,
            per_frame_res_row,
            direct_cutoff, near_cutoff,
        )

        # ── Tail contacts ────────────────────────────────────────────────────
        _accumulate_contacts(
            prot_pos, tail_pos, box,
            prot_atom_to_res, tail_atom_to_lip,
            n_pres_info, n_lres,
            direct_tail_count, near_tail_count,
            per_frame_res_row,
            direct_cutoff, near_cutoff,
        )

        # ── Time-series totals for this frame ────────────────────────────────
        ts_direct_hg[frame_idx]   = direct_hg_count.sum() if frame_idx == 0 else int((direct_hg_count > 0).sum())
        # NOTE: time-series should reflect number of *unique* pairs in contact
        # this frame, not cumulative — recompute from per-frame counts separately
        # (see aggregate_results for the correct approach using diff arrays)

        # ── Z-position tracking ───────────────────────────────────────────────
        # For residues in contact this frame, record their CA Z offset
        ca_positions = ca_ag.positions[:, 2]  # Z of each CA, same order as prot_res_info
        in_contact = per_frame_res_row.astype(bool)
        z_sum[in_contact]   += ca_positions[in_contact] - membrane_ref_z
        z_count[in_contact] += 1

        n_analysed += 1

    # ── Fix time-series: compute correctly per frame ──────────────────────────
    # The accumulate approach above gives cumulative totals, not per-frame.
    # Re-derive per-frame contact counts from per_frame_res (total residues in contact).
    # For full pair-level time-series, we'd need to store per-frame matrices —
    # instead we track total residues in contact per frame, which is the
    # meaningful convergence metric.
    timeseries = {
        "n_residues_any_contact": per_frame_res.sum(axis=1).astype(np.int32),
    }

    return (direct_hg_count, near_hg_count,
            direct_tail_count, near_tail_count,
            timeseries, per_frame_res,
            z_sum, z_count, n_analysed)

def aggregate_to_dataframes(direct_hg, near_hg, direct_tail, near_tail,
                             prot_res_info, lip_res_info, leaflet_labels,
                             z_sum, z_count, n_frames):
    """
    Convert count matrices into analysis-ready DataFrames.

    Returns
    -------
    contact_df : long-format DataFrame, one row per (residue, lipid, lipid_part)
                 that had at least one direct or near contact.
                 Columns: resid, resname, region, res_class,
                          lipid_resid, lipid_resname, leaflet, lipid_part,
                          direct_freq, near_freq.
    z_df       : DataFrame, one row per protein residue.
                 Columns: resid, resname, region, res_class,
                          mean_z_rel, std_z_rel, contact_frame_frac.
    """
    rows = []
    for pi, pinfo in enumerate(prot_res_info):
        for li, linfo in enumerate(lip_res_info):
            leaflet = leaflet_labels.get(linfo["lipid_resid"], "unknown")
            for part, d_count, n_count in [
                ("headgroup", direct_hg[pi, li], near_hg[pi, li]),
                ("tail",      direct_tail[pi, li], near_tail[pi, li]),
            ]:
                if d_count == 0 and n_count == 0:
                    continue   # skip pairs with zero contact — saves memory
                rows.append({
                    "resid":          pinfo["resid"],
                    "resname":        pinfo["resname"],
                    "region":         pinfo["region"],
                    "res_class":      pinfo["res_class"],
                    "lipid_resid":    linfo["lipid_resid"],
                    "lipid_resname":  linfo["lipid_resname"],
                    "leaflet":        leaflet,
                    "lipid_part":     part,
                    "direct_freq":    d_count / n_frames,
                    "near_freq":      n_count / n_frames,
                })

    contact_df = pd.DataFrame(rows)

    # Z-position DataFrame (one row per protein residue)
    z_rows = []
    for pi, pinfo in enumerate(prot_res_info):
        c = z_count[pi]
        z_rows.append({
            "resid":              pinfo["resid"],
            "resname":            pinfo["resname"],
            "region":             pinfo["region"],
            "res_class":          pinfo["res_class"],
            "mean_z_rel":         z_sum[pi] / c if c > 0 else np.nan,
            "contact_frame_frac": c / n_frames,
        })
    z_df = pd.DataFrame(z_rows)

    return contact_df, z_df


#%%
# Define Plotting Functions

def plot_residue_contact_profile(rep_dfs, mean_df, regions, system_color,
                                 lipid_part="headgroup", save_path=None):
    """
    Line plot of per-residue contact frequency (direct + near) for each region.
    One subplot per region × one column per lipid_part (headgroup / tail).
    Replicas as light lines; mean ± SD as bold line + shaded band.
    """
    sns.set_context("paper")

    fig, axes = plt.subplots(
        len(regions), 1,
        figsize=(12, 5.0 * len(regions)),
        sharex=False,
    )
    if len(regions) == 1:
        axes = [axes]

    for ax, region in zip(axes, regions):
        # Aggregate: sum direct_freq + near_freq per residue per replica
        rep_profiles = []
        for rep_df in rep_dfs:
            sub = rep_df[(rep_df["region"] == region) & (rep_df["lipid_part"] == lipid_part)]
            profile = (sub.groupby("resid")[["direct_freq", "near_freq"]].sum().reset_index())
            profile["total_freq"] = profile["direct_freq"] + profile["near_freq"]
            rep_profiles.append(profile.set_index("resid")["total_freq"])

        # Mean and SD across replicas
        # Align on a common sorted index, fill missing with 0 ──────
        # Use the union of all resids present in any replica, sorted.
        all_resids = sorted(set().union(*[s.index for s in rep_profiles]))
        rep_profiles_aligned = [
            s.reindex(all_resids, fill_value=0.0) for s in rep_profiles
        ]
        combined = pd.concat(rep_profiles_aligned, axis=1)
        # For mean/SD: treat residues absent in a replica as NaN (not 0)
        # so the mean reflects only replicas that actually observed a contact.
        combined_for_stats = pd.concat(
            [s.reindex(all_resids) for s in rep_profiles], axis=1
        )
        mean_vals = combined_for_stats.mean(axis=1)   # NaN-aware mean
        sd_vals   = combined_for_stats.std(axis=1)    # NaN-aware std
        resids    = np.array(all_resids)

        # Plot replicas
        for i, rep_series in enumerate(rep_profiles_aligned):
            ax.plot(
                rep_series.index, rep_series.values,
                color=lighten_color(system_color, 0.35),
                linewidth=0.8, alpha=0.7,
                label=f"Réplica {i+1}",
            )

        # Mean + SD band (skip NaN gaps cleanly)
        ax.plot(resids, mean_vals, color=system_color, linewidth=2.0, label="Média")
        ax.fill_between(
            resids,
            np.clip(mean_vals - sd_vals, 0, None),
            mean_vals + sd_vals,
            color=system_color, alpha=0.2, label="±DP"
        )

        ax.set_title(f"{region} — {lipid_part}", fontsize=10)
        ax.set_xlabel("Resíduo")
        ax.set_ylabel("Frequência de contato")
        ax.set_xlim(resids.min() - 1, resids.max() + 1)
        ax.legend(fontsize=7)

    sns.despine()
    fig.suptitle(f"Perfil de contato por resíduo — {lipid_part} — {system_name}", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.45)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_contact_heatmap(mean_df, lipid_part="headgroup", freq_col="direct_freq",
                          system_color="#0c559f", save_path=None):
    """
    Heatmap: rows = protein residues, columns = lipid_resname × leaflet.
    Values = mean contact frequency across replicas.
    Separate panels for headgroup and tail should be called separately.
    """
    sns.set_context("paper")

    sub = mean_df[mean_df["lipid_part"] == lipid_part].copy()
    sub["lipid_col"] = sub["lipid_resname"] + "\n(" + sub["leaflet"] + ")"
    sub = sub[sub[freq_col] > 0.15]

    pivot = (
        sub.groupby(["resid", "lipid_col"])[freq_col]
           .mean()
           .unstack(fill_value=0.0)
    )

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 0.8),
                                    max(6, len(pivot) * 0.25)))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap=mcolors.LinearSegmentedColormap.from_list("custom", ["white", system_color]),
        vmin=0,
        linewidths=0,
        cbar_kws={"label": f"Frequência ({freq_col.replace('_', ' ')})"},
    )
    ax.set_title(f"Contatos {lipid_part} — {freq_col.replace('_', ' ')}", fontsize=11)
    ax.set_xlabel("Tipo de lipídio (folheto)")
    ax.set_ylabel("Resíduo (resid)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_residue_bar_colored(rep_dfs, mean_df, regions, residue_class,
                              class_colors, lipid_part="headgroup",
                              save_path=None):
    """
    Horizontal bar chart: one bar per residue, height = mean total contact frequency,
    error bar = SD across replicas, bar color = physicochemical class.
    One subplot per region.
    """
    sns.set_context("paper")

    fig, axes = plt.subplots(len(regions), 1, figsize=(12, 4 * len(regions)))
    if len(regions) == 1:
        axes = [axes]

    for ax, region in zip(axes, regions):
        rep_profiles = []
        for rep_df in rep_dfs:
            sub = rep_df[(rep_df["region"] == region) & (rep_df["lipid_part"] == lipid_part)]
            agg = (
                sub.groupby(["resid", "resname", "res_class"])[["direct_freq", "near_freq"]]
                   .sum()
                   .reset_index()
            )
            agg["total_freq"] = agg["direct_freq"] + agg["near_freq"]
            rep_profiles.append(agg.set_index("resid")[["total_freq", "resname", "res_class"]])

        # Combine across replicas
        freq_combined = pd.concat(
            [p["total_freq"] for p in rep_profiles], axis=1
        ).fillna(0)
        meta = rep_profiles[0][["resname", "res_class"]].copy()
        meta["mean_freq"] = freq_combined.mean(axis=1)
        meta["sd_freq"]   = freq_combined.std(axis=1)
        meta = meta.reset_index().sort_values("resid")

        colors = meta["res_class"].map(class_colors).fillna("#CCCCCC")
        ax.bar(
            meta["resid"].astype(str),
            meta["mean_freq"],
            color=colors,
            yerr=meta["sd_freq"],
            capsize=2,
            error_kw={"linewidth": 0.8},
        )

        # Legend for classes
        from matplotlib.patches import Patch
        legend_handles = [
            Patch(color=c, label=cls)
            for cls, c in class_colors.items()
        ]
        ax.legend(handles=legend_handles, fontsize=7, loc="upper right")

        ax.set_title(f"{region} — {lipid_part}", fontsize=10)
        ax.set_xlabel("Resíduo")
        ax.set_ylabel("Frequência total de contato (média ± DP)")
        ax.tick_params(axis="x", rotation=90, labelsize=6)

    sns.despine()
    fig.suptitle(f"Perfil de contato por resíduo — {lipid_part} — {system_name}", fontsize=12, y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_lipid_type_bar(rep_dfs, system_color, save_path=None):
    """
    Bar chart: one bar per (lipid_resname × leaflet × lipid_part) combination.
    Height = mean total contact frequency summed over all protein residues.
    Error bar = SD across replicas.
    """
    sns.set_context("paper")

    agg_list = []
    for i, rep_df in enumerate(rep_dfs):
        agg = (
            rep_df.groupby(["lipid_resname", "leaflet", "lipid_part"])[["direct_freq", "near_freq"]]
                  .sum()
                  .reset_index()
        )
        agg["total_freq"] = agg["direct_freq"] + agg["near_freq"]
        agg["replica"] = i
        agg_list.append(agg)

    all_agg = pd.concat(agg_list)
    summary = (
        all_agg.groupby(["lipid_resname", "leaflet", "lipid_part"])["total_freq"]
               .agg(["mean", "std"])
               .reset_index()
    )
    summary["label"] = (
        summary["lipid_resname"] + "\n" +
        summary["leaflet"] + "\n" +
        summary["lipid_part"]
    )
    summary = summary.sort_values(["lipid_part", "leaflet", "lipid_resname"])

    fig, ax = plt.subplots(figsize=(max(10, len(summary) * 0.6), 5))
    palette = {
        "headgroup": system_color,
        "tail": lighten_color(system_color, 0.5),
    }
    bar_colors = summary["lipid_part"].map(palette)

    ax.bar(
        summary["label"], summary["mean"],
        color=bar_colors,
        yerr=summary["std"],
        capsize=3,
        error_kw={"linewidth": 0.9},
    )

    from matplotlib.patches import Patch
    ax.legend(
        handles=[Patch(color=c, label=l) for l, c in palette.items()],
        title="Parte do lipídio", fontsize=8,
    )
    ax.set_xlabel("Lipídio (folheto, parte)")
    ax.set_ylabel("Frequência total de contato (soma sobre resíduos, média ± DP)")
    ax.set_title(f"Preferência por tipo de lipídio — {system_name}")
    ax.tick_params(axis="x", rotation=0, labelsize=7)
    sns.despine()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()    

def plot_contact_timeseries(rep_timeseries, frame_dt_ns, system_color, save_path=None):
    """
    Line plot: number of residues in any contact per frame.
    rep_timeseries: list of 1D np.ndarray (one per replica).
    Replicas as light lines, mean ± SD as bold + shaded.
    """
    sns.set_context("paper")

    combined = np.stack(rep_timeseries, axis=1)   # [n_frames, n_replicas]
    n_frames = combined.shape[0]
    time_ns  = np.arange(n_frames) * frame_dt_ns

    mean_ts = combined.mean(axis=1)
    sd_ts   = combined.std(axis=1)

    fig, ax = plt.subplots(figsize=(12, 3.5))
    for i in range(combined.shape[1]):
        ax.plot(time_ns, combined[:, i],
                color=lighten_color(system_color, 0.35),
                linewidth=0.6, alpha=0.7,
                label=f"Réplica {i+1}")

    ax.plot(time_ns, mean_ts, color=system_color, linewidth=1.8, label="Média")
    ax.fill_between(time_ns,
                    np.clip(mean_ts - sd_ts, 0, None),
                    mean_ts + sd_ts,
                    color=system_color, alpha=0.2)

    ax.set_xlabel("Tempo (ns)")
    ax.set_ylabel("Resíduos em contato (n)")
    ax.set_title(f"Ocupação de contatos ao longo do tempo — {system_name}")
    ax.legend(fontsize=8)
    sns.despine()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_class_breakdown(rep_dfs, class_colors, save_path=None):
    """
    Stacked bar: x = lipid_part (headgroup/tail), stacks = residue class.
    Shows what fraction of total contacts come from each class.
    """
    sns.set_context("paper")

    agg_list = []
    for i, rep_df in enumerate(rep_dfs):
        agg = (
            rep_df.groupby(["lipid_part", "res_class"])[["direct_freq", "near_freq"]]
                  .sum()
                  .reset_index()
        )
        agg["total"] = agg["direct_freq"] + agg["near_freq"]
        agg["replica"] = i
        agg_list.append(agg)

    all_agg = pd.concat(agg_list)
    summary = (
        all_agg.groupby(["lipid_part", "res_class"])["total"]
               .mean()
               .unstack(fill_value=0.0)
    )
    # Normalise to fraction
    summary_norm = summary.div(summary.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(5, 5))
    bottom = np.zeros(len(summary_norm))
    for cls in class_colors:
        if cls not in summary_norm.columns:
            continue
        vals = summary_norm[cls].values
        ax.bar(summary_norm.index, vals,
               bottom=bottom,
               color=class_colors[cls],
               label=cls)
        bottom += vals

    ax.set_xlabel("Parte do lipídio")
    ax.set_ylabel("Fração dos contatos")
    ax.set_title(f"Distribuição por classe de resíduo — {system_name}")
    ax.legend(title="Classe", fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(False)

    sns.despine()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_z_position(rep_z_dfs, mean_z_df, regions, system_color, save_path=None):
    """
    Scatter/line plot: mean Z position of each residue CA relative to the
    upper leaflet phosphate plane (positive = above membrane).
    Only residues with contact_frame_frac > 0 are shown.
    Coloured by res_class; error bars = SD across replicas.
    """
    sns.set_context("paper")

    fig, axes = plt.subplots(len(regions), 1, figsize=(12, 4 * len(regions)))
    if len(regions) == 1:
        axes = [axes]

    for ax, region in zip(axes, regions):
        rep_sub_list = []
        for z_df in rep_z_dfs:
            sub = z_df[(z_df["region"] == region) & (z_df["contact_frame_frac"] > 0)]
            rep_sub_list.append(sub.set_index("resid")["mean_z_rel"])

        combined_z = pd.concat(rep_sub_list, axis=1).fillna(np.nan)
        mean_z = combined_z.mean(axis=1)
        sd_z   = combined_z.std(axis=1)

        meta = mean_z_df[mean_z_df["region"] == region].set_index("resid")

        resids = mean_z.index.values
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8,
                   label="Plano fosfato (folheto externo)")

        for ri, resid in enumerate(resids):
            cls = meta.loc[resid, "res_class"] if resid in meta.index else "apolar"
            color = class_colors.get(cls, "#AAAAAA")
            ax.errorbar(
                resid, mean_z[resid],
                yerr=sd_z[resid] if not np.isnan(sd_z[resid]) else 0,
                fmt="o", color=color, markersize=5, capsize=2, linewidth=0.8,
            )

        legend_handles = [Patch(color=class_colors.get(cls, "#AAAAAA"), label=cls) for cls in class_colors]
        # Add the phosphate reference line to the legend too
        from matplotlib.lines import Line2D
        legend_handles.insert(0, Line2D([0], [0], color="gray", linestyle="--",
                                        linewidth=0.8, label="Plano fosfato — folheto externo"))
        ax.legend(handles=legend_handles, fontsize=7, loc="upper right")

        ax.set_xlabel("Resíduo (resid)")
        ax.set_ylabel("Z relativo ao plano fosfato do folheto externo (Å)")
        ax.set_title(f"Profundidade na membrana — {region}")
        ax.axhspan(-5, 0, alpha=0.06, color="goldenrod", label="Interface (0 a −5 Å)")


    sns.despine()
    fig.suptitle(f"Profundidade na membrana — {system_name}", fontsize=12, y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_contact_persistence(rep_per_frame, prot_res_info, mean_contact_df,
                              window_size, window_step, top_n,
                              frame_dt_ns, system_color, save_path=None):
    """
    For each replica and each of the top-N residues by mean contact frequency,
    compute a sliding-window contact fraction and plot as a line.
    All replicas shown; per-residue panel.
    """
    sns.set_context("paper")

    # Identify top-N residues by mean total frequency across all lipids
    per_res = (
        mean_contact_df
        .groupby("resid")[["direct_freq", "near_freq"]]
        .sum()
        .sum(axis=1)
        .nlargest(top_n)
    )
    top_resids = per_res.index.tolist()

    # Map resid → index in prot_res_info
    resid_to_idx = {info["resid"]: i for i, info in enumerate(prot_res_info)}

    n_frames = rep_per_frame[0].shape[0]
    window_starts = np.arange(0, n_frames - window_size + 1, window_step)
    time_mid_ns   = (window_starts + window_size / 2) * frame_dt_ns

    ncols = 2
    nrows = int(np.ceil(top_n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(12, 3 * nrows),
                              sharex=True, sharey=True)
    axes = axes.flatten()

    for panel_i, resid in enumerate(top_resids):
        ax = axes[panel_i]
        res_idx = resid_to_idx.get(resid)
        if res_idx is None:
            ax.set_visible(False)
            continue

        for rep_i, pf in enumerate(rep_per_frame):
            col = pf[:, res_idx]   # binary contact per frame for this residue
            win_freq = np.array([
                col[s:s + window_size].mean()
                for s in window_starts
            ])
            ax.plot(time_mid_ns, win_freq,
                    color=lighten_color(system_color, 0.4),
                    linewidth=0.9, alpha=0.8,
                    label=f"Réplica {rep_i+1}" if panel_i == 0 else "_")

        # Mean across replicas
        all_wins = np.stack([
            np.array([pf[:, res_idx][s:s+window_size].mean() for s in window_starts])
            for pf in rep_per_frame
        ])
        ax.plot(time_mid_ns, all_wins.mean(axis=0),
                color=system_color, linewidth=1.8,
                label="Média" if panel_i == 0 else "_")

        resname = prot_res_info[res_idx]["resname"]
        region  = prot_res_info[res_idx]["region"]
        ax.set_title(f"{resname} {resid}  [{region}]", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Fração de contato", fontsize=7)

    for ax in axes[top_n:]:
        ax.set_visible(False)

    axes[0].legend(fontsize=7)
    fig.supxlabel("Tempo (ns)", fontsize=9)
    fig.suptitle(f"Persistência de contato — Top {top_n} resíduos — {system_name}", fontsize=10)
    sns.despine()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()



##############
# Run the script
##############
#%%
# Run for all replicas

print("Starting Replicas Analyses\n\n")
# Storage across replicas
all_contact_dfs   = []   # contact_df per replica
all_z_dfs         = []   # z_df per replica
all_timeseries    = []   # timeseries dict per replica
all_per_frame_res = []   # [n_frames, n_pres] uint8 per replica

for rep_name, traj_files in replicas.items():
    print(f"\n=== Running replica: {rep_name} ===")

    # Load Universe
    u = mda.Universe(psf_path, traj_files)
    n_traj_frames = len(u.trajectory)
    n_frames_to_use = min(max_frames, n_traj_frames)
    print(f"  Frames in trajectory: {n_traj_frames}  →  analysing: {n_frames_to_use}")

    # On-the-fly alignment to TM helices (no DCD written, no RAM copy)
    # Using tm_selection as the align_sel (replaces the generic align_sel arg)
    u = apply_alignment_transform(u, ref_u, tm_selection)
    print("  Alignment applied (TM helices → reference PDB)")

    # Leaflet assignment (LiPyPhilic, runs over trajectory once)
    print("  Running LiPyPhilic leaflet assignment...")
    leaflet_results, head_resids, leaflet_labels = assign_leaflets_replica(
        u, leaflet_sel, n_frames_to_use
    )
    print(f"  Leaflet assignment done. Lipids tracked: {len(head_resids)}")

    # Build analysis AtomGroups and index arrays
    print("  Building analysis groups...")
    (prot_ag, prot_res_info, prot_atom_to_res, ca_ag,
     hg_ag, tail_ag, lip_res_info,
     hg_atom_to_lip, tail_atom_to_lip,
     phos_ag) = build_analysis_groups(
        u, all_lipids, headgroup_atoms, protein_regions, residue_class
    )
    print(f"  Protein residues: {len(prot_res_info)}  |  "
          f"Lipid residues: {len(lip_res_info)}  |  "
          f"HG atoms: {hg_ag.n_atoms}  |  Tail atoms: {tail_ag.n_atoms}")

    # Main contact analysis loop
    print(f"  Running contact analysis ({n_frames_to_use} frames)...")
    (direct_hg, near_hg, direct_tail, near_tail,
     timeseries, per_frame_res,
     z_sum, z_count, n_analysed) = run_contact_analysis(
        u, prot_ag, prot_atom_to_res, ca_ag,
        hg_ag, tail_ag, lip_res_info,
        hg_atom_to_lip, tail_atom_to_lip,
        phos_ag,
        leaflet_results, head_resids,
        direct_cutoff, near_cutoff, n_frames_to_use
    )
    print(f"  Analysis complete. Frames analysed: {n_analysed}")

    # Aggregate to DataFrames
    contact_df, z_df = aggregate_to_dataframes(
        direct_hg, near_hg, direct_tail, near_tail,
        prot_res_info, lip_res_info, leaflet_labels,
        z_sum, z_count, n_analysed
    )
    contact_df["replica"] = rep_name
    z_df["replica"]       = rep_name

    all_contact_dfs.append(contact_df)
    all_z_dfs.append(z_df)
    all_timeseries.append(timeseries["n_residues_any_contact"][:n_analysed])
    all_per_frame_res.append(per_frame_res[:n_analysed])

    print(f"  Contact pairs recorded: {len(contact_df)}")
    print(f"\n=== Finished running replica: {rep_name} ===")

# Average across replicas 
print("\nAveraging across replicas...")

# Contact DataFrame: mean and SD of frequencies across replicas
mean_contact_df = (
    pd.concat(all_contact_dfs)
    .groupby(["resid","resname","region","res_class",
              "lipid_resid","lipid_resname","leaflet","lipid_part"])
    [["direct_freq","near_freq"]]
    .agg(["mean","std"])
    .reset_index()
)
# Flatten multi-level columns
mean_contact_df.columns = [
    "_".join(c).strip("_") for c in mean_contact_df.columns.values
]
mean_contact_df.columns = mean_contact_df.columns.str.replace("_mean","_mean").str.replace("_std","_sd")

# Z-position DataFrame: mean and SD
mean_z_df = (
    pd.concat(all_z_dfs)
    .groupby(["resid","resname","region","res_class"])
    [["mean_z_rel","contact_frame_frac"]]
    .agg(["mean","std"])
    .reset_index()
)
mean_z_df.columns = ["_".join(c).strip("_") for c in mean_z_df.columns.values]

# Save CSVs
mean_contact_df.to_csv(out_csv, index=False)
print(f"  Saved: {out_csv}")

ts_df = pd.DataFrame({
    f"replica_{i+1}": ts for i, ts in enumerate(all_timeseries)
})
ts_df["frame"] = np.arange(len(ts_df))
ts_df["time_ns"] = ts_df["frame"] * frame_dt_ns
ts_df.to_csv(out_ts_csv, index=False)
print(f"  Saved: {out_ts_csv}")

mean_z_df.to_csv(out_z_csv, index=False)
print(f"  Saved: {out_z_csv}")

print("\n\nFinished Replicas Analyses\n\n")


#%%
# Plot the graphs
print("Plotting\n\n")

regions_list = list(protein_regions.keys())

# Plot 1 — Per-residue contact frequency profile (line, headgroup)
print("Plot 1: Residue contact profile (headgroup)...")
plot_residue_contact_profile(
    all_contact_dfs, mean_contact_df, regions_list,
    system_color, lipid_part="headgroup",
    save_path=out_plot1.replace(".png", "_headgroup.png"),
)
# and for tail:
plot_residue_contact_profile(
    all_contact_dfs, mean_contact_df, regions_list,
    system_color, lipid_part="tail",
    save_path=out_plot1.replace(".png", "_tail.png"),
)

# Plot 2 — Residue × lipid-type heatmap
print("Plot 2: Contact heatmap...")
plot_contact_heatmap(
    mean_contact_df, lipid_part="headgroup", freq_col="direct_freq_mean",
    system_color=system_color, save_path=out_plot2.replace(".png", "_headgroup_direct.png"),
)
plot_contact_heatmap(
    mean_contact_df, lipid_part="tail", freq_col="direct_freq_mean",
    system_color=system_color, save_path=out_plot2.replace(".png", "_tail_direct.png"),
)

# Plot 3 — Per-residue bar, colored by class
print("Plot 3: Residue bar (colored by class)...")
plot_residue_bar_colored(
    all_contact_dfs, mean_contact_df, regions_list,
    residue_class, class_colors,
    lipid_part="headgroup",
    save_path=out_plot3.replace(".png", "_headgroup.png"),
)
plot_residue_bar_colored(
    all_contact_dfs, mean_contact_df, regions_list,
    residue_class, class_colors,
    lipid_part="tail",
    save_path=out_plot3.replace(".png", "_tail.png"),
)

# Plot 4 — Per-lipid-type bar with SD error bars
print("Plot 4: Lipid-type bar chart...")
plot_lipid_type_bar(all_contact_dfs, system_color, save_path=out_plot4)

# Plot 5 — Contact occupancy time series
print("Plot 5: Contact time series...")
plot_contact_timeseries(
    all_timeseries, frame_dt_ns, system_color, save_path=out_plot5
)

# Plot 6 — Residue class breakdown (stacked bar)
print("Plot 6: Class breakdown...")
plot_class_breakdown(all_contact_dfs, class_colors, save_path=out_plot6)

# Plot 7 — Z-position relative to membrane
print("Plot 7: Z-position depth...")
plot_z_position(
    all_z_dfs, mean_z_df, regions_list,
    system_color, save_path=out_plot7
)

# Plot 8 — Contact persistence (sliding window, top-N residues)
print("Plot 8: Contact persistence...")
# Build a simple contact_df averaged for residue ranking
simple_mean_for_rank = (
    pd.concat(all_contact_dfs)
    .groupby(["resid","lipid_part"])[["direct_freq","near_freq"]]
    .mean()
    .reset_index()
)
plot_contact_persistence(
    all_per_frame_res, prot_res_info,
    simple_mean_for_rank,
    window_size, window_step, top_n_residues,
    frame_dt_ns, system_color, save_path=out_plot8
)

print(f"\nDone with Protein-Membrane Contacts — {system_name}")
print(f"Outputs saved at {out_dir} as \"PM_[...]\"")
# %%
