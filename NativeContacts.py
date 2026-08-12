"""
Análise de contatos nativos com o MDAnalysis - https://docs.mdanalysis.org/2.8.0/documentation_pages/analysis/contacts.html

conda activate mdanalyses

cut-off = 8 A -> Global fold stability; saber se a proteina ta estavel ao longo da simulaçao
cut-off = 4.5 A -> Packing/interface sensitivity (ligand effects); saber o quanto o empacotamento e estabilidade das alfa helices ta sendo afetada

Utilizando sistemas dessolvatados. Como referência (substituir o PSF), utilizar o PDB dessolvatado (nosolv_ref.pdb)

"""

##############
# Define all
##############
print("######################################")
print("###Running Native Contacts analysis###")
print("######################################\n\n")
print("Imports, definning Variables and Functions\n\n")

#%%
# Imports

import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.analysis import distances
from MDAnalysis.analysis.dssp import DSSP
from MDAnalysis.lib.distances import capped_distance
from MDAnalysis.transformations import fit_rot_trans
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap

#%%
# Changable variables


# Set system infos
system_name = "WEB"
system_color = "#844793"
path_dcd = "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/web_system/production_analyses"

replicas = {
    "Rep. 1": [f"{path_dcd}/traj_web_nosolv-wi_rep1.dcd",],
    "Rep. 2": [f"{path_dcd}/traj_web_nosolv-wi_rep2.dcd",],
    "Rep. 3": [f"{path_dcd}/traj_web_nosolv-wi_rep3.dcd",],
}

# Reference desolv PSF
psf_path = f"{path_dcd}/system_web.psf"

# Reference PDB (estrutura representativa do cluster principal vindo do PCA de todas as réplicas) 
pca_pdb_path = f"{path_dcd}/frame_represent_web_30095_rep1_nosolv.pdb"

# Output directory
out_dir = f"{path_dcd}/out_analyses/"


#%%
# Set variables

# Build eference
ref_u = mda.Universe(psf_path, pca_pdb_path)
ref_u.trajectory[0]  # ensure it’s positioned

# Set protein selections
segid = "PROA"
align_sel = f"segid {segid} and protein and backbone"
ca_sel = f"segid {segid} and protein and name CA"
prot_sel = f"segid {segid} and protein"

# TM helix residue ranges (from DeepTMHMM + DSSP + PyMOL inspection)
tm_helices = {
    "TM1": (44, 64), 
    "TM2": (114, 136),
    "TM3": (149, 170),
    "TM4": (179, 201),
    "TM5": (211, 228),
    "TM6": (240, 261),
    "TM7": (312, 330),
}

# Derive tm_ranges list from user-supplied dict (used for per-residue stability shading)
tm_ranges = list(tm_helices.values())

# Rolling window (in frames) for smoothing crossing angles before plotting
crossing_angle_smooth_window = 10

# Set cutoffs
ca_cutoff_A = 8.0          # global fold stability (uses carbon alpha)
heavy_cutoff_A = 4.5       # packing sensitivity (uses residue-residue heavy atoms)
min_seq_sep = 4
frame_stride = 1  # set 10 or higher for speed
max_frames = 40000

# Handling simulation time
timestep_fs = 2
dcdfreq = 5000
frame_dt_ns = timestep_fs * dcdfreq / 1e6   # 0.01 ns per frame
frame_dt_ps = frame_dt_ns * 1000.0          # 10 ps per frame

# PCA Export Variables
window_size_ns = 50.0  # Tamanho de cada bloco temporal para o PCA (em ns)
q_threshold = 0.70     # Limiar para a métrica fraction_Q_above_threshold
pca_out_dir = os.path.join(out_dir, "pca_tables")
os.makedirs(pca_out_dir, exist_ok=True)

# Seaborn
sns.set_context("paper")
sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})

# Out Names
out_Q_seaborn_CA8 = os.path.join(out_dir, f"NC_Q_global_CA8_{system_name}.png")
out_native_contact_map_seaborn_CA8 = os.path.join(out_dir, f"NC_native_map_CA8_{system_name}.png")
out_contact_occupancy_map_seaborn_CA8 = os.path.join(out_dir, f"NC_occ_map_CA8_{system_name}.png")
out_per_residue_stability_seaborn_CA8 = os.path.join(out_dir, f"NC_per_res_stability_CA8_{system_name}.png")
out_time_resolved_contacts_seaborn = os.path.join(out_dir, f"NC_time_resolved_contacts_heatmap_{system_name}.png")
out_time_resolved_contacts_plotly = os.path.join(out_dir, f"NC_time_resolved_contacts_heatmap_{system_name}.html")
out_top_dynamic_contacts_CA8 = os.path.join(out_dir, f"NC_top_dynamic_CA8_{system_name}.png")
out_helix_dist_heatmap    = os.path.join(out_dir, f"HX_dist_heatmap_{system_name}.png")
out_helix_dist_timeseries = os.path.join(out_dir, f"HX_dist_timeseries_{system_name}.png")
out_helix_top_dynamic     = os.path.join(out_dir, f"HX_top_dynamic_{system_name}.png")
out_helix_angle_timeseries = os.path.join(out_dir, f"HX_angle_timeseries_{system_name}.png")

out_Q_seaborn_HA = os.path.join(out_dir, f"NC_Q_pack_HA_{system_name}.png")
out_native_contact_map_seaborn_HA = os.path.join(out_dir, f"NC_native_map_HA_{system_name}.png")
out_contact_occupancy_map_seaborn_HA = os.path.join(out_dir, f"NC_occ_map_HA_{system_name}.png")
out_per_residue_stability_seaborn_HA = os.path.join(out_dir, f"NC_per_res_stability_HA_{system_name}.png")
out_top_dynamic_contacts_HA = os.path.join(out_dir, f"NC_top_dynamic_HA_{system_name}.png")

out_dynamic_CA8_csv = os.path.join(out_dir, f"NC_top_dynamic_contacts_CA8_{system_name}.csv")
out_dynamic_HA_csv = os.path.join(out_dir, f"NC_top_dynamic_contacts_HA_{system_name}.csv")

out_helix_dist_csv        = os.path.join(out_dir, f"HX_pairwise_distances_{system_name}.csv")


#%%
# Define functions

#-------------
# Global Fold Stability (uses carbon alpha - cut-off=8.0 A)
#-------------

# Build native contact pairs from reference
def build_native_pairs_from_reference(ref_u, ca_sel, cutoff_A=8.0, min_seq_sep=4):
    """
    Olha para a referência (o frame representativo vindo do PCA) e computa quais contatos nativos existem.
    O que temos interesse é se ao longo da dinâmica esses contatos se mantêm ou se quebram.
    Usando os Carbonos Alfa é o menos interessante
    """
    
    ref_ca = ref_u.select_atoms(ca_sel)
    if ref_ca.n_atoms == 0:
        raise ValueError(f"Reference CA selection is empty: {ca_sel}")

    ref_u.trajectory[0]
    box = ref_u.trajectory.ts.dimensions
    d0 = distances.distance_array(ref_ca.positions, ref_ca.positions, box=box)

    native = (d0 <= cutoff_A)
    np.fill_diagonal(native, False)

    idx = np.arange(ref_ca.n_atoms)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")

    native &= (np.abs(ii - jj) >= min_seq_sep)
    native &= (ii < jj)

    pairs = np.array(np.where(native)).T
    resids = ref_ca.resids.copy()  # residue IDs in CA order

    print(f"Native contacts: {pairs.shape[0]}")
    return pairs, resids

# Compute Q(t), occupancy, and times (cutoff = 8)
def compute_Q_times_and_occupancy(u, ca_sel, pairs, frame_dt_ns, cutoff_A=8.0, stride=1):
    """
    Tracks over time:
    - Q(t): how much of the native structure is preserved
    - occupancy:how often each native contact is present
    - times_ns: the time axis in nanoseconds

    It tracks how a reference contact networks behaves over time. Doesn't discover new
    contacts, only checks whether reference contacts persist.
        “At each frame, how many of the original contacts are still there?”

    Q(t) = (# contacts present in the frame / # native contacts)
        Q ~ 1 -> structure preserved
        Q decreases -> contacts lost
        What it means physically: Global structural similarity to reference
            - High → fold intact
            - Drops → structural rearrangement
    
    occ (aka occupancy) -> What it means physically: Per-contact stability
        - ~1 → always present (core contacts)
        - ~0 → rarely present
        - intermediate → dynamic contacts

    times_ns -> Correct physical time axis (time in nanosseconds)
    """
    
    ca = u.select_atoms(ca_sel)
    if ca.n_atoms == 0:
        raise ValueError(f"Trajectory CA selection is empty: {ca_sel}")


    Q = []          # Q(t) values ; one value per frame
    times_ns = []   # time axis
    occ_counts = np.zeros(pairs.shape[0], dtype=np.int64)   # counts per contact ; one value per contact pair
    # n = 0

    for ts in u.trajectory[:max_frames:stride]:
        # ts: implicit in MDAnalysis
        # "for ts in u.trajectory[::stride]:" -> MDAnalysis advances the trajectory to that frame and updates all atom positions in u
        
        # Uses current frame defined by ts
        box = ts.dimensions
        pos = ca.positions

        # Compute distances for native pairs
        ## This calculates the distance between each native pair at this frame
        rij = distances.calc_bonds(pos[pairs[:, 0]], pos[pairs[:, 1]], box=box)
        # Determine which contacts are “formed”
        ## Gives a boolean array: True → contact is present; False → contact is broken
        formed = (rij <= cutoff_A)

        Q.append(formed.mean())
        # Accumulate occupancy
        ## This counts in how many frames each contact was present
        occ_counts += formed.astype(np.int64)

        # Compute physical time directly from frame index
        times_ns.append(ts.frame * frame_dt_ns)

        # n += 1

    Q = np.asarray(Q, dtype=float)
    # Compute time
    ## Converts frame index to nanoseconds
    times_ns = np.asarray(times_ns, dtype=float)
    occ = occ_counts / max(len(times_ns), 1)
    #^^ occupancy = (frames where contact exists / total frames)

    # times_ns → shape (n_frames,); Q → shape (n_frames,); occ → shape (n_contacts,)
    return times_ns, Q, occ

# Per-residue contact stability (cutoff = 8)
def compute_per_residue_stability(pairs, occ, resids):
    n_res = len(resids)
    counts = np.zeros(n_res, dtype=np.int64)
    sums = np.zeros(n_res, dtype=float)

    for k, (i, j) in enumerate(pairs):
        counts[i] += 1
        counts[j] += 1
        sums[i] += occ[k]
        sums[j] += occ[k]

    per_res_stability = np.zeros(n_res, dtype=float)
    mask = counts > 0
    per_res_stability[mask] = sums[mask] / counts[mask]
    return per_res_stability


# Top dynamic contact analysis
## Dynamic score is given by the standard deviaton occupancy across replicas
def extract_top_dynamic_contacts(
    pairs,
    resids,
    occ_mean,
    occ_sd,
    top_n=25
):
    """
    Extract most dynamic native contacts based on occupancy SD.

    Higher SD:
        more variable contact
        more dynamic interaction
        potentially ligand-sensitive
    """

    pair_resids = np.array([
        (resids[i], resids[j])
        for i, j in pairs
    ])

    df = pd.DataFrame({
        "resid_i": pair_resids[:, 0],
        "resid_j": pair_resids[:, 1],
        "occupancy_mean": occ_mean,
        "occupancy_sd": occ_sd,
    })

    df["dynamic_score"] = df["occupancy_sd"]

    df = df.sort_values(
        "dynamic_score",
        ascending=False
    )

    # top_n is the 25 most dynamic contacts
    return df.head(top_n)




#-------------
# Packing Sensitivity (uses residue-residue heavy atoms - cut-off=4.5 A)
#-------------

def _pairs_to_keys(pairs, n_res):
    """Encode (i,j) residue-index pairs into unique integer keys."""
    i = pairs[:, 0].astype(np.int64)
    j = pairs[:, 1].astype(np.int64)
    return i * n_res + j

def _keys_to_pairs(keys, n_res):
    """Decode integer keys back into (i,j) residue-index pairs."""
    keys = keys.astype(np.int64)
    i = keys // n_res
    j = keys % n_res
    return np.vstack([i, j]).T

def build_native_packing_contacts(ref_u, prot_sel, cutoff_A=4.5, min_seq_sep=4):
    """
    Build native RESIDUE–RESIDUE contacts from reference using heavy atoms.
    A residue pair is native if ANY heavy atom pair is within cutoff in the reference.
    Returns:
      native_pairs_idx: (n_native, 2) residue-index pairs (i<j) in CA residue order
      resids: (n_res,) residue IDs (CA order)
      native_keys: (n_native,) encoded keys for fast membership testing
    """
    # Define residue order using CA atoms (same convention as your CA pipeline)
    ref_ca = ref_u.select_atoms(f"{prot_sel} and name CA")
    if ref_ca.n_atoms == 0:
        raise ValueError(f"Reference CA selection empty: {prot_sel} and name CA")

    resids = ref_ca.resids.copy()
    n_res = len(resids)

    # Heavy atoms of protein
    heavy = ref_u.select_atoms(f"{prot_sel} and not name H*")
    if heavy.n_atoms == 0:
        raise ValueError(f"Reference heavy-atom selection empty: {prot_sel} and not name H*")

    # Map each heavy atom to a residue index in CA order via resid -> index
    resid_to_idx = {rid: i for i, rid in enumerate(resids)}
    heavy_resids = heavy.resids
    atom_to_residx = np.array([resid_to_idx.get(r, -1) for r in heavy_resids], dtype=np.int64)

    if np.any(atom_to_residx < 0):
        # Means DSSP/CA residue list doesn't include some heavy atoms' residues (usually missing CA)
        bad = np.unique(heavy_resids[atom_to_residx < 0])
        raise RuntimeError(f"Some residues in heavy selection are missing CA atoms. Bad resids: {bad[:10]} ...")

    ref_u.trajectory[0]
    box = ref_u.trajectory.ts.dimensions

    # Get all heavy atom-atom pairs within cutoff
    atom_pairs = capped_distance(
        heavy.positions, heavy.positions,
        max_cutoff=cutoff_A,
        box=box,
        return_distances=False
    )
    # atom_pairs are indices into heavy; keep unique i<j
    ai = atom_pairs[:, 0]
    aj = atom_pairs[:, 1]
    mask = ai < aj
    ai = ai[mask]; aj = aj[mask]

    # Map atom pairs -> residue pairs
    ri = atom_to_residx[ai]
    rj = atom_to_residx[aj]
    # Remove same-residue “contacts”
    mask = (ri != rj)
    ri = ri[mask]; rj = rj[mask]

    # Enforce i<j at residue level
    rmin = np.minimum(ri, rj)
    rmax = np.maximum(ri, rj)

    # Sequence separation filter in residue-index space
    mask = (np.abs(rmax - rmin) >= min_seq_sep)
    rmin = rmin[mask]; rmax = rmax[mask]

    # Unique residue pairs
    pairs = np.vstack([rmin, rmax]).T
    pairs = np.unique(pairs, axis=0)

    native_keys = _pairs_to_keys(pairs, n_res)

    print(f"Native heavy residue-residue contacts: {pairs.shape[0]}")
    return pairs, resids, native_keys


def compute_Q_pack_and_occupancy(u, prot_sel, resids, native_keys, frame_dt_ns, cutoff_A=4.5, stride=1):
    """
    Compute Q(t) and occupancy for native RESIDUE–RESIDUE heavy-atom contacts.

    Inputs:
      resids: residue IDs defining CA order
      native_keys: encoded native residue pairs
    Returns:
      times_ns, Q, occ
    """
    n_res = len(resids)

    heavy = u.select_atoms(f"{prot_sel} and not name H*")
    if heavy.n_atoms == 0:
        raise ValueError(f"Trajectory heavy-atom selection empty: {prot_sel} and not name H*")

    resid_to_idx = {rid: i for i, rid in enumerate(resids)}
    atom_to_residx = np.array([resid_to_idx.get(r, -1) for r in heavy.resids], dtype=np.int64)

    if np.any(atom_to_residx < 0):
        bad = np.unique(heavy.resids[atom_to_residx < 0])
        raise RuntimeError(f"Some residues in heavy selection are missing from CA residue list. Bad resids: {bad[:10]} ...")

    Q = []
    times_ns = []
    occ_counts = np.zeros(native_keys.shape[0], dtype=np.int64)
    n_frames = 0

    for ts in u.trajectory[:max_frames:stride]:
        box = ts.dimensions

        atom_pairs = capped_distance(
            heavy.positions, heavy.positions,
            max_cutoff=cutoff_A,
            box=box,
            return_distances=False
        )

        ai = atom_pairs[:, 0]
        aj = atom_pairs[:, 1]
        mask = ai < aj
        ai = ai[mask]; aj = aj[mask]

        ri = atom_to_residx[ai]
        rj = atom_to_residx[aj]
        mask = (ri != rj)
        ri = ri[mask]; rj = rj[mask]

        rmin = np.minimum(ri, rj)
        rmax = np.maximum(ri, rj)

        frame_keys = (rmin.astype(np.int64) * n_res + rmax.astype(np.int64))
        frame_keys = np.unique(frame_keys)

        formed = np.isin(native_keys, frame_keys, assume_unique=False)

        Q.append(formed.mean())
        occ_counts += formed.astype(np.int64)

        times_ns.append(ts.frame * frame_dt_ns)
        n_frames += 1

    Q = np.asarray(Q, dtype=float)
    times_ns = np.asarray(times_ns, dtype=float)
    occ = occ_counts / max(n_frames, 1)

    return times_ns, Q, occ


# Get TM segments
def get_tm_ranges_from_dssp_and_membrane(
    u: mda.Universe,
    segid: str = "PROA",
    lipid_resnames=("CHL1","SLPI","DSM","ERG","POPC","PLPS","DOPE","PSPG","CER2","POGL"),
    ca_sel: str = None,
    stride: int = 10,
    helix_frac_cutoff: float = 0.6,
    z_cutoff_A: float = 15.0,
    min_len: int = 18,
    merge_gap: int = 2,
    verbose: bool = True,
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
    # Phospholipids (POPC/DOPE/PSPG/PLPS/POGL/SLPI etc.): typically have atom name P
    # Sterols (CHL1/ERG): often no P; use O3/O1 as a proxy if present
    lipid_base = "resname " + " ".join(lipid_resnames)
    lipid_P = u.select_atoms(f"({lipid_base}) and name P")
    lipid_O = u.select_atoms(f"({lipid_base}) and name O3 O1 O")  # broad fallback

    if lipid_P.n_atoms == 0 and lipid_O.n_atoms == 0:
        raise ValueError(
            "Could not find lipid headgroup proxy atoms (no P and no O3/O1/O). "
            "Check your lipid atom names in the topology."
        )

    # --- DSSP helix fraction (computed on a trajectory; DSSP runs per frame) ---
    # DSSP expects a protein AtomGroup.
    #dssp = DSSP(prot).run(step=stride)
    frames = np.arange(0, len(u.trajectory), stride)
    dssp = DSSP(prot).run(frames=frames)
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

    for ts in u.trajectory[:max_frames:stride]:
        if lipid_P.n_atoms > 0:
            z0 = lipid_P.positions[:, 2].mean()
        else:
            z0 = lipid_O.positions[:, 2].mean()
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


#Align Trajectory
# def align_trajectory_to_reference(u, ref_u, align_sel, out_dcd="NC_aligned_fornativecontacts.dcd"):
#     AlignTraj(
#         u, ref_u,
#         select=align_sel,
#         filename=out_dcd,
#         in_memory=False
#     ).run()
#     print(f"Wrote aligned trajectory: {out_dcd}")
#     return out_dcd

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


# Binning function (pra gerar o plot Time-resolved native contacts)
def compute_time_binned_contact_occupancy(u, ca_sel, pairs, frame_dt_ns, cutoff_A=8.0, stride=10, bin_ns=10.0):
    ca = u.select_atoms(ca_sel)

    times_ns = []
    formed_list = []

    for ts in u.trajectory[:max_frames:stride]:
        # MDAnalysis time is often ps -> ns
        t_ns = ts.frame * frame_dt_ns
        rij = distances.calc_bonds(
            ca.positions[pairs[:, 0]],
            ca.positions[pairs[:, 1]],
            box=ts.dimensions
        )
        formed_list.append((rij <= cutoff_A).astype(np.int8))
        times_ns.append(t_ns)

    times_ns = np.asarray(times_ns, dtype=float)
    formed = np.vstack(formed_list)  # (n_frames, n_contacts)

    t0 = times_ns.min()
    nbins = int(np.floor((times_ns.max() - t0) / bin_ns)) + 1
    bin_idx = np.floor((times_ns - t0) / bin_ns).astype(int)

    occ_bins = np.zeros((nbins, formed.shape[1]), dtype=float)
    counts = np.zeros(nbins, dtype=int)

    for f in range(formed.shape[0]):
        b = bin_idx[f]
        occ_bins[b] += formed[f]
        counts[b] += 1

    for b in range(nbins):
        if counts[b] > 0:
            occ_bins[b] /= counts[b]
        else:
            occ_bins[b] = np.nan

    bin_centers_ns = t0 + (np.arange(nbins) + 0.5) * bin_ns
    return bin_centers_ns, occ_bins

#%%

# TM Helix Inter-Distance and Crossing Angle Analysis

def get_ic_half_ca_atoms(u, tm_helices, segid):
    """
    For each TM helix, select the Cα atoms of its intracellular half.

    Parameters
    ----------
    u : MDAnalysis.Universe
        Trajectory universe (should already have alignment transform applied).
    tm_helices : dict
        {label: (first_resid, last_resid)} — user-supplied TM helix ranges.
    segid : str
        Segment ID of the protein chain (e.g. "PROA").

    Returns
    -------
    ic_atoms : dict
        {label: AtomGroup} — Cα atoms of the IC half of each helix.
    """
    # "intracellular" ranges
    ic_ranges = {
        "TM1": (44, 54),
        "TM2": (125, 136),
        "TM3": (149, 160),
        "TM4": (190, 201),
        "TM5": (211, 220),
        "TM6": (250, 261),
        "TM7": (312, 321),
    }

    ic_atoms = {}

    for label in tm_helices:
        if label not in ic_ranges:
            raise ValueError(f"No IC residue range defined for {label}.")

        res_start, res_end = ic_ranges[label]

        ic_sel = u.select_atoms(
            f"segid {segid} and protein and name CA "
            f"and resid {res_start}:{res_end}"
        )

        if ic_sel.n_atoms == 0:
            raise ValueError(
                f"No Cα atoms found for helix {label} "
                f"(resid {res_start}–{res_end}, segid {segid})."
            )

        ic_atoms[label] = ic_sel

    print(ic_atoms)

    return ic_atoms

#%%

def fit_helix_axis(positions):
    """
    Fit a helix axis vector to a set of Cα positions using PCA (SVD).

    The first principal component of the centered positions is the best-fit
    axis of the helix — it captures the dominant direction of the helix backbone.

    Parameters
    ----------
    positions : np.ndarray, shape (N, 3)
        Cα coordinates of the helix (or helix half).

    Returns
    -------
    axis : np.ndarray, shape (3,)
        Unit vector along the helix axis (first principal component).
    centroid : np.ndarray, shape (3,)
        Centroid (mean position) of the input coordinates.
    """
    centroid = positions.mean(axis=0)
    centered = positions - centroid  # center the coordinates

    # SVD: centered = U @ S @ Vt
    # The first row of Vt (= Vt[0]) is the first principal component
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    axis = Vt[0]  # shape (3,) — unit vector by construction of SVD

    return axis, centroid


def compute_interhelix_distances_and_angles(
    u,
    tm_helices,
    segid,
    frame_dt_ns,
    smooth_window=10,
    stride=1
):
    """
    Compute pairwise inter-helix distances and crossing angles over the trajectory.

    For each frame:
      - Selects the intracellular half Cα atoms of each TM helix.
      - Computes the centroid of each IC half.
      - Computes all pairwise centroid-to-centroid Euclidean distances (in Å).
      - Fits a helix axis (PCA/SVD) to each IC half.
      - Computes all pairwise crossing angles: angle = arccos(|axis_i · axis_j|),
        in degrees. The absolute value ensures the angle is always in [0°, 90°]
        regardless of axis orientation ambiguity.

    Crossing angles are smoothed with a rolling mean of `smooth_window` frames
    to reduce frame-to-frame noise before returning.

    Parameters
    ----------
    u : MDAnalysis.Universe
        Aligned trajectory universe.
    tm_helices : dict
        {label: (first_resid, last_resid)}.
    segid : str
        Protein segment ID.
    frame_dt_ns : float
        Time per frame in nanoseconds.
    smooth_window : int
        Rolling window size (frames) for smoothing crossing angles.
    stride : int
        Frame stride (use the same frame_stride as the rest of the analysis).

    Returns
    -------
    times_ns : np.ndarray, shape (n_frames,)
        Time axis in nanoseconds.
    dist_matrix : dict
        {(label_i, label_j): np.ndarray shape (n_frames,)} — distances in Å.
        Only upper-triangle pairs (i < j in dict key order) are stored.
    angle_matrix : dict
        {(label_i, label_j): np.ndarray shape (n_frames,)} — smoothed crossing
        angles in degrees.
    """
    labels = list(tm_helices.keys())
    # Generate all unique pairs (upper triangle only, i < j)
    pairs = [
        (labels[i], labels[j])
        for i in range(len(labels))
        for j in range(i + 1, len(labels))
    ]

    # Pre-build IC half atom selections (done once, outside the frame loop)
    ic_atoms = get_ic_half_ca_atoms(u, tm_helices, segid)

    # Storage: list of per-frame values for each pair
    dist_frames  = {pair: [] for pair in pairs}
    angle_frames = {pair: [] for pair in pairs}
    times_ns = []

    for ts in u.trajectory[:max_frames:stride]:
        times_ns.append(ts.frame * frame_dt_ns)

        # Compute centroid and axis for each helix at this frame
        centroids = {}
        axes      = {}
        for label in labels:
            pos = ic_atoms[label].positions  # (n_ic_atoms, 3) — updated each frame
            if len(pos) < 2:
                raise RuntimeError(
                    f"Helix {label} IC half has fewer than 2 Cα atoms ({len(pos)}). "
                    "Check your tm_helices ranges — the helix may be too short."
                )
            axis, centroid = fit_helix_axis(pos)
            centroids[label] = centroid
            axes[label]      = axis

        # Compute pairwise distances and angles
        for (li, lj) in pairs:
            # Euclidean distance between IC-half centroids (Å)
            d = np.linalg.norm(centroids[li] - centroids[lj])
            dist_frames[(li, lj)].append(d)

            # Crossing angle: arccos of absolute dot product of unit axis vectors
            # |dot| ensures result is in [0°, 90°] regardless of axis sign convention
            dot = np.clip(np.abs(np.dot(axes[li], axes[lj])), 0.0, 1.0)
            angle_deg = np.degrees(np.arccos(dot))
            angle_frames[(li, lj)].append(angle_deg)

    times_ns = np.asarray(times_ns, dtype=float)

    # Convert lists to arrays and smooth crossing angles with a rolling mean
    dist_matrix  = {}
    angle_matrix = {}
    for pair in pairs:
        dist_matrix[pair] = np.asarray(dist_frames[pair], dtype=float)

        raw_angle = np.asarray(angle_frames[pair], dtype=float)
        # Rolling mean smoothing using a uniform convolution kernel
        # 'valid' mode would shorten the array; use 'same' with edge padding instead
        if smooth_window > 1 and len(raw_angle) >= smooth_window:
            kernel = np.ones(smooth_window) / smooth_window
            # Pad edges with the first/last value to avoid boundary artifacts
            pad = smooth_window // 2
            padded = np.concatenate([
                np.full(pad, raw_angle[0]),
                raw_angle,
                np.full(smooth_window - pad - 1, raw_angle[-1])
            ])
            smoothed = np.convolve(padded, kernel, mode='valid')
            # Trim to original length (convolve with full padding may give +1 element)
            angle_matrix[pair] = smoothed[:len(raw_angle)]
        else:
            angle_matrix[pair] = raw_angle  # too short to smooth, return as-is

    return times_ns, dist_matrix, angle_matrix



# Define function to analyse all

def analyze_replica(rep_name, traj_files, psf_path, ref_u):
    print(f"\n=== Running replica: {rep_name} ===")

    u = mda.Universe(psf_path, *traj_files)

    # Align Trajectory (does not create a dcd file)
    uA = apply_alignment_transform(u, ref_u, align_sel)

    ## DSSP auto-detection disabled — using user-supplied tm_helices dict instead.
    # # TM ranges
    # tm_ranges, tm_resids, helix_frac, z_mean, tm_mask = get_tm_ranges_from_dssp_and_membrane(
    #     uA,
    #     segid=segid,
    #     lipid_resnames=("CHL1","SLPI","DSM","ERG","POPC","PLPS","DOPE","PSPG","CER2","POGL"),
    #     stride=10,
    #     helix_frac_cutoff=0.5,
    #     z_cutoff_A=15.0,
    #     min_len=14,
    #     merge_gap=6,
    #     verbose=True
    # )


    # Native contacts from same reference
    pairs_ca, resids = build_native_pairs_from_reference(
        ref_u, ca_sel, ca_cutoff_A, min_seq_sep
    )

    pairs_heavy, resids_heavy, native_keys_heavy = build_native_packing_contacts(
        ref_u, prot_sel, cutoff_A=heavy_cutoff_A, min_seq_sep=min_seq_sep
    )

    if not np.array_equal(resids_heavy, resids):
        raise RuntimeError("Residue list mismatch between CA and heavy pipelines.")

    # CA global
    times_ns, Q_global, occ_ca = compute_Q_times_and_occupancy(uA, ca_sel, pairs_ca, frame_dt_ns, ca_cutoff_A, frame_stride)
    per_res_stability_ca = compute_per_residue_stability(pairs_ca, occ_ca, resids)

    # Heavy packing
    times_ns_h, Q_pack, occ_heavy = compute_Q_pack_and_occupancy(uA, prot_sel, resids, native_keys_heavy, frame_dt_ns, cutoff_A=heavy_cutoff_A, stride=frame_stride)
    per_res_stability_heavy = compute_per_residue_stability(pairs_heavy, occ_heavy, resids)

    # CA time-resolved bins
    bin_centers_ns, occ_bins = compute_time_binned_contact_occupancy(
        uA,
        ca_sel,
        pairs_ca,
        frame_dt_ns,
        cutoff_A=ca_cutoff_A,
        stride=10,
        bin_ns=10.0
    )

    # --- Helix inter-distance and crossing angle analysis ---
    # Uses the user-supplied tm_helices dict (intracellular half, bottom 50% of residues per helix)
    helix_times_ns, helix_dist, helix_angle = compute_interhelix_distances_and_angles(
        uA,
        tm_helices=tm_helices,
        segid=segid,
        frame_dt_ns=frame_dt_ns,
        smooth_window=crossing_angle_smooth_window,
        stride=frame_stride
    )

    print(f"\nFinished Running replica: {rep_name}\n")
    return {
        "rep_name": rep_name,
        "times_ns": times_ns,
        "Q_global": Q_global,
        "times_ns_h": times_ns_h,
        "Q_pack": Q_pack,
        "pairs_ca": pairs_ca,
        "pairs_heavy": pairs_heavy,
        "resids": resids,
        "occ_ca": occ_ca,
        "occ_heavy": occ_heavy,
        "per_res_stability_ca": per_res_stability_ca,
        "per_res_stability_heavy": per_res_stability_heavy,
        "tm_ranges": tm_ranges,
        "bin_centers_ns": bin_centers_ns,
        "occ_bins": occ_bins,
        "helix_times_ns": helix_times_ns,
        "helix_dist": helix_dist,
        "helix_angle": helix_angle,
    }
    

# Define function to compare two systems
def compare_contact_occupancy_between_systems(
    pairs,
    resids,
    occ_mean_A,
    occ_mean_B,
    label_A="system_A",
    label_B="system_B",
    top_n=25
):
    """
    Compare contact occupancies between two systems using the same native-contact definition.

    delta = occ_B - occ_A
    abs_delta = absolute magnitude of change

    Positive delta:
        contact is more occupied in system B

    Negative delta:
        contact is less occupied in system B
    """

    pair_resids = np.array([
        (resids[i], resids[j])
        for i, j in pairs
    ])

    delta = occ_mean_B - occ_mean_A
    abs_delta = np.abs(delta)

    df = pd.DataFrame({
        "resid_i": pair_resids[:, 0],
        "resid_j": pair_resids[:, 1],
        f"occupancy_{label_A}": occ_mean_A,
        f"occupancy_{label_B}": occ_mean_B,
        "delta_occupancy": delta,
        "abs_delta_occupancy": abs_delta,
    })

    df = df.sort_values("abs_delta_occupancy", ascending=False)

    return df.head(top_n), df


# Replicas aggregation functions
def stack_replica_array(replica_results, key):
    lengths = [len(r[key]) for r in replica_results.values()]
    print(key, lengths)

    if len(set(lengths)) != 1:
        raise ValueError(
            f"Replicas have different lengths for {key}: {lengths}. "
            "Trim or interpolate before averaging."
        )
    return np.vstack([result[key] for result in replica_results.values()])

def mean_sd_across_replicas(replica_results, key):
    arr = stack_replica_array(replica_results, key)
    return arr.mean(axis=0), arr.std(axis=0)


def lighten_color(color, amount):
    """Mistura a cor com branco. amount=1.0 → cor original, amount=0.0 → branco puro."""
    c = np.array(mcolors.to_rgb(color))
    return mcolors.to_hex(c * amount + (1 - amount))  # retorna string hex


# Funções auxiliares para preparação de tabelas pca (wide format / tidy data)

def get_time_window_indices(times_ns, window_size_ns):
    """
    Divide o eixo temporal em janelas regulares de tamanho fixo.
    Retorna: (tempo_inicio, tempo_fim_nominal, array_de_indices)
    """
    if len(times_ns) == 0:
        return []
    t_start = times_ns[0]
    t_max = times_ns[-1]
    
    windows = []
    current_start = t_start
    
    while current_start < t_max:
        current_end = current_start + window_size_ns
        indices = np.where((times_ns >= current_start) & (times_ns < current_end))[0]
        
        if len(indices) > 0:
            # AJUSTE: Salvando current_end como o fim nominal exato da janela (ex: 50.0, 100.0...)
            windows.append((current_start, current_end, indices))
            
        current_start = current_end
    return windows

def compute_stats_dictionary(data_array, threshold=0.70):
    """Calcula estatísticas descritivas puras (sempre numéricas)."""
    if len(data_array) == 0:
        return {m: np.nan for m in ["mean", "sd", "median", "min", "max", "fraction_above"]}
    return {
        "mean": float(np.mean(data_array)),
        "sd": float(np.std(data_array)),
        "median": float(np.median(data_array)),
        "min": float(np.min(data_array)),
        "max": float(np.max(data_array)),
        "fraction_above": float(np.mean(data_array >= threshold))
    }


#%%
# Define Plotting Functions


# Native contact map (reference) — binary heatmap of your native contact set.
def plot_native_contact_map_seaborn(pairs, n_res, resids, title="Native contact map (reference)", out_png="NC_native_contact_map.png", out_pdf="native_contact_map.pdf"):
    mat = np.zeros((n_res, n_res), dtype=np.uint8)
    i = pairs[:, 0]
    j = pairs[:, 1]
    mat[i, j] = 1
    mat[j, i] = 1

    sns.set_context("paper")
    sns.set_theme(style="white")
    plt.figure(figsize=(6.5, 6))

    step = max(1, n_res // 15)
    ticks = np.arange(0, n_res, step)
    ticklabels = [str(resids[i]) for i in ticks]

    custom_cmap = LinearSegmentedColormap.from_list("sys_color", ["white", system_color])
    ax = sns.heatmap(
        mat,
        cmap=custom_cmap,
        square=True,
        cbar=False,
        xticklabels=False,
        yticklabels=False
    )

    ax.set_xticks(ticks + 0.5)
    ax.set_yticks(ticks + 0.5)
    ax.set_xticklabels(ticklabels, rotation=0)
    ax.set_yticklabels(ticklabels, rotation=0)

    ax.set_title(title)
    ax.set_xlabel("Resíduo")
    ax.set_ylabel("Resíduo")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    #plt.savefig(out_pdf)
    plt.close()


#Contact occupancy map — heatmap of contact frequency over the trajectory.
def plot_contact_occupancy_map_seaborn(pairs, occ, n_res, resids,
                                      title="Native contact occupancy map",
                                      out_png="NC_contact_occupancy_map.png",
                                      out_pdf="contact_occupancy_map.pdf"):
    mat = np.full((n_res, n_res), np.nan, dtype=np.float64)
    i = pairs[:, 0]
    j = pairs[:, 1]
    mat[i, j] = occ
    mat[j, i] = occ
    np.fill_diagonal(mat, 0.0)

    sns.set_context("paper")
    sns.set_theme(style="white")
    plt.figure(figsize=(7, 6))

    step = max(1, n_res // 15)
    ticks = np.arange(0, n_res, step)
    ticklabels = [str(resids[i]) for i in ticks]

    custom_cmap = LinearSegmentedColormap.from_list("sys_color", ["white", system_color])
    ax = sns.heatmap(
        mat,
        square=True,
        vmin=0, vmax=1,
        cmap=custom_cmap,
        xticklabels=False,
        yticklabels=False,
        cbar_kws={"label": "Ocupância"}
    )

    ax.set_xticks(ticks + 0.5)
    ax.set_yticks(ticks + 0.5)
    ax.set_xticklabels(ticklabels, rotation=0)
    ax.set_yticklabels(ticklabels, rotation=0)

    ax.set_title(title)
    ax.set_xlabel("Resíduo")
    ax.set_ylabel("Resíduo")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    #plt.savefig(out_pdf)
    plt.close()


## PLOTLY
# Time-resolved native contacts (bins × contact index heatmap)
def plot_time_resolved_contacts_plotly(bin_centers_ns, occ_bins,
                                      out_html="time_resolved_contacts_heatmap.html"):
    # Sort contacts by overall occupancy to make structure visible
    overall = np.nanmean(occ_bins, axis=0)
    order = np.argsort(-overall)
    occ_sorted = occ_bins[:, order]  # (n_bins, n_contacts)

    fig = px.imshow(
        occ_sorted.T,
        origin="lower",
        aspect="auto",
        zmin=0, zmax=1,
        labels=dict(
            x="Time bin (index)",
            y="Contact index (sorted)",
            color="Occupancy"
        ),
        title="Time-resolved native contacts (binned)"
    )

    # Better x axis: show time in ns
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(len(bin_centers_ns))),
        ticktext=[f"{t:.1f}" for t in bin_centers_ns],
        title_text="Time (ns, binned centers)"
    )

    fig.update_layout(height=600, width=1000)
    fig.write_html(out_html)
    return fig  # optional: display in notebooks

## SEABORN
# Time-resolved native contacts (bins × contact index heatmap)
def plot_time_resolved_contacts_seaborn(
    bin_centers_ns,
    occ_bins,
    out_png="NC_time_resolved_contacts_heatmap.png",
    out_pdf="time_resolved_contacts_heatmap.pdf",
    max_contacts_to_plot=2000,
    sort_contacts=True,
):
    """
    Seaborn heatmap of time-binned native-contact occupancy:
      x-axis: time bins
      y-axis: contact index (optionally sorted)
      color: occupancy in [0, 1]

    Inputs:
      bin_centers_ns: (n_bins,)
      occ_bins: (n_bins, n_contacts)

    Notes:
      - If you have many contacts (e.g., >10k), plotting all is unreadable and slow.
        max_contacts_to_plot trims the plotted set to the most informative contacts.
    """

    n_bins, n_contacts = occ_bins.shape

    # Sort contacts by overall occupancy (stable/important contacts rise to top)
    data = occ_bins.copy()
    if sort_contacts:
        overall = np.nanmean(data, axis=0)
        order = np.argsort(-overall)
        data = data[:, order]

    # Optionally keep only top contacts to keep plot readable
    if (max_contacts_to_plot is not None) and (n_contacts > max_contacts_to_plot):
        data = data[:, :max_contacts_to_plot]
        n_contacts = data.shape[1]

    # Heatmap expects (rows, cols) -> (contacts, bins)
    data_plot = data.T  # (n_contacts, n_bins)

    # Choose sparse x tick labels (time in ns)
    xtick_step = max(1, n_bins // 10)
    xticks = np.arange(0, n_bins, xtick_step)
    xticklabels = [f"{bin_centers_ns[i]:.1f}" for i in xticks]

    plt.figure(figsize=(10, 6))
    ax = sns.heatmap(
        data_plot,
        vmin=0, vmax=1,
        cmap="viridis",
        cbar_kws={"label": "Occupancy"},
        xticklabels=False,
        yticklabels=False,
    )

    ax.invert_yaxis()

    # Put x ticks back manually (seaborn heatmap uses matrix column indices)
    ax.set_xticks(xticks + 0.5)
    ax.set_xticklabels(xticklabels, rotation=0)

    ax.set_xlabel("Time (ns, binned centers)")
    ax.set_ylabel("Contact index (sorted)" if sort_contacts else "Contact index")
    ax.set_title("Time-resolved native contacts (binned)")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    #plt.savefig(out_pdf)
    plt.close()


# Plot Q for all replicas together
def plot_Q_replicas(replica_results, q_key, time_key, title, out_png, color):
    plt.figure(figsize=(8, 4))

    all_Q = []
    time_ref = None

    # Transparency for replicas lines
    lighten_map = {"Rep. 1": 0.75, "Rep. 2": 0.50, "Rep. 3": 0.25}

    for rep_name, result in replica_results.items():
        times = result[time_key]
        Q = result[q_key]

        if time_ref is None:
            time_ref = times

        all_Q.append(Q)

        sns.lineplot(
            x=times,
            y=Q,
            color=lighten_color(color, lighten_map.get(rep_name, 1.0)),
            linewidth=1,
            alpha=0.75,
            label=rep_name
        )

    all_Q = np.vstack(all_Q)
    mean_Q = all_Q.mean(axis=0)
    sd_Q = all_Q.std(axis=0)

    # Create mean line
    sns.lineplot(x=time_ref, y=mean_Q, color=color, linewidth=1.25, label="mean")

    # SD boundaries
    plt.fill_between(time_ref, mean_Q - sd_Q, mean_Q + sd_Q, color=color, alpha=0.18)

    plt.xlabel("Tempo (ns)")
    plt.ylabel("Q(t)")
    plt.title(title)
    plt.ylim(0, 1.05)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


# Per-residue contact stability (bar chart + TM shading) — TM shading is done via the seaborn/matplotlib axis object (still “seaborn plot”).
# Plot per residue stability with mean±SD
def plot_per_residue_stability_mean_sd(
    resids,
    mean_values,
    sd_values,
    tm_ranges=None,
    title="Per-residue contact stability",
    out_png="per_residue_stability_mean_sd.png",
    color="#333333",
    tm_color="#949494"
):

    plt.figure(figsize=(12, 4))
    ax = plt.gca()

    if tm_ranges is not None:
        for (a, b) in tm_ranges:
            ax.axvspan(a, b, alpha=0.80, color=tm_color)

    sns.lineplot(x=resids, y=mean_values, color=color, linewidth=2, ax=ax)
    
    # SD plotting
    ax.fill_between(
        resids,
        mean_values - sd_values,
        mean_values + sd_values,
        color=color,
        alpha=0.70
    )

    ax.set_xlabel("Resíduo")
    ax.set_ylabel("Ocupância de contato nativo média")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

# Plot top dynamic contacts within one system
def plot_top_dynamic_contacts(
    top_dynamic_df,
    title,
    out_png,
    color="#333333"
):
    df = top_dynamic_df.copy()
    df["contact"] = df["resid_i"].astype(str) + "-" + df["resid_j"].astype(str)

    df = df.sort_values("dynamic_score", ascending=True)

    sns.set_context("paper")
    plt.figure(figsize=(7, max(4, 0.28 * len(df))))

    sns.barplot(
        data=df,
        x="dynamic_score",
        y="contact",
        color=color,
    )

    plt.xlabel("Ocupância entre as réplicas")
    plt.ylabel("Pares de resíduos")
    plt.title(title)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

# Plot top changed contacts between systems
def plot_top_changed_contacts_between_systems(
    top_changed_df,
    title,
    out_png,
    color_positive="#b2182b",
    color_negative="#2166ac"
):
    df = top_changed_df.copy()
    df["contact"] = df["resid_i"].astype(str) + "-" + df["resid_j"].astype(str)

    df = df.sort_values("delta_occupancy", ascending=True)

    colors = [
        color_positive if x > 0 else color_negative
        for x in df["delta_occupancy"]
    ]

    plt.figure(figsize=(7, max(4, 0.28 * len(df))))

    sns.barplot(
            data=df,
            x="delta_occupancy", # I MIGHT NEED TO CHANGE THIS 
            y="contact",
            palette=colors,
            hue="contact",  # Keeps seaborn happy with individual bar coloring
            legend=False,
        )

    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("Δ Ocupância")
    plt.ylabel("Residue pair")
    plt.title(title)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()



# TM Helix Plotting Functions

def plot_helix_dist_heatmap(
    helix_pairs,
    helix_dist_traj_mean,
    tm_helices,
    title,
    out_png,
    cmap="coolwarm_r"
):
    """
    Symmetric heatmap of trajectory-averaged inter-helix distances.

    Each cell shows the mean centroid-to-centroid distance (Å) between the
    intracellular halves of two TM helices, averaged over the full trajectory
    and all replicas. Diagonal is masked (white).

    Colormap coolwarm_r: warm (red) = short distance = helices close together;
    cool (blue) = long distance = helices far apart.

    Parameters
    ----------
    helix_pairs : list of tuples
        All (label_i, label_j) pairs computed.
    helix_dist_traj_mean : dict
        {(label_i, label_j): mean_distance_float}.
    tm_helices : dict
        {label: (res_start, res_end)} — used only to get ordered helix labels.
    title : str
    out_png : str
    cmap : str
        Matplotlib/seaborn colormap name.
    """
    labels = list(tm_helices.keys())
    n = len(labels)
    label_to_idx = {l: i for i, l in enumerate(labels)}

    # Color map de system_color para o branco
    custom_cmap = LinearSegmentedColormap.from_list("sys_color", ["white", system_color])

    # Build symmetric distance matrix; NaN on diagonal (masked)
    mat = np.full((n, n), np.nan)
    for (li, lj), val in helix_dist_traj_mean.items():
        i, j = label_to_idx[li], label_to_idx[lj]
        mat[i, j] = val
        mat[j, i] = val  # symmetric

    fig, ax = plt.subplots(figsize=(max(5, n * 0.9), max(4, n * 0.8)))

    # Create a mask for the diagonal (NaN cells)
    mask = np.isnan(mat)

    sns.heatmap(
        mat,
        ax=ax,
        mask=mask,
        annot=True,
        fmt=".1f",
        cmap=custom_cmap,
        square=True,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Distância média entre centroides\nda metade inferior das alfa-hélices (Å)"},
        xticklabels=labels,
        yticklabels=labels,
    )

    ax.set_title(title)
    ax.set_xlabel("Hélice TM")
    ax.set_ylabel("Hélice TM")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def plot_helix_dist_timeseries(
    replica_results,
    helix_dist_mean,
    helix_dist_sd,
    helix_pairs,
    helix_times_ns,
    title,
    out_png,
    color
):
    """
    Multi-panel time series of pairwise inter-helix distances.

    One subplot per helix pair, arranged in a grid. Each subplot shows:
      - 3 replica traces (thin, alpha=0.25) in system color
      - Mean trace (thick line) in system color
      - ±1 SD shaded band

    Parameters
    ----------
    replica_results : dict
        {rep_name: result_dict} — each result_dict has "helix_dist" key.
    helix_dist_mean : dict
        {pair: (n_frames,) mean array}.
    helix_dist_sd : dict
        {pair: (n_frames,) SD array}.
    helix_pairs : list of tuples
    helix_times_ns : np.ndarray
        Shared time axis (ns).
    title : str
        Figure-level title (system name).
    out_png : str
    color : str
        System color hex string.
    """
    n_pairs = len(helix_pairs)
    # Grid layout: as square as possible
    n_cols = int(np.ceil(np.sqrt(n_pairs)))
    n_rows = int(np.ceil(n_pairs / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 3.5, n_rows * 2.8),
        sharex=False, sharey=False
    )
    # Flatten axes array for easy indexing (handles 1D and 2D cases)
    axes_flat = np.array(axes).flatten()

    for idx, pair in enumerate(helix_pairs):
        ax = axes_flat[idx]
        label_i, label_j = pair

        # Plot individual replicas (thin, transparent)
        for rep_name, result in replica_results.items():
                    sns.lineplot(
                        x=helix_times_ns,
                        y=result["helix_dist"][pair],
                        color=color,
                        alpha=0.25,
                        linewidth=0.8,
                        label=rep_name,
                        ax=ax,
                    )

        # Plot mean ± SD
        mean = helix_dist_mean[pair]
        sd   = helix_dist_sd[pair]
        sns.lineplot(x=helix_times_ns, y=mean, color=color, linewidth=2.0, label="mean", ax=ax)
        ax.fill_between(helix_times_ns, mean - sd, mean + sd, color=color, alpha=0.18)

        # Custom panel aesthetics mapping
        ax.set_title(f"{label_i}–{label_j}", fontsize=9)
        ax.set_xlabel("Tempo (ns)", fontsize=7)
        ax.set_ylabel("Distância (Å)", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.get_legend().remove() # remover legendas dos subplots

    # Hide any unused subplots (when n_pairs < n_rows * n_cols)
    for idx in range(n_pairs, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle(f"Distância inter-hélices das metades inferiores — {title}", y=1.01)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


def plot_helix_top_dynamic(
    helix_pairs,
    helix_dist_traj_sd,
    title,
    out_png,
    color,
    top_n=None
):
    """
    Horizontal bar chart of the most dynamically variable helix pairs.

    Bars are sorted so the most dynamic pair (highest trajectory-averaged SD)
    appears at the top. This is the helix-level analogue of plot_top_dynamic_contacts.

    Parameters
    ----------
    helix_pairs : list of tuples
    helix_dist_traj_sd : dict
        {pair: trajectory_averaged_SD_float}.
    title : str
    out_png : str
    color : str
        System color hex string.
    top_n : int or None
        If set, show only the top N most dynamic pairs. None = show all.
    """
    # Build a DataFrame for easy sorting
    df = pd.DataFrame([
        {"pair": f"{li}–{lj}",
         "distance_sd": helix_dist_traj_sd[(li, lj)]}
        for (li, lj) in helix_pairs
    ])
    df = df.sort_values("distance_sd", ascending=False)
    if top_n is not None:
        df = df.head(top_n)

    # Sort ascending for horizontal bar chart (most dynamic at top)
    df = df.sort_values("distance_sd", ascending=True)

    plt.figure(figsize=(6, max(3, 0.4 * len(df))))

    sns.barplot(
        data=df,
        x="distance_sd",
        y="pair",
        color=color,
    )

    plt.xlabel("Distâncias (Å)")
    plt.ylabel("Par de hélices")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def plot_helix_angle_timeseries(
    replica_results,
    helix_angle_mean,
    helix_angle_sd,
    helix_pairs,
    helix_times_ns,
    smooth_window,
    title,
    out_png,
    color
):
    """
    Multi-panel time series of pairwise helix crossing angles (smoothed).

    Same layout as plot_helix_dist_timeseries. Crossing angles are already
    smoothed inside compute_interhelix_distances_and_angles(); this function
    just plots them. Y-axis is fixed to [0°, 90°].

    Parameters
    ----------
    replica_results : dict
        {rep_name: result_dict} — each result_dict has "helix_angle" key.
    helix_angle_mean : dict
        {pair: (n_frames,) mean smoothed angle array}.
    helix_angle_sd : dict
        {pair: (n_frames,) SD array}.
    helix_pairs : list of tuples
    helix_times_ns : np.ndarray
    smooth_window : int
        Used only for the subtitle note.
    title : str
    out_png : str
    color : str
    """
    n_pairs = len(helix_pairs)
    n_cols = int(np.ceil(np.sqrt(n_pairs)))
    n_rows = int(np.ceil(n_pairs / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 3.5, n_rows * 2.8),
        sharex=False, sharey=False
    )
    axes_flat = np.array(axes).flatten()

    for idx, pair in enumerate(helix_pairs):
        ax = axes_flat[idx]
        label_i, label_j = pair

        # Plot individual replicas
        for rep_name, result in replica_results.items():
            sns.lineplot(
                x=helix_times_ns,
                y=result["helix_angle"][pair],
                color=color,
                alpha=0.25,
                linewidth=0.8,
                label=rep_name,
                ax=ax,
            )

        # Plot mean ± SD
        mean = helix_angle_mean[pair]
        sd   = helix_angle_sd[pair]
        sns.lineplot(x=helix_times_ns, y=mean, color=color, linewidth=2.0, label="mean", ax=ax)
        ax.fill_between(helix_times_ns, mean - sd, mean + sd, color=color, alpha=0.18)

        ax.set_ylim(0, 90)
        ax.set_title(f"{label_i}–{label_j}", fontsize=9)
        ax.set_xlabel("Tempo (ns)", fontsize=7)
        ax.set_ylabel("Ângulo de cruzamento (°)", fontsize=7)
        ax.tick_params(labelsize=7)

        # Remove automated subplot legend overlays to keep layout clean
        ax.get_legend().remove()

    # Hide unused subplots
    for idx in range(n_pairs, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle(
        f"Ângulos de cruzamento entre as metades inferiores das hélices TM — {title}"
        f"\n(smoothed, {smooth_window}-frame rolling mean)", y=1.01
    )
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()



##############
# Run the script
##############

#%%
# Run all replicas

replica_results = {}

print("Starting Replicas Analyses\n\n")
for rep_name, traj_files in replicas.items():
    replica_results[rep_name] = analyze_replica(
        rep_name=rep_name,
        traj_files=traj_files,
        psf_path=psf_path,
        ref_u=ref_u
    )
print("\n\nFinished Replicas Analyses\n\n")

# Use first replica for shared objects
first_rep = next(iter(replica_results.values()))

resids = first_rep["resids"]
pairs_ca = first_rep["pairs_ca"]
pairs_heavy = first_rep["pairs_heavy"]
n_res = len(resids)


# Run functions
print("Running Functions (Q(t), occ, per_res, top_dynamic)\n")
Q_global_mean, Q_global_sd = mean_sd_across_replicas(replica_results, "Q_global")
Q_pack_mean, Q_pack_sd = mean_sd_across_replicas(replica_results, "Q_pack")

occ_ca_mean, occ_ca_sd = mean_sd_across_replicas(replica_results, "occ_ca")
occ_heavy_mean, occ_heavy_sd = mean_sd_across_replicas(replica_results, "occ_heavy")

per_res_ca_mean, per_res_ca_sd = mean_sd_across_replicas(replica_results, "per_res_stability_ca")
per_res_heavy_mean, per_res_heavy_sd = mean_sd_across_replicas(replica_results, "per_res_stability_heavy")

top_dynamic_ca = extract_top_dynamic_contacts(pairs_ca, resids, occ_ca_mean, occ_ca_sd, top_n=25)
top_dynamic_heavy = extract_top_dynamic_contacts(pairs_heavy, resids, occ_heavy_mean, occ_heavy_sd, top_n=25)
top_dynamic_ca.to_csv(out_dynamic_CA8_csv, index=False)
top_dynamic_heavy.to_csv(out_dynamic_HA_csv, index=False)


# Helix inter-distance and crossing angle — aggregation

# Collect all helix pair keys from the first replica
# Each key is a tuple like ("TM1", "TM2")
helix_pairs = list(next(iter(replica_results.values()))["helix_dist"].keys())
helix_times_ns = first_rep["helix_times_ns"]  # shared time axis (same for all replicas)

helix_dist_mean  = {}   # pair -> (n_frames,) mean distance across replicas
helix_dist_sd    = {}   # pair -> (n_frames,) SD distance across replicas
helix_angle_mean = {}   # pair -> (n_frames,) mean crossing angle across replicas
helix_angle_sd   = {}   # pair -> (n_frames,) SD crossing angle across replicas

for pair in helix_pairs:
    # Stack replicas: shape (n_replicas, n_frames)
    dist_stack  = np.vstack([r["helix_dist"][pair]  for r in replica_results.values()])
    angle_stack = np.vstack([r["helix_angle"][pair] for r in replica_results.values()])
    helix_dist_mean[pair]  = dist_stack.mean(axis=0)
    helix_dist_sd[pair]    = dist_stack.std(axis=0)
    helix_angle_mean[pair] = angle_stack.mean(axis=0)
    helix_angle_sd[pair]   = angle_stack.std(axis=0)

# Trajectory-averaged mean distance per pair (scalar per pair, used for heatmap and CSV)
helix_dist_traj_mean = {pair: helix_dist_mean[pair].mean() for pair in helix_pairs}
# Trajectory-averaged SD per pair (scalar per pair, used for "top dynamic" bar chart)
helix_dist_traj_sd   = {pair: helix_dist_sd[pair].mean()   for pair in helix_pairs}

# Save trajectory-averaged distances to CSV
helix_dist_df = pd.DataFrame([
    {
        "helix_i": pair[0],
        "helix_j": pair[1],
        "mean_distance_A": helix_dist_traj_mean[pair],
        "mean_sd_A": helix_dist_traj_sd[pair],
    }
    for pair in helix_pairs
])
helix_dist_df.to_csv(out_helix_dist_csv, index=False)
print(f"Saved helix pairwise distances to {out_helix_dist_csv}")


print("Finished Functions (Q(t), occ, per_res, top_dynamic)\n\n")

# # Quando tiver mais de um sistema feito:
# top_changed_ca, all_changed_ca = compare_contact_occupancy_between_systems(
#     pairs_ca,
#     resids,
#     occ_ca_mean_APO,
#     occ_ca_mean_LPC,
#     label_A="APO",
#     label_B="LPC",
#     top_n=25
# )
# top_changed_heavy, all_changed_heavy = compare_contact_occupancy_between_systems(
#     pairs_heavy,
#     resids,
#     occ_heavy_mean_APO,
#     occ_heavy_mean_LPC,
#     label_A="APO",
#     label_B="LPC",
#     top_n=25
# )

## occ_ca_mean_APO comes from occ_ca_mean, occ_ca_sd = mean_sd_across_replicas(replica_results_APO,"occ_ca")
## ^^ olhar na conversa quando e como cada uma dessas variáveis é feita


# Exportação de dados formatados para pca (tabela larga / tidy data)

print("\n--> Gerando e exportando as matrizes isoladas para PCA...")

window_size_ns = 50.0   # Tamanho da janela temporal (em ns)
q_threshold = 0.70      # Threshold de estabilidade para Q
pca_out_dir = os.path.join(out_dir, "pca_tables")
os.makedirs(pca_out_dir, exist_ok=True)

# Listas separadas para evitar misturar unidades amostrais e NaNs
summary_q_global_rows  = []
summary_q_packing_rows = []
window_q_global_rows   = []
window_q_packing_rows  = []

summary_dist_rows  = []
summary_angle_rows = []
window_dist_rows   = []
window_angle_rows  = []

for rep_name, res in replica_results.items():
    
    # A. CONTATOS NATIVOS (GLOBAL vs PACKING)
    times_ns = res["times_ns"]
    q_glob = res["Q_global"]
    q_pack = res["Q_pack"]
    n_native_ca = len(res["pairs_ca"])
    n_native_heavy = len(res["pairs_heavy"])
    
    # A1. Replica Summary (Com estatísticas completas)
    stats_g_full = compute_stats_dictionary(q_glob, threshold=q_threshold)
    stats_p_full = compute_stats_dictionary(q_pack, threshold=q_threshold)
    
    summary_q_global_rows.append({
        "system": system_name, "replica": rep_name, "sample_type": "replica_summary",
        "time_start_ns": times_ns[0], "time_end_ns": times_ns[-1], "metric": "Q_global",
        "Q_mean": stats_g_full["mean"], "Q_sd": stats_g_full["sd"], "Q_median": stats_g_full["median"],
        "Q_min": stats_g_full["min"], "Q_max": stats_g_full["max"], "fraction_Q_above_threshold": stats_g_full["fraction_above"], "n_native_contacts": n_native_ca
    })
    summary_q_packing_rows.append({
        "system": system_name, "replica": rep_name, "sample_type": "replica_summary",
        "time_start_ns": times_ns[0], "time_end_ns": times_ns[-1], "metric": "Q_packing",
        "Q_mean": stats_p_full["mean"], "Q_sd": stats_p_full["sd"], "Q_median": stats_p_full["median"],
        "Q_min": stats_p_full["min"], "Q_max": stats_p_full["max"], "fraction_Q_above_threshold": stats_p_full["fraction_above"], "n_native_contacts": n_native_heavy
    })
    
    # A2. Time Windows (Apenas métricas diretas, sem colunas de variabilidade para evitar redundância)
    windows = get_time_window_indices(times_ns, window_size_ns)
    for t_start, t_end, idxs in windows:
        window_q_global_rows.append({
            "system": system_name, "replica": rep_name, "sample_type": "time_window",
            "time_start_ns": t_start, "time_end_ns": t_end, "metric": "Q_global", # t_end agora é nominal!
            "Q_mean": float(np.mean(q_glob[idxs])), "n_native_contacts": n_native_ca
        })
        window_q_packing_rows.append({
            "system": system_name, "replica": rep_name, "sample_type": "time_window",
            "time_start_ns": t_start, "time_end_ns": t_end, "metric": "Q_packing", # t_end agora é nominal!
            "Q_mean": float(np.mean(q_pack[idxs])), "n_native_contacts": n_native_heavy
        })

    # B. HÉLICES (ORDEM FIXA DE COLUNAS GARANTIDA POR SORTED)
    h_times = res["helix_times_ns"]
    h_dist_dict = res["helix_dist"]
    h_angle_dict = res["helix_angle"]
    
    # REGRA DE OURO: sorted() garante que TM1_TM2 venha antes de TM1_TM3 em qualquer sistema!
    helix_pairs = sorted(list(h_dist_dict.keys()))
    
    # B1. Replica Summary Base Dictionaries
    row_d_summary = {"system": system_name, "replica": rep_name, "sample_type": "replica_summary", "time_start_ns": h_times[0], "time_end_ns": h_times[-1], "metric": "helix_distance"}
    row_a_summary = {"system": system_name, "replica": rep_name, "sample_type": "replica_summary", "time_start_ns": h_times[0], "time_end_ns": h_times[-1], "metric": "helix_angle"}
    
    for pair in helix_pairs:
        pair_label = f"{pair[0]}_{pair[1]}"
        # Adiciona médias e desvios na tabela de resumos
        row_d_summary[f"{pair_label}_dist_mean"] = float(np.mean(h_dist_dict[pair]))
        row_d_summary[f"{pair_label}_dist_sd"]   = float(np.std(h_dist_dict[pair]))
        row_a_summary[f"{pair_label}_angle_mean"] = float(np.mean(h_angle_dict[pair]))
        row_a_summary[f"{pair_label}_angle_sd"]  = float(np.std(h_angle_dict[pair]))
        
    summary_dist_rows.append(row_d_summary)
    summary_angle_rows.append(row_a_summary)
    
    # B2. Time Windows (Limpas: SEM as colunas _sd para exterminar os NaNs)
    h_windows = get_time_window_indices(h_times, window_size_ns)
    for t_start, t_end, idxs in h_windows:
        row_d_win = {"system": system_name, "replica": rep_name, "sample_type": "time_window", "time_start_ns": t_start, "time_end_ns": t_end, "metric": "helix_distance"}
        row_a_win = {"system": system_name, "replica": rep_name, "sample_type": "time_window", "time_start_ns": t_start, "time_end_ns": t_end, "metric": "helix_angle"}
        
        for pair in helix_pairs:
            pair_label = f"{pair[0]}_{pair[1]}"
            # Apenas a média da janela entra aqui
            row_d_win[f"{pair_label}_dist_mean"] = float(np.mean(h_dist_dict[pair][idxs]))
            row_a_win[f"{pair_label}_angle_mean"] = float(np.mean(h_angle_dict[pair][idxs]))
            
        window_dist_rows.append(row_d_win)
        window_angle_rows.append(row_a_win)

# SALVAMENTO INDEPENDENTE (ARQUIVOS TOTALMENTE SEPARADOS)
# Dicionário de mapeamento para automatizar a gravação limpa no disco
exports = {
    "PCA_summary_contacts_global.csv": summary_q_global_rows,
    "PCA_summary_contacts_packing.csv": summary_q_packing_rows,
    "PCA_window_contacts_global.csv": window_q_global_rows,
    "PCA_window_contacts_packing.csv": window_q_packing_rows,
    "PCA_summary_helix_distances.csv": summary_dist_rows,
    "PCA_summary_helix_angles.csv": summary_angle_rows,
    "PCA_window_helix_distances.csv": window_dist_rows,
    "PCA_window_helix_angles.csv": window_angle_rows
}

for filename, rows in exports.items():
    df = pd.DataFrame(rows)
    path = os.path.join(pca_out_dir, f"{filename.split('.csv')[0]}_{system_name}.csv")
    df.to_csv(path, index=False)
    print(f"   [OK] {filename.split('.csv')[0]} salvo em: {path}")

print("--> Exportação concluída! Seus arquivos estão blindados contra NaNs e prontos para o PCA.")




#%%
# Plot the Graphs
print("Plotting\n\n")

n_res = len(resids) 

# All replicas together

plot_Q_replicas(
    replica_results,
    q_key="Q_global",
    time_key="times_ns",
    title=f"Estabilidade gobal de enovelamento — {system_name}\n(CA, 8 Å)",
    out_png=out_Q_seaborn_CA8,
    color=system_color
)

plot_Q_replicas(
    replica_results,
    q_key="Q_pack",
    time_key="times_ns_h",
    title=f"Estabilidade de empacotamento — {system_name}\n(heavy atoms, 4.5 Å)",
    out_png=out_Q_seaborn_HA,
    color=system_color
)

plot_per_residue_stability_mean_sd(
    resids,
    per_res_ca_mean,
    per_res_ca_sd,
    tm_ranges=tm_ranges,
    title=f"Estabilidade global por resíduo — {system_name}\n(CA, 8 Å)",
    out_png=out_per_residue_stability_seaborn_CA8,
    color=system_color
)

plot_per_residue_stability_mean_sd(
    resids,
    per_res_heavy_mean,
    per_res_heavy_sd,
    tm_ranges=tm_ranges,
    title=f"Estabilidade de empacotamento por resíduo — {system_name}\n(heavy atoms, 4.5 Å)",
    out_png=out_per_residue_stability_seaborn_HA,
    color=system_color
)

plot_native_contact_map_seaborn(
    pairs_ca,
    n_res,
    resids,
    title=f"Mapa referência de contatos nativos — {system_name}\n(CA, 8 Å)",
    out_png=out_native_contact_map_seaborn_CA8
)

plot_native_contact_map_seaborn(
    pairs_heavy,
    n_res,
    resids,
    title=f"Mapa referência de contatos nativos — {system_name}\n(heavy atoms, 4.5 Å)",
    out_png=out_native_contact_map_seaborn_HA
)


occ_bins_stack = np.stack([r["occ_bins"] for r in replica_results.values()])
occ_bins_mean = occ_bins_stack.mean(axis=0)
bin_centers_ns = first_rep["bin_centers_ns"]

plot_contact_occupancy_map_seaborn(
    pairs_ca,
    occ_ca_mean,
    n_res,
    resids,
    title= f"Mapa de ocupância de contatos nativos — {system_name}\n(CA, 8 Å)",
    out_png=out_contact_occupancy_map_seaborn_CA8
)

plot_contact_occupancy_map_seaborn(
    pairs_heavy,
    occ_heavy_mean,
    n_res,
    resids,
    title=f"Mapa de ocupância de contatos nativos — {system_name}\n(heavy atoms, 4.5 Å)",
    out_png=out_contact_occupancy_map_seaborn_HA
)


# plot_time_resolved_contacts_seaborn(
#     bin_centers_ns,
#     occ_bins_mean,
#     out_png=out_time_resolved_contacts_seaborn
# )
# 
# plot_time_resolved_contacts_plotly(
#     bin_centers_ns,
#     occ_bins_mean,
#     out_html=out_time_resolved_contacts_plotly
# )


plot_top_dynamic_contacts(
    top_dynamic_ca,
    title=f"Principais contatos dinâmicos entre Cα — {system_name}",
    out_png=out_top_dynamic_contacts_CA8,
    color=system_color
)

plot_top_dynamic_contacts(
    top_dynamic_heavy,
    title=f"Principais contatos dinâmicos de enovelamento — {system_name}",
    out_png=out_top_dynamic_contacts_HA,
    color=system_color
)


# TM Helix inter-distance and crossing angle plots

plot_helix_dist_heatmap(
    helix_pairs=helix_pairs,
    helix_dist_traj_mean=helix_dist_traj_mean,
    tm_helices=tm_helices,
    title=f"Distância média inter-hélice das metades inferiores — {system_name}",
    out_png=out_helix_dist_heatmap,
)

plot_helix_dist_timeseries(
    replica_results=replica_results,
    helix_dist_mean=helix_dist_mean,
    helix_dist_sd=helix_dist_sd,
    helix_pairs=helix_pairs,
    helix_times_ns=helix_times_ns,
    title=system_name,
    out_png=out_helix_dist_timeseries,
    color=system_color,
)

plot_helix_top_dynamic(
    helix_pairs=helix_pairs,
    helix_dist_traj_sd=helix_dist_traj_sd,
    title=f"Pares de hélices dinamincamente mais variáveis — {system_name}",
    out_png=out_helix_top_dynamic,
    color=system_color,
)

plot_helix_angle_timeseries(
    replica_results=replica_results,
    helix_angle_mean=helix_angle_mean,
    helix_angle_sd=helix_angle_sd,
    helix_pairs=helix_pairs,
    helix_times_ns=helix_times_ns,
    smooth_window=crossing_angle_smooth_window,
    title=system_name,
    out_png=out_helix_angle_timeseries,
    color=system_color,
)




# # Quando tiver mais de um feito e for comparar:
# plot_top_changed_contacts_between_systems(
#     top_changed_heavy,
#     title="Top ligand-induced packing contact changes: LPC vs APO",
#     out_png="NC_top_changed_HA_LPC_vs_APO.png"
# )

print(f"\nDone with Native Contacts — {system_name}")
print(f"Outputs saved at {out_dir} as \"NC_[...]\" and  as \"HX_[...]\"")

# %%
