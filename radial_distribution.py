"""
Análise de distribuição radial 2D (lateral) entre a proteína e cada classe de lipídio
Proteína como referência central; RDF calculado no plano XY (lateral à membrana)
Separação por folheto (superior/inferior) usando média Z dos fosfatos como midplane
3 janelas temporais: início (0-100 ns), meio (150-250 ns), fim (300-400 ns)
3 réplicas: resultados salvos por réplica e agregados (média ± DP)

conda activate mdanalyses
"""

##############
# Define all
##############
print("######################################")
print("### Running Radial Distribution analysis ###")
print("######################################\n\n")
print("Imports, defining Variables and Functions\n\n")

#%%
# Imports

import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.transformations import fit_rot_trans
from lipyphilic.leaflets.assign_leaflets import AssignLeaflets  # kept for potential future use
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap


#%%
# Changeable variables

# Set system info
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

# Output directory
out_dir = f"{path_dcd}/out_analyses/"


#%%
# Fixed variables

# Lipid definitions

# All lipid resnames present in the membrane (used for leaflet assignment)
all_lipids = ["CHL1", "SLPI", "DSM", "ERG", "POPC", "PLPS", "DOPE", "PSPG", "CER2", "POGL"]

# Dict mapping each lipid class to its headgroup atom name - Used to select one representative atom per lipid molecule for the RDF
lipid_headgroups = {
    "POPC": "P",    # phosphocholine phosphorus
    "PLPS": "P",    # phosphoserine phosphorus
    "DOPE": "P",    # phosphoethanolamine phosphorus
    "PSPG": "P",    # phosphoglycerol phosphorus
    "SLPI": "P",    # phosphoinositol phosphorus
    "DSM":  "P",    # dihydrosphingomyelin phosphorus
    "CER2": "O3",   # ceramide C1 hydroxyl oxygen
    "CHL1": "O3",   # cholesterol hydroxyl oxygen
    "ERG":  "O3",   # ergosterol hydroxyl oxygen
    "POGL": "O11",  # diacylglycerol glycerol oxygen
}

# Phospholipid resnames whose P atoms define the bilayer midplane Z
# These all sit at the same interfacial depth → unbiased midplane estimate
# Sterols, ceramide, and DAG sit at different depths and are excluded here
phospholipid_resnames = ["POPC", "PLPS", "DOPE", "PSPG", "SLPI", "DSM"]

# MDAnalysis selection string for midplane Z calculation
# Selects only the phosphorus atoms of phospholipids
midplane_sel = (
    f"resname {' '.join(phospholipid_resnames)} and name P"
)


# Protein selection

# Full protein selection (used for COM calculation)
prot_sel = "segid PROA and protein"


# Time windows
# Each window is defined as (start_frame, end_frame, label)
# frame_dt_ns = 0.01 ns/frame → 1 ns = 100 frames
# begin : 0–100 ns   → frames 0–9,999
# mid   : 150–250 ns → frames 15,000–24,999
# end   : 300–400 ns → frames 30,000–39,999
# Gaps between windows are intentional to avoid transition-zone contamination

time_windows = {
    "begin": (0,     9_999),
    "mid":   (15_000, 24_999),
    "end":   (30_000, 39_999),
}

# Simulation time parameters
timestep_fs  = 2       # integration timestep in femtoseconds
dcdfreq      = 5000    # frames saved every N steps
frame_dt_ns  = timestep_fs * dcdfreq / 1e6   # 0.01 ns per saved frame
frame_dt_ps  = frame_dt_ns * 1000.0          # 10 ps per saved frame

# RDF parameters
bin_width_A  = 0.5   # histogram bin width in Ångströms
frame_stride = 10    # analyse every Nth frame (10 → 10x speedup, minimal stat loss)
# r_max is computed dynamically from box dimensions (see get_rmax_from_universe())

# Seaborn style
sns.set_context("paper")
sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})

# Output names
# CSV subfolder (created at runtime if it doesn't exist)
csv_dir = os.path.join(out_dir, "csv")

# Per-replica CSV template:
#   csv/rdf_<LIPID>_<LEAFLET>_<WINDOW>_<REPLICA>.csv  →  columns: r_A, gr
# Aggregated CSV template:
#   csv/rdf_<LIPID>_<LEAFLET>_<WINDOW>_ALLREPS.csv    →  columns: r_A, gr_mean, gr_std, gr_Rep1, gr_Rep2, gr_Rep3

# Per-lipid PNG template:
#   rdf_<LIPID>_<system_name>.png
#   Layout: 2 rows (upper/lower leaflet) × 3 columns (begin/mid/end)


#%%
# Define Functions

def load_universe(psf_path, traj_list):
    """
    Load a MDAnalysis Universe from a PSF topology and one or more DCD files.
    If multiple DCDs are provided, MDAnalysis concatenates them automatically.

    Parameters
    ----------
    psf_path  : str  — path to the .psf topology file
    traj_list : list — list of .dcd trajectory file paths (one or more)

    Returns
    -------
    u : MDAnalysis.Universe
    """
    u = mda.Universe(psf_path, *traj_list)
    print(f"  Loaded universe: {len(u.trajectory)} frames, {u.atoms.n_atoms} atoms")
    return u

def get_rmax_from_universe(u, window_frames, stride):
    """
    Compute a safe r_max for the 2D RDF as min(Lx, Ly) / 2, evaluated over
    all analysed frames in the window and taking the minimum across frames.

    This ensures the half-box rule is never violated: the RDF is only valid
    up to half the smallest periodic box dimension in XY.

    Parameters
    ----------
    u             : MDAnalysis.Universe
    window_frames : range or list — frame indices to analyse
    stride        : int — step size for frame iteration

    Returns
    -------
    r_max : float — safe maximum radius in Ångströms
    """
    r_max_values = []
    for ts in u.trajectory[window_frames.start:window_frames.stop:stride]:
        lx, ly = ts.dimensions[0], ts.dimensions[1]
        r_max_values.append(min(lx, ly) / 2.0)
    r_max = min(r_max_values)
    print(f"  r_max determined from box dimensions: {r_max:.2f} Å")
    return r_max

def compute_midplane_z(phospholipid_atoms):
    """
    Compute the bilayer midplane Z as the mean Z of phospholipid headgroup atoms.

    Only phospholipid P atoms are used (not sterols, ceramide, or DAG) because
    they all sit at the same interfacial depth, giving an unbiased midplane estimate.

    Parameters
    ----------
    phospholipid_atoms : MDAnalysis.AtomGroup — P atoms of phospholipids

    Returns
    -------
    midplane_z : float — mean Z coordinate in Ångströms
    """
    return float(phospholipid_atoms.positions[:, 2].mean())

def assign_leaflets(headgroup_positions, midplane_z):
    """
    Assign lipid headgroup atoms to upper or lower leaflet based on their Z
    position relative to the bilayer midplane.

    Parameters
    ----------
    headgroup_positions : np.ndarray, shape (N, 3) — XYZ positions of headgroup atoms
    midplane_z          : float — bilayer midplane Z coordinate

    Returns
    -------
    upper_mask : np.ndarray of bool — True for atoms in the upper leaflet (Z > midplane)
    lower_mask : np.ndarray of bool — True for atoms in the lower leaflet (Z < midplane)
    """
    z = headgroup_positions[:, 2]
    upper_mask = z > midplane_z
    lower_mask = z < midplane_z
    return upper_mask, lower_mask


def compute_2d_rdf_window(u, prot_sel, lipid_headgroups, midplane_sel,
                           window_frames, stride, bin_width, r_max):
    """
    Compute the 2D lateral RDF for each lipid class and each leaflet over a
    given time window.

    For each frame:
      1. Compute protein COM projected onto XY → reference point (px, py)
      2. Compute bilayer midplane Z from phospholipid P atoms
      3. For each lipid class:
           a. Select headgroup atoms
           b. Split into upper/lower leaflet by Z vs midplane
           c. Compute 2D Euclidean distances from (px, py) to each lipid XY
           d. Accumulate into distance histogram

    After all frames:
      4. Normalise histogram to g(r) using 2D annular area and mean 2D density

    Parameters
    ----------
    u               : MDAnalysis.Universe
    prot_sel        : str  — MDAnalysis selection string for the protein
    lipid_headgroups: dict — {resname: headgroup_atom_name}
    midplane_sel    : str  — selection string for phospholipid P atoms (midplane)
    window_frames   : range — frame index range for this window
    stride          : int  — analyse every Nth frame
    bin_width       : float — histogram bin width in Å
    r_max           : float — maximum radius in Å

    Returns
    -------
    r_bins : np.ndarray — bin centres in Å
    results : dict — {lipid: {"upper": g(r) array, "lower": g(r) array}}
    """
    # Build r bin edges and centres
    bin_edges = np.arange(0, r_max + bin_width, bin_width)
    r_bins    = 0.5 * (bin_edges[:-1] + bin_edges[1:])   # bin centres
    n_bins    = len(r_bins)

    # Pre-select atom groups (done once outside the frame loop for efficiency)
    protein_atoms   = u.select_atoms(prot_sel)
    midplane_atoms  = u.select_atoms(midplane_sel)

    # Pre-select headgroup atoms for each lipid class
    lipid_atoms = {
        resname: u.select_atoms(f"resname {resname} and name {atom}")
        for resname, atom in lipid_headgroups.items()
    }

    # Accumulators: counts[lipid][leaflet] = histogram array
    counts = {
        resname: {"upper": np.zeros(n_bins), "lower": np.zeros(n_bins)}
        for resname in lipid_headgroups
    }

    # Accumulators for normalisation: track n_lipids and box area per frame
    n_lipids_sum  = {
        resname: {"upper": 0.0, "lower": 0.0}
        for resname in lipid_headgroups
    }
    box_area_sum  = 0.0
    n_frames_used = 0

    # Frame loop
    for ts in u.trajectory[window_frames.start:window_frames.stop:stride]:

        # 1. Protein COM projected onto XY
        prot_com = protein_atoms.center_of_mass()
        px, py   = prot_com[0], prot_com[1]

        # 2. Bilayer midplane Z (recomputed every frame to handle slow drift)
        midplane_z = compute_midplane_z(midplane_atoms)

        # 3. Box area for 2D density normalisation
        lx, ly = ts.dimensions[0], ts.dimensions[1]
        box_area_sum += lx * ly

        n_frames_used += 1

        # 4. Per-lipid RDF accumulation
        for resname, atoms in lipid_atoms.items():
            if atoms.n_atoms == 0:
                continue

            pos = atoms.positions   # shape (N, 3)

            # Assign to leaflets based on Z vs midplane
            upper_mask, lower_mask = assign_leaflets(pos, midplane_z)

            for leaflet, mask in [("upper", upper_mask), ("lower", lower_mask)]:
                leaflet_pos = pos[mask]
                if leaflet_pos.shape[0] == 0:
                    continue

                # 2D Euclidean distances in XY plane only (Z ignored)
                dx = leaflet_pos[:, 0] - px
                dy = leaflet_pos[:, 1] - py
                distances = np.sqrt(dx**2 + dy**2)

                # Keep only distances within r_max
                distances = distances[distances < r_max]

                # Accumulate into histogram
                hist, _ = np.histogram(distances, bins=bin_edges)
                counts[resname][leaflet] += hist

                # Track number of lipids in this leaflet for normalisation
                n_lipids_sum[resname][leaflet] += leaflet_pos.shape[0]

    # Normalisation
    # g(r) = counts(r) / (2π r Δr × ρ₂D × N_frames)
    # where ρ₂D = mean_n_lipids / mean_box_area  (mean 2D number density)
    mean_box_area = box_area_sum / n_frames_used

    results = {}
    for resname in lipid_headgroups:
        results[resname] = {}
        for leaflet in ("upper", "lower"):
            mean_n = n_lipids_sum[resname][leaflet] / n_frames_used

            if mean_n == 0 or mean_box_area == 0:
                # No lipids in this leaflet for this class → return zeros
                results[resname][leaflet] = np.zeros(n_bins)
                continue

            rho_2d = mean_n / mean_box_area   # mean 2D number density (atoms/Å²)

            # 2D annular area of each shell: A(r) = 2π r Δr
            annular_area = 2.0 * np.pi * r_bins * bin_width

            # Normalise: divide by expected counts in a random (ideal gas) distribution
            expected = rho_2d * annular_area * n_frames_used
            with np.errstate(divide="ignore", invalid="ignore"):
                gr = np.where(expected > 0, counts[resname][leaflet] / expected, 0.0)

            results[resname][leaflet] = gr

    print(f"  Frames used: {n_frames_used} (stride={stride})")
    return r_bins, results

def save_rdf_csv(r_bins, gr, lipid, leaflet, window, replica, csv_dir):
    """
    Save a single per-replica g(r) curve to CSV.

    Parameters
    ----------
    r_bins  : np.ndarray — bin centres in Å
    gr      : np.ndarray — g(r) values
    lipid   : str — lipid resname
    leaflet : str — "upper" or "lower"
    window  : str — "begin", "mid", or "end"
    replica : str — replica label (e.g. "Rep. 1")
    csv_dir : str — output directory for CSVs
    """
    os.makedirs(csv_dir, exist_ok=True)
    # Sanitise replica label for use in filename (replace spaces and dots)
    rep_tag = replica.replace(" ", "").replace(".", "")
    fname   = f"RD_{lipid}_{leaflet}_{window}_{rep_tag}.csv"
    fpath   = os.path.join(csv_dir, fname)
    pd.DataFrame({"r_A": r_bins, "gr": gr}).to_csv(fpath, index=False)

def aggregate_replica_rdfs(lipid, leaflet, window, replica_labels, csv_dir):
    """
    Read per-replica CSVs for a given (lipid, leaflet, window) combination,
    compute mean and standard deviation across replicas, and save an ALLREPS CSV.

    Parameters
    ----------
    lipid          : str — lipid resname
    leaflet        : str — "upper" or "lower"
    window         : str — "begin", "mid", or "end"
    replica_labels : list of str — replica labels matching those used in save_rdf_csv
    csv_dir        : str — directory containing per-replica CSVs

    Returns
    -------
    df_agg : pd.DataFrame — columns: r_A, gr_mean, gr_std, gr_<rep1>, gr_<rep2>, ...
    """
    dfs = {}
    for replica in replica_labels:
        rep_tag = replica.replace(" ", "").replace(".", "")
        fname   = f"RD_{lipid}_{leaflet}_{window}_{rep_tag}.csv"
        fpath   = os.path.join(csv_dir, fname)
        dfs[replica] = pd.read_csv(fpath)

    # Use r_A from the first replica (all share the same bins)
    r_bins = dfs[replica_labels[0]]["r_A"].values

    # Safety: ensure all g(r) arrays have the same length (handles rare off-by-one from floating-point bin edge differences)
    gr_arrays = [dfs[rep]["gr"].values for rep in replica_labels]
    min_len = min(len(a) for a in gr_arrays)
    if any(len(a) != min_len for a in gr_arrays):
        print(f"  [Warning] Bin count mismatch for {lipid}/{leaflet}/{window}: "
              f"trimming to {min_len} bins")
        gr_arrays = [a[:min_len] for a in gr_arrays]
        r_bins = r_bins[:min_len]

    # Stack g(r) arrays: shape (n_replicas, n_bins)
    gr_matrix = np.stack([dfs[rep]["gr"].values for rep in replica_labels], axis=0)

    df_agg = pd.DataFrame({"r_A": r_bins})
    df_agg["gr_mean"] = gr_matrix.mean(axis=0)
    df_agg["gr_std"]  = gr_matrix.std(axis=0)

    # Add individual replica columns
    for rep in replica_labels:
        rep_tag = rep.replace(" ", "").replace(".", "")
        df_agg[f"gr_{rep_tag}"] = dfs[rep]["gr"].values

    # Save aggregated CSV
    out_fname = f"RD_{lipid}_{leaflet}_{window}_ALLREPS.csv"
    df_agg.to_csv(os.path.join(csv_dir, out_fname), index=False)

    return df_agg

def lighten_color(color, amount):
    """
    Mix a colour with white.
    amount=1.0 → original colour; amount=0.0 → pure white.

    Parameters
    ----------
    color  : str — hex colour string or any matplotlib-compatible colour
    amount : float — mixing weight (0.0–1.0)

    Returns
    -------
    str — lightened colour as hex string
    """
    c = np.array(mcolors.to_rgb(color))
    return mcolors.to_hex(c * amount + (1 - amount))


#%%
# Define Plotting Functions

def plot_rdf_lipid(lipid, system_name, system_color, replica_labels,
                   time_windows, csv_dir, out_dir):
    """
    Generate a 2×3 panel figure for one lipid class showing the 2D lateral RDF
    for each combination of leaflet (rows) and time window (columns).

    Each panel shows:
      - Individual replica lines in lightened system_color
      - Mean g(r) as a thick dark system_color line
      - ±SD shaded band
      - Horizontal dashed reference line at g(r) = 1 (random distribution)

    Data is read exclusively from ALLREPS CSV files — no in-memory variables needed.
    This allows the plotting block to be re-run independently (e.g., to adjust
    font size, colours, axis limits) without re-running the trajectory analysis.

    Parameters
    ----------
    lipid          : str — lipid resname (e.g. "CHL1")
    system_name    : str — used in output filename
    system_color   : str — main hex colour for this system
    replica_labels : list of str — replica labels (for column names in CSV)
    time_windows   : dict — {"begin": ..., "mid": ..., "end": ...}
    csv_dir        : str — directory containing ALLREPS CSVs
    out_dir        : str — directory to save the PNG
    """
    sns.set_context("paper")
    sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})

# Dicionários de tradução e mapeamento
    traducao_leaflet = {"upper": "Folheto superior", "lower": "Folheto inferior"}
    traducao_window = {"begin": "Início (0-100 ns)", "mid": "Meio (150-250 ns)", "end": "Fim (300-400 ns)"}
    
    leaflets = ["upper", "lower"]
    windows  = list(time_windows.keys())
    
    # Lista para acumular os DataFrames parciais
    dfs_to_combine = []

    # 1. Carregamento dos dados
    for leaflet in leaflets:
        for window in windows:
            fname = f"RD_{lipid}_{leaflet}_{window}_ALLREPS.csv"
            fpath = os.path.join(csv_dir, fname)

            if not os.path.exists(fpath):
                continue

            df = pd.read_csv(fpath)
            
            # Identifica as colunas de réplicas presentes
            rep_cols = [f"gr_{rep.replace(' ', '').replace('.', '')}" for rep in replica_labels]
            valid_rep_cols = [col for col in rep_cols if col in df.columns]
            
            # Dicionário para renomear as colunas para o gráfico
            rename_dict = {f"gr_{rep.replace(' ', '').replace('.', '')}": rep for rep in replica_labels}
            rename_dict["gr_mean"] = "Mean"

            # Transforma em formato longo (Long-Form)
            cols_to_melt = valid_rep_cols + ["gr_mean"]
            df_melted = df.melt(
                id_vars=["r_A", "gr_std"], 
                value_vars=cols_to_melt, 
                var_name="Tipo", 
                value_name="g(r)"
            )
            
            # Aplica nomes mapeados e metadados com as traduções pedidas
            df_melted["Tipo"] = df_melted["Tipo"].map(rename_dict)
            df_melted["Folheto"] = traducao_leaflet[leaflet]
            df_melted["Janela"] = traducao_window[window]  # Traduzido aqui!
            df_melted = df_melted.rename(columns={"r_A": "r"})
            
            dfs_to_combine.append(df_melted)

    if not dfs_to_combine:
        print(f"  [Aviso] Nenhum dado encontrado para o lipídio {lipid}")
        return

    # Une tudo em um único DataFrame
    df_plot = pd.concat(dfs_to_combine, ignore_index=True)

    # 2. Configurações estéticas cruciais para imitar a imagem (Sem bordas escuras)
    # Usamos o estilo 'whitegrid' e customizamos para clarear os eixos envolventes
    sns.set_theme(
        style="whitegrid", 
        rc={
            "grid.color": "#EAEAEA",       # Linhas de grade bem suaves
            "axes.edgecolor": "#FFFFFF",   # Remove as caixas/bordas escuras ao redor dos painéis
            "axes.linewidth": 0.0,         # Garante espessura zero nas bordas do gráfico
            "xtick.color": "#555555",      # Cor dos números dos eixos
            "ytick.color": "#555555"
        }
    )

    # Ordem dos elementos baseada nas traduções aplicadas
    row_order = [traducao_leaflet["upper"], traducao_leaflet["lower"]]
    col_order = [traducao_window[w] for w in windows]  # ["Início", "Meio", "Fim"]
    hue_order = replica_labels + ["Mean"]

    # Cores suaves para as réplicas individuais e escura para a média
    lighten_map = {"Rep. 1": 0.75, "Rep. 2": 0.50, "Rep. 3": 0.25}
    palette_dict = {
        rep: lighten_color(system_color, lighten_map.get(rep, 0.55)) 
        for rep in replica_labels
    }
    palette_dict["Mean"] = system_color

    # 3. Plotagem usando sns.relplot
    g = sns.relplot(
        data=df_plot,
        x="r",
        y="g(r)",
        row="Folheto",
        col="Janela",
        hue="Tipo",
        size="Tipo",
        kind="line",
        palette=palette_dict,
        sizes={rep: 0.6 for rep in replica_labels} | {"Mean": 2.2},  # Linhas finas para réplicas
        row_order=row_order,
        col_order=col_order,
        hue_order=hue_order,
        size_order=hue_order,
        height=3.5,
        aspect=1.3,
        facet_kws={"sharex": True, "sharey": True, "margin_titles": True}, # margin_titles joga o texto do folheto para a extrema direita/esquerda
        legend=False # Desativamos a legenda automática interna para customizá-la fora de tudo
    )

    # 4. Customização interna de cada painel (Média, desvio padrão e linha g(r)=1)
    def annotate_facet(data, **kwargs):
        ax = plt.gca()
        # Linha pontilhada fina de referência
        ax.axhline(1.0, color="#777777", linestyle="--", linewidth=0.8, alpha=0.7)
        
        # Sombra suave do desvio padrão
        df_sub = data[(data["Tipo"] == "Mean") & (data["gr_std"].notna())].sort_values("r")
        if not df_sub.empty:
            r_vals = df_sub["r"].values
            gr_mean = df_sub["g(r)"].values
            gr_std = df_sub["gr_std"].values
            
            ax.fill_between(
                r_vals, 
                gr_mean - gr_std, 
                gr_mean + gr_std, 
                color=system_color, 
                alpha=0.15
            )

    g.map_dataframe(annotate_facet)

    # 5. Ajustes finos de Layout, Títulos de Eixo e Legenda Externa
    g.set_titles(col_template="{col_name}", row_template="") # Remove títulos automáticos das linhas
    g.set_axis_labels("r (Å)", "g(r)")

    # Adiciona manualmente os textos dos folhetos na lateral esquerda da figura
    # exatamente como no seu exemplo anexado
    for i, row_name in enumerate(row_order):
        # Acessa o primeiro eixo de cada linha para colocar o ylabel complexo
        ax_left = g.axes[i, 0]
        ax_left.set_ylabel(f"{row_name}\ng(r)", fontsize=10, color="#333333")

    # Criando e posicionando a legenda perfeitamente do lado de fora (à direita)
    # Mapeamos também a linha tracejada g(r)=1 e a caixa ±SD para aparecerem na legenda igual ao anexo
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_elements = []
    for rep in replica_labels:
        legend_elements.append(Line2D([0], [0], color=palette_dict[rep], lw=1.0, label=rep))
    legend_elements.append(Patch(color=system_color, alpha=0.15, label="±SD"))
    legend_elements.append(Line2D([0], [0], color=system_color, lw=2.2, label="Mean"))
    legend_elements.append(Line2D([0], [0], color="#777777", linestyle="--", lw=0.8, label="g(r)=1"))

    # Plota a legenda fora da área de desenho principal
    g.fig.legend(
        handles=legend_elements, 
        title="Series", 
        loc="upper right", 
        bbox_to_anchor=(1.02, 0.9), 
        frameon=True,
        facecolor="white",
        edgecolor="#EAEAEA"
    )

    # Título principal flutuante no topo (Opcional, baseado no nome do sistema)
    g.fig.suptitle(f"2D lateral RDF — {lipid} around protein\n({system_name})", y=1.02, fontsize=12)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"RD_{lipid}_{system_name}.png")
    g.savefig(out_path, dpi=300, bbox_inches="tight") # 'bbox_inches="tight"' garante que a legenda externa não seja cortada
    plt.close()

##############
# Run the script
##############

#%%
# Run all replicas

print("Starting RDF analysis across all replicas\n")

# Ensure output directories exist
os.makedirs(out_dir, exist_ok=True)
os.makedirs(csv_dir, exist_ok=True)

# Compute a single global r_max across ALL replicas and ALL windows
# This ensures every per-replica CSV has the same number of bins,
# which is required for np.stack() in aggregate_replica_rdfs().
print("Computing global r_max across all replicas and windows...")

global_r_max_values = []
for replica_name, traj_list in replicas.items():
    u_scan = load_universe(psf_path, traj_list)
    for window_name, (start_frame, end_frame) in time_windows.items():
        window_range = range(start_frame, end_frame + 1)
        for ts in u_scan.trajectory[window_range.start:window_range.stop:frame_stride]:
            lx, ly = ts.dimensions[0], ts.dimensions[1]
            global_r_max_values.append(min(lx, ly) / 2.0)
    del u_scan  # free memory before the main analysis loop

global_r_max = min(global_r_max_values)
print(f"  Global r_max: {global_r_max:.2f} Å")


# Outer loop: replicas
for replica_name, traj_list in replicas.items():
    print(f"\n===== Running {replica_name} =====")

    # Load universe for this replica
    u = load_universe(psf_path, traj_list)

    # Inner loops: time windows and lipid classes
    for window_name, (start_frame, end_frame) in time_windows.items():
        print(f"\n  Window: {window_name}  (frames {start_frame}–{end_frame})")

        # Build a range object for this window
        window_range = range(start_frame, end_frame + 1)

        # Determine safe r_max from actual box dimensions in this window
        # OLD: r_max = get_rmax_from_universe(u, window_range, frame_stride)
        r_max = global_r_max

        # Compute 2D RDF for all lipid classes and both leaflets
        r_bins, rdf_results = compute_2d_rdf_window(
            u            = u,
            prot_sel     = prot_sel,
            lipid_headgroups = lipid_headgroups,
            midplane_sel = midplane_sel,
            window_frames = window_range,
            stride       = frame_stride,
            bin_width    = bin_width_A,
            r_max        = r_max,
        )

        # Save per-replica CSVs for each lipid class and leaflet
        for lipid, leaflet_data in rdf_results.items():
            for leaflet, gr in leaflet_data.items():
                save_rdf_csv(
                    r_bins  = r_bins,
                    gr      = gr,
                    lipid   = lipid,
                    leaflet = leaflet,
                    window  = window_name,
                    replica = replica_name,
                    csv_dir = csv_dir,
                )

    print(f"\nFinished {replica_name}")

print("\n\nAll replicas done.\n")


#%%
# Save aggregated CSVs (mean ± SD across replicas)
# Run this block after all replicas have been processed above

print("Aggregating across replicas...\n")

replica_labels = list(replicas.keys())

for lipid in lipid_headgroups:
    for leaflet in ("upper", "lower"):
        for window in time_windows:
            aggregate_replica_rdfs(
                lipid          = lipid,
                leaflet        = leaflet,
                window         = window,
                replica_labels = replica_labels,
                csv_dir        = csv_dir,
            )

print("Aggregation complete. ALLREPS CSVs saved.\n")


#%%
# Plot the graphs
# This block reads only from ALLREPS CSVs — no in-memory variables required.
# Re-run this block independently at any time to adjust plot aesthetics.

print("Plotting\n")

replica_labels = list(replicas.keys())

for lipid in lipid_headgroups:
    print(f"  Plotting {lipid}")
    plot_rdf_lipid(
        lipid          = lipid,
        system_name    = system_name,
        system_color   = system_color,
        replica_labels = replica_labels,
        time_windows   = time_windows,
        csv_dir        = csv_dir,
        out_dir        = out_dir,
    )

print(f"\nDone with Radial Distribution — {system_name}")
print(f"Outputs saved at {out_dir} as \"RD_[...]\"")

# %%
