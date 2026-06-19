"""
Análise de Ligações de Hidrogênio com o MDAnalysis - https://userguide.mdanalysis.org/stable/examples/analysis/hydrogen_bonds/hbonds.html

conda activate mdanalyses
"""

####################
#     RESNAMES     #
#                  #
# LPC: UNK         #
# PAF: UNL         #
# WEB: UNL         #
####################


##############
# Define all
##############
print("######################################")
print("###Running Hydrogen Bonds analysis###")
print("######################################\n\n")
print("Imports, definning Variables and Functions\n\n")

#%%
# Imports

import os
import numpy as np
np.set_printoptions(linewidth=100)
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
from matplotlib.colors import LinearSegmentedColormap

#%%
# Changable variables

# Set system infos
system_name = "LPC"
ligand_resname = "UNK"
system_color = "#0c559f"
path_dcd = "/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses"

replicas = {
    "rep1": [
        f"{path_dcd}/prod_lpc_rep1_1-400ns.dcd",
    ],
    "rep2": [
        f"{path_dcd}/prod_lpc_rep2_1-400ns.dcd",
    ],
    "rep3": [
        f"{path_dcd}/prod_lpc_rep3_1.dcd",
        f"{path_dcd}/prod_lpc_rep3_2.dcd",
        f"{path_dcd}/prod_lpc_rep3_3.dcd",
        f"{path_dcd}/prod_lpc_rep3_4.dcd",
        f"{path_dcd}/prod_lpc_rep3_5.dcd",
    ],
}

# Reference PSF
psf_path = f"{path_dcd}/system_lpc_wi.psf"


# Output directory
out_dir = "/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses/out_analyses/"

#%%
# Set variables

# Handling simulation time
timestep_fs = 2
dcdfreq = 5000
frame_dt_ns = timestep_fs * dcdfreq / 1e6   # 0.01 ns per frame
frame_dt_ps = frame_dt_ns * 1000.0          # 10 ps per frame

# Interaction cutoffs
d_a_cutoff = 3.0
d_h_a_angle_cutoff = 150

# Seaborn
sns.set_context("paper")
sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})

# Out Names
out_hbonds_time = os.path.join(out_dir, f"HB_hbonds_overtime_replicas_{system_name}.png")
out_barplot = os.path.join(out_dir, f"HB_hbonds_barplot_mean_sd_{system_name}.png")
out_heatmap = os.path.join(out_dir, f"HB_hbond_heatmap_mean_occupancy_{system_name}.png")


all_hb_time_df_csv = os.path.join(out_dir, f"HB_PLOT_all_hb_time_df_{system_name}.csv")
summary_bar_df_csv = os.path.join(out_dir, f"HB_PLOT_summary_bar_df_{system_name}.csv")
summary_heatmap_df_csv = os.path.join(out_dir, f"HB_PLOT_summary_heatmap_df_{system_name}.csv")


#%%
# Define functions

# Analyse each replica
def analyze_replica(replica_name, psf_path, dcd_files, ligand_resname="UNK",
                    d_a_cutoff=3.0, d_h_a_angle_cutoff=150):
    """
    Analyze one replica and return:
    - hb_time_df: time series of total H-bonds over time
    - hb_counts: pair summary for protein-ligand H-bonds
    - heatmap_df: residue/ligand-atom occupancy summary for heatmap
    """
    print(f"\n=== Running {replica_name} ===")

    u = mda.Universe(psf_path, *dcd_files)
    n_frames = len(u.trajectory)

    # Debug de tempo de réplica
    print(f"{replica_name}: n_frames = {len(u.trajectory)}")
    print(f"{replica_name}: dt = {u.trajectory.dt}")
    print(f"{replica_name}: total time (ns) = {len(u.trajectory) * frame_dt_ns}")

    # Create MDAnalysis hbonds object
    hbonds = HydrogenBondAnalysis(
        universe=u,
        donors_sel=f"protein or resname {ligand_resname}",
        acceptors_sel=f"protein or resname {ligand_resname}",
        d_a_cutoff=d_a_cutoff, # H–A distance cutoff (Å)
        d_h_a_angle_cutoff=d_h_a_angle_cutoff, # D–H–A angle cutoff (degrees)
        update_selections=True
    )

    # Run MDAnalysis method .run() to processes the previous command
    hbonds.run(start=None, stop=None, step=None, verbose=True)


    # Set column names
    cols = ["frame", "donor_index", "hydrogen_index", "acceptor_index", "DA_distance", "DHA_angle"]

    #"The results are stored as a numpy array in the hbonds.results.hbonds attribute. The array is of shape (Nhbonds,6)"
    #print(hbonds.results.hbonds)
    print(f"{replica_name}: total raw H-bond events = {len(hbonds.results.hbonds)}")

    # Create dataframe with the results and giving names to the columns
    #    MDAnalysis result doesn't add column names, only gives a list with these informations in this order
    # Convert numeric columns (frame, res_index, distance, angle) to right dtypes
    df = pd.DataFrame(hbonds.results.hbonds, columns=cols).astype({
        "frame": int,
        "donor_index": int,
        "hydrogen_index": int,
        "acceptor_index": int,
        "DA_distance": float,
        "DHA_angle": float
    })


    # Add residue/atoms metadata using atom index
    donors = u.atoms[df["donor_index"]]
    acceptors = u.atoms[df["acceptor_index"]]

    df["donor_resname"] = donors.resnames
    df["donor_resid"] = donors.resids
    df["donor_atom"] = donors.names

    df["acceptor_resname"] = acceptors.resnames
    df["acceptor_resid"] = acceptors.resids
    df["acceptor_atom"] = acceptors.names


    # Keep only protein–ligand contacts 
    prot_lig = df[
        ((df["donor_resname"] == ligand_resname) & (df["acceptor_resname"] != ligand_resname)) |
        ((df["donor_resname"] != ligand_resname) & (df["acceptor_resname"] == ligand_resname))
    ].copy()

    # Count hbonds frequency

    prot_lig["donor"] = (
        prot_lig["donor_resname"] + prot_lig["donor_resid"].astype(str) + ":" + prot_lig["donor_atom"]
    )
    prot_lig["acceptor"] = (
        prot_lig["acceptor_resname"] + prot_lig["acceptor_resid"].astype(str) + ":" + prot_lig["acceptor_atom"]
    )


    # Pair summary for barplot - Count hbonds frequency
    hb_counts = (
        prot_lig
        .groupby(["donor", "acceptor"])
        .size()
        .reset_index(name="n_frames")
    )

    hb_counts["occupancy"] = hb_counts["n_frames"] / n_frames
    hb_counts["replica"] = replica_name

    # Ligand atom role + protein partner for plotting
    hb_counts["ligand_atom_role"] = np.where(
        hb_counts["donor"].str.startswith(f"{ligand_resname}"),
        hb_counts["donor"].str.split(":").str[-1] + " (DONOR)",
        hb_counts["acceptor"].str.split(":").str[-1] + " (ACCEPTOR)"
    )

    hb_counts["protein_partner"] = np.where(
        hb_counts["donor"].str.startswith(f"{ligand_resname}"),
        hb_counts["acceptor"],
        hb_counts["donor"]
    )

    hb_counts["occupied_time_ns"] = hb_counts["n_frames"] * frame_dt_ns
    hb_counts["occupied_time_ps"] = hb_counts["n_frames"] * frame_dt_ps


    # Time series for this replica
    n_frames_series = len(hbonds.count_by_time())

    time_ns = np.arange(n_frames_series) * frame_dt_ns
    time_ps = time_ns * 1000.0

    hb_time_df = pd.DataFrame({
        "time_ps": time_ps,
        "time_ns": time_ns,
        "n_hbonds": hbonds.count_by_time(),
        "replica": replica_name
    })

    # Heatmap summary: protein residue x ligand atom occupancy
    prot_lig["protein_res"] = prot_lig.apply(
        lambda r: f"{r['donor_resname']}{r['donor_resid']}"
        if r["donor_resname"] != ligand_resname
        else f"{r['acceptor_resname']}{r['acceptor_resid']}",
        axis=1
    )

    prot_lig["lig_atom"] = prot_lig.apply(
        lambda r: r["donor_atom"] if r["donor_resname"] == ligand_resname else r["acceptor_atom"],
        axis=1
    )

    heatmap_df = (
        prot_lig
        .groupby(["protein_res", "lig_atom"])
        .size()
        .reset_index(name="n_frames")
    )

    heatmap_df["occupancy"] = heatmap_df["n_frames"] / n_frames
    heatmap_df["replica"] = replica_name

    print("Total hbonds:", len(df))
    print("Ligand donor rows:", df[df["donor_resname"] == ligand_resname].shape)
    print("Ligand acceptor rows:", df[df["acceptor_resname"] == ligand_resname].shape)
    print("Unique protein-ligand pairs:", hb_counts.shape[0])

    print(f"\nFinished Running {replica_name}\n")

    return hb_time_df, hb_counts, heatmap_df

# Combine barplot data across replicas
def summarize_barplot_across_replicas(all_hb_counts):
    """
    Mean ± SD across replicas for each protein-ligand H-bond pair.
    Missing pairs in a replica are treated as zero.
    """
    base = all_hb_counts[[
        "replica", "ligand_atom_role", "protein_partner",
        "occupied_time_ns", "occupancy"
    ]].copy()

    replicas_list = sorted(base["replica"].unique())
    all_pairs = (
        base[["ligand_atom_role", "protein_partner"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    pair_lookup = all_pairs.reset_index().rename(columns={"index": "pair_idx"})

    complete_index = pd.MultiIndex.from_product(
        [replicas_list, pair_lookup["pair_idx"]],
        names=["replica", "pair_idx"]
    )

    base = base.merge(pair_lookup, on=["ligand_atom_role", "protein_partner"], how="left")
    base = base.set_index(["replica", "pair_idx"])[["occupied_time_ns", "occupancy"]]

    base = base.reindex(complete_index, fill_value=0).reset_index()
    base = base.merge(pair_lookup, on="pair_idx", how="left")

    summary = (
        base
        .groupby(["ligand_atom_role", "protein_partner"], as_index=False)
        .agg(
            mean_occupied_time_ns=("occupied_time_ns", "mean"),
            sd_occupied_time_ns=("occupied_time_ns", "std"),
            mean_occupancy=("occupancy", "mean"),
            sd_occupancy=("occupancy", "std")
        )
    )

    summary["sd_occupied_time_ns"] = summary["sd_occupied_time_ns"].fillna(0)
    summary["sd_occupancy"] = summary["sd_occupancy"].fillna(0)

    return summary

# Combine heatmap data across replicas
def summarize_heatmap_across_replicas(all_heatmap_df):
    """
    Mean occupancy across replicas for each protein residue x ligand atom pair.
    Missing pairs in a replica are treated as zero.
    """
    base = all_heatmap_df[["replica", "protein_res", "lig_atom", "occupancy"]].copy()

    replicas_list = sorted(base["replica"].unique())
    all_pairs = (
        base[["protein_res", "lig_atom"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    pair_lookup = all_pairs.reset_index().rename(columns={"index": "pair_idx"})

    complete_index = pd.MultiIndex.from_product(
        [replicas_list, pair_lookup["pair_idx"]],
        names=["replica", "pair_idx"]
    )

    base = base.merge(pair_lookup, on=["protein_res", "lig_atom"], how="left")
    base = base.set_index(["replica", "pair_idx"])[["occupancy"]]

    base = base.reindex(complete_index, fill_value=0).reset_index()
    base = base.merge(pair_lookup, on="pair_idx", how="left")

    summary = (
        base
        .groupby(["protein_res", "lig_atom"], as_index=False)
        .agg(
            mean_occupancy=("occupancy", "mean"),
            sd_occupancy=("occupancy", "std")
        )
    )

    summary["sd_occupancy"] = summary["sd_occupancy"].fillna(0)

    return summary

#%%
# Define Ploting Functions

# Time-series plot (hbonds x time)
def plot_hbonds_over_time_replicas(all_hb_time_df, out_file, system_color="#0c559f", time_unit="ns"):
    """
    Plot all replicas in lighter shades plus the mean curve on top.
    """
    df = all_hb_time_df.copy()

    time_col = "time_ps" if time_unit == "ps" else "time_ns"
    xlabel = "Time (ps)" if time_unit == "ps" else "Tempo (ns)"

    mean_df = (
        df.groupby(time_col, as_index=False)
        .agg(mean_hbonds=("n_hbonds", "mean"),
             sd_hbonds=("n_hbonds", "std"))
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    
    # individual replicas in lighter shades of the main system color
    replica_names = sorted(df["replica"].unique())
    replica_palette = sns.light_palette(system_color, n_colors=len(replica_names) + 2)[1:-1]
    palette_dict = dict(zip(replica_names, replica_palette))

    sns.lineplot(
        data=df,
        x=time_col,
        y="n_hbonds",
        hue="replica",
        palette=palette_dict,
        linewidth=1.2,
        legend=True,
        ax=ax
    )

    # mean line
    sns.lineplot(
        data=mean_df,
        x=time_col,
        y="mean_hbonds",
        color=system_color,
        linewidth=2.15,
        label="mean",
        ax=ax
    )

    # SD band
    ax.fill_between(
        mean_df[time_col],
        mean_df["mean_hbonds"] - mean_df["sd_hbonds"].fillna(0),
        mean_df["mean_hbonds"] + mean_df["sd_hbonds"].fillna(0),
        color=system_color,
        alpha=0.15
    )

    ax.set_title("Quantidade de ligações de hidrogênio ao longo do tempo")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$N_{HB}$")
    fig.tight_layout()
    fig.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close(fig)



# # Bar Plot Most persistent Hbonds (sorted highest → lowest occupancy)
# def plot_hbond_occupancy(summary_bar_df, out_file, top=20, figsize=(14, 9)):
#     """
#     Custom horizontal grouped barplot:
#     - y axis = ligand atoms only
#     - bars centered around each ligand atom label
#     - colors = protein partners
#     - error bars = SD
#     - dotted separator lines between ligand atoms
#     """
    
#     if summary_bar_df.empty:
#         print("No protein-ligand hbonds found.")
#         return

#     # keep top interactions by mean occupied time
#     hb = (
#         summary_bar_df
#         .sort_values("mean_occupied_time_ns", ascending=False)
#         .head(top)
#         .copy()
#     )

#     # keep ligand atoms ordered by strongest interaction
#     ligand_order = (
#         hb.groupby("ligand_atom_role")["mean_occupied_time_ns"]
#         .max()
#         .sort_values(ascending=False)
#         .index
#         .tolist()
#     )

#     # stable color per protein partner
#     partners = sorted(hb["protein_partner"].unique())
#     palette = sns.color_palette("tab10", n_colors=len(partners))
#     color_map = dict(zip(partners, palette))

#     fig, ax = plt.subplots(figsize=figsize)

#     group_gap = 1.4         # distance between ligand atom groups
#     bar_height = 0.4       # thickness of each bar

#     ytick_positions = []
#     ytick_labels = []

#     current_y = 0.0

#     for lig in ligand_order:
#         sub = hb[hb["ligand_atom_role"] == lig].copy()
#         n = len(sub)

#         # center the bars around the ligand label
#         offsets = (np.arange(n) - (n - 1) / 2.0) * (bar_height * 1.3)

#         center_y = current_y
#         y_positions = center_y + offsets

#         # sort within ligand atom by occupied time
#         sub = sub.sort_values("mean_occupied_time_ns", ascending=False).reset_index(drop=True)

#         for i, (_, row) in enumerate(sub.iterrows()):
#             y = y_positions[i]
#             width = row["mean_occupied_time_ns"]
#             err = row["sd_occupied_time_ns"]
#             lower = min(err, width)
#             upper = err

#             ax.barh(
#                 y=y,
#                 width=width,
#                 height=bar_height,
#                 color=color_map[row["protein_partner"]],
#                 edgecolor="none",
#                 label=row["protein_partner"]
#             )

#             ax.errorbar(
#                 x=width,
#                 y=y,
#                 xerr=[[lower], [upper]],
#                 fmt="none",
#                 ecolor="black",
#                 elinewidth=1.1,
#                 capsize=3
#             )

#         # save y tick position at the exact center of the group
#         ytick_positions.append(center_y)
#         ytick_labels.append(lig)

#         # # dotted separator line between groups
#         # sep_y = center_y + group_gap / 2.0
#         # ax.axhline(sep_y, color="gray", linestyle=(0, (4, 4)), linewidth=1, alpha=0.9)

#         current_y += group_gap


#     # remove last separator if you want cleaner bottom
#     # ax.lines[-1].remove()

#     ax.set_yticks(ytick_positions)
#     ax.set_yticklabels(ytick_labels)

#     ax.set_title(f"{top} primeiras liganções de hidrogênio proteína-ligante pelo tempo médio de ocupação", weight="bold")
#     ax.set_xlabel("Tempo médio ocupado(ns)")
#     ax.set_ylabel("Átomo do ligante")

#     # deduplicate legend
#     handles, labels = ax.get_legend_handles_labels()
#     seen = set()
#     uniq_handles = []
#     uniq_labels = []
#     for h, l in zip(handles, labels):
#         if l not in seen:
#             uniq_handles.append(h)
#             uniq_labels.append(l)
#             seen.add(l)

#     ax.legend(uniq_handles, uniq_labels, title="Parceiro na proteína",
#               bbox_to_anchor=(1.02, 1), loc="upper left")

#     ax.invert_yaxis()   # strongest ligand atom at top
#     fig.tight_layout()
#     fig.savefig(out_file, bbox_inches="tight", dpi=300)
#     plt.close(fig)

#     # add SD error bars manually
#     # for patch, (_, row) in zip(ax.patches, hb.iterrows()):
#     #     x = patch.get_width()
#     #     y = patch.get_y() + patch.get_height() / 2
#     #     ax.errorbar(
#     #         x=x,
#     #         y=y,
#     #         xerr=row["sd_occupied_time_ns"],
#     #         fmt="none",
#     #         ecolor="black",
#     #         elinewidth=1,
#     #         capsize=3
#     #     )

# Bar Plot Most persistent Hbonds (sorted highest → lowest occupancy)
def plot_hbond_occupancy(summary_bar_df, out_file, top=20, figsize=(14, 9)):
    """Custom horizontal STACKED barplot:

    - y axis = ligand atoms only
    - bars stacked by protein partners
    - dotted separator lines between ligand atoms
    """

    if summary_bar_df.empty:
        print("No protein-ligand hbonds found.")
        return

    # 1. Filtra e ordena os dados pelas top interações gerais
    hb = (
        summary_bar_df.sort_values("mean_occupied_time_ns", ascending=False)
        .head(top)
        .copy()
    )

    # 2. Define a ordem dos átomos do ligante com base na maior interação individual
    ligand_order = (
        hb.groupby("ligand_atom_role")["mean_occupied_time_ns"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )

    # 3. Pivota o DataFrame para o formato "largo" (ideal para empilhamento)
    # Linhas = Átomos do ligante, Colunas = Proteínas parceiras, Valores = Tempo
    pivot_df = hb.pivot_table(
        index="ligand_atom_role",
        columns="protein_partner",
        values="mean_occupied_time_ns",
        aggfunc="sum",  # Agrupa somando caso haja duplicatas
    )

    # Reordena as linhas de acordo com o ligand_order.
    # Invertemos com [::-1] porque o matplotlib renderiza o eixo Y de baixo para cima,
    # garantindo que o átomo mais forte fique no topo.
    pivot_df = pivot_df.reindex(ligand_order[::-1])

    # 4. Configuração do plot
    sns.set_context("paper")
    fig, ax = plt.subplots(figsize=figsize)

    # O Pandas cuida do empilhamento com stacked=True
    # Usamos o mapa de cores 'tab10' para manter a consistência visual
    pivot_df.plot(
        kind="barh", stacked=True, ax=ax, cmap="tab10", width=0.35, edgecolor="none"
    )

    # 6. Ajustes finos de layout e títulos
    ax.set_title(
        f"{top} principais ligações de hidrogênio proteína-ligante pelo tempo médio de ocupação (Empilhado)",
        fontsize=14,
        pad=15,
    )
    ax.set_xlabel("Tempo médio ocupado acumulado (ns)", fontsize=12, labelpad=10)
    ax.set_ylabel("Átomo do ligante", fontsize=12, labelpad=10)

    # Remove as bordas desnecessárias
    sns.despine(ax=ax, top=True, right=True)

    # Ajusta a legenda para fora do gráfico (e inverte a ordem para bater com o empilhamento visual)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        labels[::-1],
        title="Parceiro na proteína",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=True,
    )

    ax.grid(False)
    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close(fig)

# Interaction hotspots on the protein. -- heatmap
#   "Each protein residue on y-axis, each ligand atom on x-axis, intensity = number of frames with H-bond."
def plot_hbond_residue_heatmap(summary_heatmap_df, out_file, figsize=(12, 10)):
    """
    Heatmap of mean occupancy across replicas:
    protein residue x ligand atom
    """
    if summary_heatmap_df.empty:
        print("No protein-ligand hbonds found.")
        return

    pivot = summary_heatmap_df.pivot_table(
        index="protein_res",
        columns="lig_atom",
        values="mean_occupancy",
        fill_value=0
    )

    # Remove resíduos sem nenhuma interação
    pivot = pivot.loc[pivot.sum(axis=1) >= 0.02]

    # Color map de system_color para o branco
    custom_cmap = LinearSegmentedColormap.from_list("sys_color", ["white", system_color])

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(pivot, cmap=custom_cmap, linewidths=0.5, ax=ax)

    ax.set_title("Heatmap de ligações de hidrogêni proteína-ligante\n(Ocupância média entre as réplicas)")
    ax.set_xlabel("Átomo do ligante")
    ax.set_ylabel("Resíduo da proteína")

    fig.tight_layout()
    fig.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close(fig)



##############
# Run the script
##############
#%%
# Run all replicas and combine results

all_hb_time = []
all_hb_counts = []
all_heatmap = []

print("Starting Replicas Analyses\n")
for replica_name, dcd_files in replicas.items():
    hb_time_df, hb_counts, heatmap_df = analyze_replica(
        replica_name=replica_name,
        psf_path=psf_path,
        dcd_files=dcd_files,
        ligand_resname=ligand_resname,
        d_a_cutoff=d_a_cutoff,
        d_h_a_angle_cutoff=d_h_a_angle_cutoff
    )

    all_hb_time.append(hb_time_df)
    all_hb_counts.append(hb_counts)
    all_heatmap.append(heatmap_df)

all_hb_time_df = pd.concat(all_hb_time, ignore_index=True)
all_hb_counts_df = pd.concat(all_hb_counts, ignore_index=True)
all_heatmap_df = pd.concat(all_heatmap, ignore_index=True)

summary_bar_df = summarize_barplot_across_replicas(all_hb_counts_df)
summary_heatmap_df = summarize_heatmap_across_replicas(all_heatmap_df)
print("\n\nFinished Replicas Analyses\n\n")


#%% 
# Save dataframes to csv for plots
all_hb_time_df.to_csv(all_hb_time_df_csv, index=False)
summary_bar_df.to_csv(summary_bar_df_csv, index=False)
summary_heatmap_df.to_csv(summary_heatmap_df_csv, index=False)


#%%
# Read CSVs for plots
read_all_hb_time_df_csv = pd.read_csv(all_hb_time_df_csv)
read_summary_bar_df_csv = pd.read_csv(summary_bar_df_csv)
read_summary_heatmap_df_csv = pd.read_csv(summary_heatmap_df_csv)


#%%
# Plot the graphs
print("Plotting\n\n")

plot_hbonds_over_time_replicas(
    read_all_hb_time_df_csv,
    out_file=out_hbonds_time,
    system_color=system_color,
    time_unit="ns"
)

plot_hbond_occupancy(
    read_summary_bar_df_csv,
    out_file=out_barplot,
    top=20
)

plot_hbond_residue_heatmap(
    read_summary_heatmap_df_csv,
    out_file=out_heatmap
)


print(f"\nDone with Hydrogen Bonds — {system_name}")
print(f"Outputs saved at {out_dir} as \"HB_[...]\"")
