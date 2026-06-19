"""
Análise de espessura da membrana com o LiPyPhilic - https://lipyphilic.readthedocs.io/en/latest/reference/analysis/z_thickness.html#module-lipyphilic.analysis.z_thickness

conda activate mdanalyses


Analisa Espessura da membrana (distância média entre os lipídios em ambos folhetos) e
Decompose thickness by leaflet and Correlate thickness with protein–lipid contacts e
lag correlation scan (contacts leading thickness or vice versa)

"""

print("#########################################")
print("###Running Membrane Thickness analysis###")
print("#########################################\n\n")
print("Imports, definning Variables and Functions\n\n")

#%%
# Imports
import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
from lipyphilic.leaflets.assign_leaflets import AssignLeaflets
from lipyphilic.analysis.memb_thickness import MembThickness
from MDAnalysis.lib.distances import capped_distance
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches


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


# Output directory
out_dir = f"{path_dcd}/out_analyses/"


#%%
# Variables definition

## Global membrane thickness comparison

#seleção usando apenas POPC + DOPE - p/ análise mais "básica"
popc_dope = ["POPC", "DOPE"]
#seleção usando todos os fosfolipídios - p/ análise mais "robusta"
all_phospho = ["POPC", "DOPE", "SLPI", "PSPG", "PLPS"]
# ^Faz isso pq o clássico da literatura é POPC + DOPE, mas os outros podem ter impacto (mostra que a membrana não é homogênea)
# Sterol selection
cholesterol = ["CHL1", "ERG"]


# Phosphate headgroups (CHARMM naming)
p_sel_all = f"resname {' '.join(all_phospho)} and name P"

# Contact cutoff (Å)
CONTACT_CUTOFF_A = 4.5

# Protein heavy atoms
protein_sel = "segid PROA and not name H*"

# Handling time
timestep_fs = 2
dcdfreq = 5000
frame_dt_ns = timestep_fs * dcdfreq / 1e6   # 0.01 ns per frame
frame_dt_ps = frame_dt_ns * 1000.0          # 10 ps per frame


# Seaborn
sns.set_context("paper")
sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})


# Out Names
out_thick_violin = os.path.join(out_dir, f"MT_thickness_violin_{system_name}.png")
out_thick_time_all_phospho = os.path.join(out_dir, f"MT_thickness_timeseries_all_phospho_{system_name}.png")
out_thick_time_dope_popc= os.path.join(out_dir, f"MT_thickness_timeseries_dope_popc_{system_name}.png")
out_diff_time = os.path.join(out_dir, f"MT_thickness_delta_timeseries_{system_name}.png")
out_leaf_mean_z = os.path.join(out_dir, f"MT_leaflet_mean_z_timeseries_{system_name}.png")
out_leaf_thick = os.path.join(out_dir, f"MT_mean_phosp_z_position_by_leaflet_{system_name}.png")
out_lag_corr = os.path.join(out_dir, f"MT_lagcorr_contacts_allP_vs_thickness_{system_name}.png")


df_global_mean_csv     = os.path.join(out_dir, f"MT_df_global_mean_{system_name}.csv")
df_all_phos_mean_csv   = os.path.join(out_dir, f"MT_df_all_phos_mean_{system_name}.csv")
df_popc_dope_mean_csv  = os.path.join(out_dir, f"MT_df_popc_dope_mean_{system_name}.csv")
df_mean_csv            = os.path.join(out_dir, f"MT_df_mean_{system_name}.csv")


#%%
# Define Functions

## Global membrane thickness comparison

# Definir a função pra rodar o ZThickness
def run_memb_thickness(universe: mda.Universe,
                       label: str,
                       resnames: list[str],
                       head_atom_sel: str = "name P",
                       n_bins: int = 10,
                       interpolate: bool = True,
                       start=None, stop=None, step=None,
                       verbose=True) -> pd.DataFrame:
    """
    Membrane thickness in LiPyPhilic:
      1) Assign leaflets (upper/lower) from headgroup atoms
      2) Build two intrinsic surfaces and compute mean z-distance per frame

    Output stored in memb_thickness.memb_thickness (1 value per frame). :contentReference[oaicite:2]{index=2}
    """
    # For leaflet assignment, we provide headgroup atoms for the lipids we care about
    leaflet_sel = f"resname {' '.join(resnames)} and ({head_atom_sel})"

    leaflets = AssignLeaflets(universe=universe, lipid_sel=leaflet_sel, n_bins=n_bins)
    leaflets.run(start=start, stop=stop, step=step, verbose=verbose)

    # For thickness, we pass the leaflet membership + headgroup atoms used to build surfaces
    mt = MembThickness(
        universe=universe,
        leaflets=leaflets.leaflets,          # leaflet IDs per lipid per frame :contentReference[oaicite:3]{index=3}
        lipid_sel=leaflet_sel,
        n_bins=n_bins,
        interpolate=interpolate
    )
    mt.run(start=start, stop=stop, step=step, verbose=verbose)

    thick = np.asarray(mt.memb_thickness, dtype=float)  # 1D array: one thickness per frame :contentReference[oaicite:4]{index=4}

    df_thick = pd.DataFrame({
        "frame": np.arange(thick.shape[0], dtype=int),
        "thickness_A": thick,
        "set": label
    })


    return df_thick, leaflets, mt

# # Set midplane
# def leaflet_thickness_from_P(P_positions_z: np.ndarray) -> tuple[float, float, float]:
#     """
#     Split leaflets by midplane (median z) and return:
#       z_upper_mean, z_lower_mean, thickness (upper - lower)
#     """
#     z_mid = np.median(P_positions_z)
#     upper = P_positions_z[P_positions_z >= z_mid]
#     lower = P_positions_z[P_positions_z < z_mid]

#     # If something goes wrong (e.g., PBC split), avoid NaNs killing everything
#     if upper.size == 0 or lower.size == 0:
#         return np.nan, np.nan, np.nan

#     z_upper = float(np.mean(upper))
#     z_lower = float(np.mean(lower))
#     return z_upper, z_lower, z_upper - z_lower

# Count unique contacts
def count_contacts(prot_atoms, target_atoms, cutoff_A: float) -> int:
    """
    Count unique protein atoms that contact any target atom within cutoff.
    Robust and fast using capped_distance.
    """
    if len(prot_atoms) == 0 or len(target_atoms) == 0:
        return 0

    pairs = capped_distance(
        prot_atoms.positions,
        target_atoms.positions,
        max_cutoff=cutoff_A,
        box=prot_atoms.universe.dimensions,
        return_distances=False,
    )
    # pairs is an array of (i_prot, i_target)
    if pairs.size == 0:
        return 0

    unique_prot = np.unique(pairs[:, 0])
    return int(unique_prot.size)



## Lag correlation scan (post analysis utility)
"""
normal correlation (corr(contacts, thickness)): When contacts change at the same time, does thickness change? - instantaneous correlation
lag correlation: Do changes in one variable happen before or after the other?
"""

def lag_corr(x: pd.Series, y: pd.Series, max_lag: int = 200) -> pd.DataFrame:
    """
    Compute Pearson correlation for lags in [-max_lag, +max_lag]
    lag > 0 means x is shifted forward (x leads y)

    See if the contacts happen first then the thickness changes (lag > 0) or if
    thickness changes first then contacts change (lag < 0)
    
    lag_corr(x, y, max_lag=200):
        lag = 0 → normal correlation
        lag = +10 → “x shifted forward” (x happens earlier)
        lag = -10 → “y happens earlier”

        lag > 0 → contacts happen first
        lag < 0 → thickness happens first
    """
    out = []
    x = x.reset_index(drop=True)
    y = y.reset_index(drop=True)

    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            xs = x[:lag]          # drop last |lag|
            ys = y[-lag:]         # drop first |lag|
        elif lag > 0:
            xs = x[lag:]          # drop first lag
            ys = y[:-lag]         # drop last lag
        else:
            xs, ys = x, y

        sub = pd.DataFrame({"x": xs, "y": ys}).dropna()
        if len(sub) < 10:
            r = np.nan
        else:
            r = sub["x"].corr(sub["y"], method="pearson")
        out.append({"lag": lag, "pearson": r})

    return pd.DataFrame(out)

# Calcula médias e desvios entre réplicas
def compute_replica_stats(df_list, groupby_cols, value_col):
    """
    Recebe lista de DataFrames de réplicas, agrupa por groupby_cols e frame,
    e retorna um DataFrame com mean e std calculados entre as réplicas.
    """
    # Empilha todas as réplicas
    combined = pd.concat(df_list, ignore_index=True)

    # Média e desvio padrão entre réplicas (agrupando por frame e pelas colunas extras)
    stats = (
        combined
        .groupby(groupby_cols + ["frame"])[value_col]
        .agg(mean="mean", std="std")
        .reset_index()
    )
    return stats, combined


def lighten_color(color, amount):
    """Mistura a cor com branco. amount=1.0 → cor original, amount=0.0 → branco puro."""
    c = np.array(mcolors.to_rgb(color))
    return mcolors.to_hex(c * amount + (1 - amount))  # retorna string hex


#%%
# Define Plotting Functions

def plot_thickness_violin(
    df_global,
    system,
    out_file="MT_thickness_violin.png",
    figsize=(10, 6)
):
    plt.figure(figsize=figsize)

    sns.violinplot(
        data=df_global,
        x="set",
        y="thickness_A",
        inner="quartile",
        color=system_color,
        cut=0
    )

    plt.ylabel("Espessura da membrana (Å)")
    plt.xlabel("")
    plt.title(f"Espessura da membrana: POPC+DOPE vs todos os fosfolipídios — {system}")

    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close()

def plot_thickness_timeseries(
    df_mean,            # DataFrame com colunas: frame, set, mean, std
    rep_dfs_filtered,            # lista de DataFrames por réplica (cada um com frame, set, thickness_A)
    set_to_plot,        # O nome do conjunto específico que queremos plotar nesta chamada (ex: "POPC+DOPE")
    system_color,
    frame_dt_ns,
    out_file,           # Agora é obrigatório passar o nome do arquivo de saída
    system,
    figsize=(12, 5)
):
    # Preparar dados das réplicas para o longo formato do Seaborn
    rep_list = []
    for idx, rep_df in enumerate(rep_dfs_filtered):
        rep_set = rep_df.copy()
        rep_set["time_ns"] = rep_set["frame"] * frame_dt_ns
        rep_set["replica_id"] = f"rep_{idx}"
        rep_list.append(rep_set)
    df_rep_long = pd.concat(rep_list, ignore_index=True)

    # Filtra os dados da média apenas para o set escolhido nesta chamada
    df_set_mean = df_mean.copy()
    df_set_mean["time_ns"] = df_set_mean["frame"] * frame_dt_ns

    plt.figure(figsize=figsize)

    # Traça as réplicas individuais usando sns.lineplot sem agregar (units="replica", estimator=None)
    sns.lineplot(
        data=df_rep_long,
        x="time_ns",
        y="thickness_A",
        units="replica_id",
        estimator=None,
        color=lighten_color(system_color, 0.35),
        linewidth=0.7,
        alpha=0.5
    )

    # Adiciona a faixa de desvio padrão (SD)
    plt.fill_between(
        df_set_mean["time_ns"],
        df_set_mean["mean"] - df_set_mean["std"],
        df_set_mean["mean"] + df_set_mean["std"],
        color="gray", alpha=0.20
    )

    # Desenha a linha média destacada
    sns.lineplot(
        data=df_set_mean,
        x="time_ns",
        y="mean",
        color=system_color,
        linewidth=1.5
    )

    # Configurações do gráfico
    plt.ylabel(f"Espessura da membrana (Å) — {system}")
    plt.xlabel("Tempo (ns)")
    plt.title(f"Espessura da membrana: {set_to_plot}")

    # Legenda Personalizada (Réplicas e SD incluídos)
    line_mean = mlines.Line2D([], [], color=system_color, linewidth=1.8, label="Mean")
    line_rep = mlines.Line2D([], [], color=lighten_color(system_color, 0.35), linewidth=0.7, alpha=0.7, label="Individual Replicas")
    patch_sd = mpatches.Patch(color="gray", alpha=0.20, label="Standard Deviation (SD)")
    plt.legend(handles=[line_mean, line_rep, patch_sd], loc="best")

    plt.tight_layout()
    plt.savefig(out_file, dpi=300)


def plot_thickness_difference_timeseries(
    df_all_phos_mean,   # stats de all_phos (frame, set, mean, std)
    df_popc_dope_mean,  # stats de popc_dope (frame, set, mean, std)
    rep_dfs_all_phos,   # lista de réplicas de all_phos
    rep_dfs_popc_dope,  # lista de réplicas de popc_dope
    system_color,
    frame_dt_ns,
    system,
    out_png="MT_thickness_delta_timeseries.png",
    out_csv="MT_membrane_thickness_delta_timeseries.csv",
    figsize=(12, 5)
):
    # Calcula delta na média
    df_a = df_all_phos_mean[["frame", "mean", "std"]].rename(columns={"mean": "mean_all",  "std": "std_all"})
    df_p = df_popc_dope_mean[["frame", "mean", "std"]].rename(columns={"mean": "mean_pd", "std": "std_pd"})
    df_diff = df_a.merge(df_p, on="frame")
    df_diff["delta_mean"] = df_diff["mean_all"] - df_diff["mean_pd"]
    # Propagação de erro simples
    df_diff["delta_std"]  = np.sqrt(df_diff["std_all"]**2 + df_diff["std_pd"]**2)
    df_diff["time_ns"]    = df_diff["frame"] * frame_dt_ns
    df_diff.to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=figsize)

    # Réplicas individuais
    for rep_a, rep_p in zip(rep_dfs_all_phos, rep_dfs_popc_dope):
        rep_a = rep_a.copy(); rep_p = rep_p.copy()
        rep_merged = rep_a[["frame", "thickness_A"]].merge(
            rep_p[["frame", "thickness_A"]], on="frame", suffixes=("_all", "_pd")
        )
        rep_merged["delta"]   = rep_merged["thickness_A_all"] - rep_merged["thickness_A_pd"]
        rep_merged["time_ns"] = rep_merged["frame"] * frame_dt_ns
        ax.plot(
            rep_merged["time_ns"], rep_merged["delta"],
            color=lighten_color(system_color, 0.35),
            linewidth=0.7, alpha=0.6
        )

    # Faixa std
    ax.fill_between(
        df_diff["time_ns"],
        df_diff["delta_mean"] - df_diff["delta_std"],
        df_diff["delta_mean"] + df_diff["delta_std"],
        color="gray", alpha=0.25
    )

    # Média
    ax.plot(df_diff["time_ns"], df_diff["delta_mean"], color=system_color, linewidth=1.5)
    ax.axhline(0, linestyle="--", linewidth=1)

    ax.set_ylabel(f"Δ thickness (Å) (All phospho − POPC+DOPE) — {system}")
    ax.set_xlabel("Time (ns)")
    ax.set_title("Sensitivity to lipid selection")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def plot_leaflet_mean_z_timeseries(
    df_mean,        # DataFrame com colunas: frame, z_upper_A_mean, z_upper_A_std, z_lower_A_mean, z_lower_A_std
    rep_dfs,        # lista de DataFrames por réplica (frame, z_upper_A, z_lower_A)
    system_color,
    frame_dt_ns,
    system,
    out_file="MT_leaflet_mean_z_timeseries.png",
    figsize=(12, 5)
):
    # Preparar réplicas para formato longo
    for idx, r_df in enumerate(rep_dfs):
        r_df["replica_id"] = f"rep_{idx}"
    df_rep_long = pd.concat(rep_dfs, ignore_index=True)
    df_rep_long["time_ns"] = df_rep_long["frame"] * frame_dt_ns

    df_plot_mean = df_mean.copy()
    df_plot_mean["time_ns"] = df_plot_mean["frame"] * frame_dt_ns

    plt.figure(figsize=figsize)

    color_upper = system_color
    color_lower = lighten_color(system_color, 0.6)

    for col, color in [("z_upper_A", color_upper), ("z_lower_A", color_lower)]:
        # Réplicas em Seaborn
        sns.lineplot(
            data=df_rep_long,
            x="time_ns",
            y=col,
            units="replica_id",
            estimator=None,
            color=lighten_color(color, 0.35),
            linewidth=0.7, alpha=0.6
        )

        # Faixa de desvio padrão
        plt.fill_between(
            df_plot_mean["time_ns"],
            df_plot_mean[f"{col}_mean"] - df_plot_mean[f"{col}_std"],
            df_plot_mean[f"{col}_mean"] + df_plot_mean[f"{col}_std"],
            color="gray", alpha=0.25
        )

        # Média em Seaborn
        sns.lineplot(
            data=df_plot_mean,
            x="time_ns",
            y=f"{col}_mean",
            color=color, linewidth=1.5
        )

    # Legendas customizadas
    line_upper = mlines.Line2D([], [], color=color_upper, linewidth=1.5, label="Folheto superior (Média)")
    line_lower = mlines.Line2D([], [], color=color_lower, linewidth=1.5, label="Folheto inferior (Média)")
    line_rep = mlines.Line2D([], [], color="gray", linewidth=0.7, alpha=0.6, label="Réplicas individuais")
    patch_sd = mpatches.Patch(color="gray", alpha=0.25, label="Desvio padrão (SD)")
    plt.legend(handles=[line_upper, line_lower, line_rep, patch_sd], loc="best")

    plt.ylabel("Z médio do folheto (Å)")
    plt.xlabel("Tempo (ns)")
    plt.title(f"Posições médias em z dos fosfatos por folheto — {system}")

    plt.tight_layout()
    plt.savefig(out_file, dpi=300)


def plot_leaflet_thickness_timeseries(
    df_mean,        # DataFrame com colunas: frame, thickness_A_mean, thickness_A_std
    rep_dfs,
    system_color,
    frame_dt_ns,
    system,
    out_file="MT_mean_phosp_z_position_by_leaflet.png",
    figsize=(12, 5)
):
    # Preparação formato longo
    for idx, r_df in enumerate(rep_dfs):
        r_df["replica_id"] = f"rep_{idx}"
    df_rep_long = pd.concat(rep_dfs, ignore_index=True)
    df_rep_long["time_ns"] = df_rep_long["frame"] * frame_dt_ns

    df_plot_mean = df_mean.copy()
    df_plot_mean["time_ns"] = df_plot_mean["frame"] * frame_dt_ns

    plt.figure(figsize=figsize)

    # Réplicas em Seaborn
    sns.lineplot(
        data=df_rep_long,
        x="time_ns",
        y="thickness_A",
        units="replica_id",
        estimator=None,
        color=lighten_color(system_color, 0.35),
        linewidth=0.7, alpha=0.6
    )

    # Faixa de desvio padrão
    plt.fill_between(
        df_plot_mean["time_ns"],
        df_plot_mean["thickness_A_mean"] - df_plot_mean["thickness_A_std"],
        df_plot_mean["thickness_A_mean"] + df_plot_mean["thickness_A_std"],
        color="gray", alpha=0.25
    )

    # Média em Seaborn
    sns.lineplot(
        data=df_plot_mean,
        x="time_ns",
        y="thickness_A_mean",
        color=system_color, linewidth=1.5
    )

    plt.ylabel("Espessura (Å)")
    plt.xlabel("Tempo (ns)")
    plt.title(f"Espessura z média da membrana (Decomposição) — {system}")

    plt.tight_layout()
    plt.savefig(out_file, dpi=300)


def plot_contacts_vs_thickness(
    df,
    x_col,
    contact_cutoff_A,
    out_file,
    title=None,
    figsize=(7, 6)
):
    plt.figure(figsize=figsize)

    sns.regplot(
        data=df,
        x=x_col,
        y="thickness_A",
        scatter_kws={"s": 10},
        line_kws={"lw": 2}
    )

    plt.xlabel(f"{x_col} (≤ {contact_cutoff_A} Å)")
    plt.ylabel("Thickness (Å)")

    if title is None:
        title = f"Thickness vs contacts: {x_col}"

    plt.title(title)

    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close()


# def plot_top_contact_correlations(
#     df,
#     df_corr,
#     contact_cutoff_A,
#     n_top=3
# ):
#     rank = (
#         df_corr[df_corr["y"] == "thickness_A"]
#         .assign(abspear=lambda x: x["pearson"].abs())
#         .sort_values("abspear", ascending=False)
#     )

#     top_classes = [
#         r for r in rank["x"].tolist()
#         if r != "contacts_allP"
#     ][:n_top]

#     for col in top_classes:
#         plot_contacts_vs_thickness(
#             df=df,
#             x_col=col,
#             contact_cutoff_A=contact_cutoff_A,
#             out_file=f"MT_{col}_vs_thickness.png"
#         )


def plot_lag_correlation(
    df,
    frame_dt_ns,
    system,
    max_lag=500,
    out_png="MT_lagcorr_contacts_allP_vs_thickness.png",
    out_csv="MT_lagcorr_contacts_allP_vs_thickness.csv",
    figsize=(10, 5)
):
    df_lag = lag_corr(
        df["contacts_allP_mean"],
        df["thickness_A_mean"],
        max_lag=max_lag
    )
    df_lag["lag_ns"] = df_lag["lag"] * frame_dt_ns
    df_lag.to_csv(out_csv, index=False)

    plt.figure(figsize=figsize)

    # Correlação em Seaborn
    sns.lineplot(
        data=df_lag,
        x="lag_ns",
        y="pearson",
        color=system_color
    )
    plt.axhline(0, linestyle="--", linewidth=1, color="gray")

    plt.xlabel("Lag (ns)  [if >0: contacts lead thickness]")
    plt.ylabel("Pearson r")
    plt.title(f"Lag correlation: contacts_allP vs thickness — {system}")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    plt.close()

    return df_lag



##############
# Run the script
##############
#%%
# Run all replicas

# Listas para acumular os DataFrames de cada réplica
all_df_global    = []   # lista de df_global por réplica
all_df_all_phos  = []   # lista de df_all_phos por réplica
all_df_popc_dope = []   # lista de df_popc_dope por réplica
all_df           = []   # lista de df (leaflets) por réplica

MAX_FRAMES = 40000  # limite máximo de frames por réplica

print("Starting Replicas Analyses\n\n")
for rep_idx, (rep_name, rep_trajs) in enumerate(replicas.items()):

    print(f"\n=== Rodando réplica: {rep_name} ===")

    # Carrega o Universe para esta réplica
    u = mda.Universe(psf_path, *rep_trajs)

    # Protein selection for lag correlation
    prot = u.select_atoms(protein_sel)

    # Recria as seleções de átomos para este universe
    P_all = u.select_atoms(p_sel_all)
    P_by_class = {res: u.select_atoms(f"resname {res} and name P") for res in all_phospho}

    # Define o frame de parada para não exceder MAX_FRAMES
    stop_frame = min(MAX_FRAMES, len(u.trajectory))

    # --- Espessura global (duas seleções de lipídios) ---
    df_popc_dope, leaflets_popc_dope, mt_popc_dope = run_memb_thickness(
        u, "POPC+DOPE", popc_dope, head_atom_sel="name P",
        stop=stop_frame
    )
    df_all_phos, leaflets_all_phos, mt_all_phos = run_memb_thickness(
        u, "All phospholipids", all_phospho, head_atom_sel="name P",
        stop=stop_frame
    )

    # Adiciona coluna identificando a réplica em cada DataFrame
    df_popc_dope["replica"] = rep_name
    df_all_phos["replica"]  = rep_name

    # Concatena para df_global desta réplica
    df_global_rep = pd.concat([df_popc_dope, df_all_phos], ignore_index=True)
    df_global_rep["replica"] = rep_name

    # --- Decomposição por folheto ---
    leaflets     = leaflets_all_phos
    thickness_ts = df_all_phos.set_index("frame")["thickness_A"]

    rows = []
    for ts in u.trajectory[:stop_frame]:   # respeita o limite de frames
        frame = ts.frame

        # leaflets.leaflets tem shape (n_lipids, n_frames), então para o frame atual, pegamos a coluna correta
        frame_col   = ts.frame  # índice do frame dentro da trajetória analisada
        leaflet_ids = leaflets.leaflets[:, frame_col]
        P_atoms     = u.select_atoms(p_sel_all)
        z_positions = P_atoms.positions[:, 2]

        upper = z_positions[leaflet_ids == 1]
        lower = z_positions[leaflet_ids == -1]

        if upper.size == 0 or lower.size == 0:
            z_upper, z_lower = np.nan, np.nan
        else:
            z_upper = float(np.mean(upper))
            z_lower = float(np.mean(lower))

        # Garante que z_upper é sempre o folheto com z mais alto
        # (corrige se o LiPyPhilic atribuiu os IDs invertidos para esta membrana)
        if not np.isnan(z_upper) and not np.isnan(z_lower) and z_upper < z_lower:
            z_upper, z_lower = z_lower, z_upper

        thickness = float(thickness_ts.loc[frame])

        # Contatos com a proteína - gráifco de lag correlation
        c_allP = count_contacts(prot, P_all, CONTACT_CUTOFF_A)
        c_by_class = {res: count_contacts(prot, P_by_class[res], CONTACT_CUTOFF_A) for res in all_phospho}

        row = {
            "frame":      frame,
            "z_upper_A":  z_upper,
            "z_lower_A":  z_lower,
            "thickness_A": thickness,
            "contacts_allP": c_allP,
            "replica":    rep_name,
        }

        # Salva por classe de lipídio (opcional, mas bom manter igual ao antigo)
        for res, val in c_by_class.items():
            row[f"contacts_{res}_P"] = val

        rows.append(row)

    df_rep = pd.DataFrame(rows)

    # Salva os CSVs desta réplica individualmente
    rep_suffix = f"{system_name}_rep{rep_idx}"
    df_global_rep.to_csv(os.path.join(out_dir, f"MT_df_global_{rep_suffix}.csv"),    index=False)
    df_all_phos.to_csv(  os.path.join(out_dir, f"MT_df_all_phos_{rep_suffix}.csv"),  index=False)
    df_popc_dope.to_csv( os.path.join(out_dir, f"MT_df_popc_dope_{rep_suffix}.csv"), index=False)
    df_rep.to_csv(       os.path.join(out_dir, f"MT_df_{rep_suffix}.csv"),            index=False)

    # Acumula nas listas globais
    all_df_global.append(df_global_rep)
    all_df_all_phos.append(df_all_phos)
    all_df_popc_dope.append(df_popc_dope)
    all_df.append(df_rep)

print("\n\nFinished Replicas Analyses\n\n")

print("Aggregating")

# df_global: agrupa por "set" (POPC+DOPE vs All phospholipids) e frame
df_global_stats, df_global_all = compute_replica_stats(
    all_df_global, groupby_cols=["set"], value_col="thickness_A"
)

# df_all_phos e df_popc_dope: agrupa só por frame
df_all_phos_stats, df_all_phos_combined = compute_replica_stats(
    all_df_all_phos, groupby_cols=["set"], value_col="thickness_A"
)
df_popc_dope_stats, df_popc_dope_combined = compute_replica_stats(
    all_df_popc_dope, groupby_cols=["set"], value_col="thickness_A"
)

# df (folhetos): agrupa por frame para z_upper, z_lower, thickness para tirar a média entre as réplicas
df_combined = pd.concat(all_df, ignore_index=True)

# Lista de colunas para tirar média (incluindo os contatos)
columns_to_aggregate = ["z_upper_A", "z_lower_A", "thickness_A", "contacts_allP"] + [f"contacts_{res}_P" for res in all_phospho]
df_stats = (
    df_combined
    .groupby("frame")[columns_to_aggregate]
    .agg(["mean", "std"])
    .reset_index()
)
# Achata MultiIndex de colunas: (z_upper_A, mean) → z_upper_A_mean
df_stats.columns = ["frame"] + [f"{col}_{stat}" for col, stat in df_stats.columns[1:]]



#%%
# Salva os CSVs de médias entre réplicas (usados nos gráficos)
df_global_stats.to_csv(    df_global_mean_csv,    index=False)
df_all_phos_stats.to_csv(  df_all_phos_mean_csv,  index=False)
df_popc_dope_stats.to_csv( df_popc_dope_mean_csv, index=False)
df_stats.to_csv(           df_mean_csv,           index=False)

# Lê os CSVs de médias para os gráficos
read_global    = pd.read_csv(df_global_mean_csv)
read_all_phos  = pd.read_csv(df_all_phos_mean_csv)
read_popc_dope = pd.read_csv(df_popc_dope_mean_csv)
read_df        = pd.read_csv(df_mean_csv)

# Lê também os CSVs individuais das réplicas para as timeseries
rep_dfs_global    = [pd.read_csv(os.path.join(out_dir, f"MT_df_global_{system_name}_rep{i}.csv"))    for i in range(len(replicas))]
rep_dfs_all_phos  = [pd.read_csv(os.path.join(out_dir, f"MT_df_all_phos_{system_name}_rep{i}.csv"))  for i in range(len(replicas))]
rep_dfs_popc_dope = [pd.read_csv(os.path.join(out_dir, f"MT_df_popc_dope_{system_name}_rep{i}.csv")) for i in range(len(replicas))]
rep_dfs           = [pd.read_csv(os.path.join(out_dir, f"MT_df_{system_name}_rep{i}.csv"))           for i in range(len(replicas))]


#%%
# Plot the graphs
print("Plotting")

## Global membrane thickness comparison

# Violino: usa df_global_all (empilha todas as réplicas — apropriado para distribuição)
plot_thickness_violin(pd.concat(rep_dfs_global, ignore_index=True), system=system_name, out_file=out_thick_violin)

# Timeseries: média + réplicas + std
# Apenas POPC+DOPE
plot_thickness_timeseries(
    df_mean=read_popc_dope,
    rep_dfs_filtered=rep_dfs_popc_dope,
    set_to_plot="POPC+DOPE",  # <--- Garanta que esse nome está idêntico ao do CSV
    system_color=system_color,
    frame_dt_ns=frame_dt_ns,
    system=system_name,
    out_file=out_thick_time_all_phospho
)
# Apenas All phospholipids
plot_thickness_timeseries(
    df_mean=read_all_phos,
    rep_dfs_filtered=rep_dfs,
    set_to_plot="All phospholipids",  # <--- Garanta que esse nome está idêntico ao do CSV
    system_color=system_color,
    frame_dt_ns=frame_dt_ns,
    system=system_name,
    out_file=out_thick_time_dope_popc
)

# Delta timeseries
plot_thickness_difference_timeseries(
    read_all_phos, read_popc_dope,
    rep_dfs_all_phos=rep_dfs_all_phos,
    rep_dfs_popc_dope=rep_dfs_popc_dope,
    system_color=system_color,
    frame_dt_ns=frame_dt_ns,
    system=system_name,
    out_png=out_diff_time
)

## Leaflet decomposition

plot_leaflet_mean_z_timeseries(
    read_df, rep_dfs,
    system_color=system_color,
    frame_dt_ns=frame_dt_ns,
    system=system_name,
    out_file=out_leaf_mean_z
)

plot_leaflet_thickness_timeseries(
    read_df, rep_dfs,
    system_color=system_color, 
    frame_dt_ns=frame_dt_ns,
    system=system_name,
    out_file=out_leaf_thick
)

## Lag correlation (usa a média entre réplicas)
plot_lag_correlation(
    df=read_df,
    out_png=out_lag_corr,
    frame_dt_ns=frame_dt_ns,
    system=system_name,
    max_lag=500
)



# # Contacts vs thickness scatter + regression (total phospholipids)
# plt.figure(figsize=(7, 6))
# sns.regplot(data=df, x="contacts_allP", y="thickness_A", scatter_kws={"s": 10}, line_kws={"lw": 2})
# plt.xlabel(f"Protein contacts to phospholipid P (≤ {CONTACT_CUTOFF_A} Å)")
# plt.ylabel("Thickness (Å)")
# plt.title("Thickness vs protein–lipid contacts (all phospholipids)")
# plt.tight_layout()
# plt.savefig("MT_contacts_vs_thickness_allP.png", dpi=300)
# plt.show()

# # Per-class contacts vs thickness (small multiples in one figure is messy; do top 2–3)
# # Pick the top 3 by absolute Pearson with thickness
# rank = (
#     df_corr[df_corr["y"] == "thickness_A"]
#     .assign(abspear=lambda x: x["pearson"].abs())
#     .sort_values("abspear", ascending=False)
# )
# top_classes = [r for r in rank["x"].tolist() if r != "contacts_allP"][:3]

# for col in top_classes:
#     plt.figure(figsize=(7, 6))
#     sns.regplot(data=df, x=col, y="thickness_A", scatter_kws={"s": 10}, line_kws={"lw": 2})
#     plt.xlabel(f"{col} (≤ {CONTACT_CUTOFF_A} Å)")
#     plt.ylabel("Thickness (Å)")
#     plt.title(f"Thickness vs contacts: {col}")
#     plt.tight_layout()
#     plt.savefig(f"MT_{col}_vs_thickness.png", dpi=300)
#     plt.show()

print(f"\nDone with Membrane Thickness — {system_name}")
print(f"Outputs saved at {out_dir} as \"MT_[...]\"")

