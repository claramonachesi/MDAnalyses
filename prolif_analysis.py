"""
ProLIF Protein-Ligand Interaction Fingerprint Analysis
=======================================================
Two-stage script for analysing protein-ligand interaction fingerprints
across multiple MD simulation systems (controls + test ligands), each
with 3 replicas.

STAGE 1: Compute per-replica ProLIF fingerprints and save to CSV.
         Also computes Cα-based PCA coordinates for all systems (including apo).
         Run this once per system — it reads the trajectories (slow).

STAGE 2: Load all saved CSVs and produce all comparative plots.
         No trajectory reading — fast, safe to re-run for plot tweaks.

Interaction partners per frame:
  - Protein residues + zinc ion  ↔  ligand  (all interaction types + water bridges)
  - Membrane lipids              ↔  ligand  (hydrophobic, H-bond, VdW)

Replica handling:
  - Each replica is computed independently
  - Frequencies are reported as mean ± SD across the 3 replicas
  - Replicas are pooled only for PCA (all frames shown, colored by system)

Apo system:
  - Has no ligand → excluded from all fingerprint analyses
  - Included in the conformational PCA (Cα coordinates)

Dependencies:
  MDAnalysis >= 2.4, prolif >= 2.0, rdkit, numpy, pandas,
  scipy, scikit-learn, statsmodels, seaborn, matplotlib
"""


##############
# Define all
##############
#print("=" * 60)
print("############################################################")
print("###ProLIF Protein-Ligand Interaction Fingerprint Analysis###")
print("############################################################")
#print("=" * 60)

#%%
# Imports

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Patch
import seaborn as sns
from scipy.spatial import ConvexHull
from scipy.stats import fisher_exact
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests
import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance
from MDAnalysis.topology.guessers import guess_types
from MDAnalysis.analysis.base import AnalysisFromFunction
import prolif

warnings.filterwarnings("ignore")  # suppress RDKit/ProLIF minor warnings

#%% 
# Changeable variables


# Systems dictionary
# Each entry defines one simulation system.
# Keys:
#   psf         : path to PSF topology file
#   replicas    : dict of replica_id → list of DCD file paths
#                 (list allows multi-part trajectories per replica)
#   color       : hex color for this system in all plots
#   role        : "activator" | "inhibitor" | "test" | "apo"
#   ligand_sel  : MDAnalysis selection string for the ligand
#                 (use resname or segid, e.g. "resname UNK" or "segid LPCA")
#
# NOTE: The apo system has no ligand_sel — set it to None.
# NOTE: All systems must share the same protein residue numbering.

systems = {

    # Apo (no ligand)
    "APO": {
        "psf": "/media/clara/HD_clara_4T/dinamica/apo_system/production_analyses/system_wi.psf",
        "replicas": {
            "Rep. 1": ["/media/clara/HD_clara_4T/dinamica/apo_system/production_analyses/prod_apo_rep1_1-400ns.dcd"],
            
            "Rep. 2": ["/media/clara/HD_clara_4T/dinamica/apo_system/production_analyses/prod_apo_rep2_1.dcd",
                     "/media/clara/HD_clara_4T/dinamica/apo_system/production_analyses/prod_apo_rep2_2.dcd"],
            
            "Rep. 3": ["/media/clara/HD_clara_4T/dinamica/apo_system/production_analyses/prod_apo_rep3_1-400ns.dcd"],
        },
        "color": "#f06510",   
        "role": "apo",
        "ligand_sel": None,   # no ligand
    },

    # Control1: LPC C18:1 - Protein activator 1
    "LPC": {
        "psf": "/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses/system_lpc_wi.psf",
        "replicas": {
            "Rep. 1": ["/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses/prod_lpc_rep1_1-400ns.dcd"],

            "Rep. 2": ["/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses/prod_lpc_rep2_1-400ns.dcd"],

            "Rep. 3": ["/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses/prod_lpc_rep3_1.dcd",
                     "/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses/prod_lpc_rep3_2.dcd",
                     "/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses/prod_lpc_rep3_3.dcd",
                     "/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses/prod_lpc_rep3_4.dcd",
                     "/media/clara/HD_clara_4T/dinamica/lpc_system/production_analyses/prod_lpc_rep3_5.dcd"],
        },
        "color": "#0c559f",  
        "role": "activator",
        "ligand_sel": "resname UNK",
    },

    # Control: PAF C16:0 - Protein activator 2
    "PAF": {
        "psf": "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/system_paf_wi.psf",
        "replicas": {
            "Rep. 1": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep1_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep1_2.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep1_3.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep1_4.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep1_5.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep1_6.dcd"],

            "Rep. 2": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep2_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep2_2.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep2_3.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep2_4.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep2_5.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep2_6.dcd",],

            "Rep. 3": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep3_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep3_2.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/paf_system/production_analyses/prod_paf_rep3_3.dcd",],
        },
        "color": "#e31a1d",  
        "role": "activator",
        "ligand_sel": "resname UNL",
    },

    # Control: WEB 2086 - Protein Inhibitor
    "WEB": {
        "psf": "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/web_system/production_analyses/system_web_wi.psf",
        "replicas": {
            "Rep. 1": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/web_system/production_analyses/prod_web_rep1_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/web_system/production_analyses/prod_web_rep1_2.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/web_system/production_analyses/prod_web_rep1_3.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/web_system/production_analyses/prod_web_rep1_4.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/web_system/production_analyses/prod_web_rep1_5.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/web_system/production_analyses/prod_web_rep1_6.dcd",],

            "Rep. 2": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/web_system/production_analyses/prod_web_rep2_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/web_system/production_analyses/prod_web_rep2_2.dcd",],

            "Rep. 3": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/web_system/production_analyses/prod_web_rep3_1.dcd"],
        },
        "color": "#844793",  
        "role": "inhibitor",
        "ligand_sel": "resname UNL",
    },

    # MCM5 - Test Ligand 1
    "MCM5": {
        "psf": "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/system_mcm5_wi.psf",
        "replicas": {
            "Rep. 1": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/prod_mcm5_rep1_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/prod_mcm5_rep1_2.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/prod_mcm5_rep1_3.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/prod_mcm5_rep1_4.dcd",],

            "Rep. 2": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/prod_mcm5_rep2_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/prod_mcm5_rep2_2.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/prod_mcm5_rep2_3.dcd",],

            "Rep. 3": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/prod_mcm5_rep3_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/prod_mcm5_rep3_2.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/prod_mcm5_rep3_3.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm5_system/production_analyses/prod_mcm5_rep3_4.dcd",],
        },
        "color": "#368e48",   
        "role": "test",
        "ligand_sel": "resname UNK",
    },

    # MCM6 - Test Ligand 2
    "MCM6": {
        "psf": "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/system_mcm6_wi.psf",
        "replicas": {
            "Rep. 1": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/prod_mcm6_rep1_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/prod_mcm6_rep1_2.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/prod_mcm6_rep1_3.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/prod_mcm6_rep1_4.dcd",
                     ],

            "Rep. 2": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/prod_mcm6_rep2_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/prod_mcm6_rep2_2.dcd",],

            "Rep. 3": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/prod_mcm6_rep3_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/prod_mcm6_rep3_2.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/prod_mcm6_rep3_3.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/prod_mcm6_rep3_4.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm6_system/production_analyses/prod_mcm6_rep3_5.dcd",],
        },
        "color": "#8d2d00",   
        "role": "test",
        "ligand_sel": "resname UNK",
    },

    # # MCM8 - Test Ligand 3
    # "MCM8": {
    #     "psf": "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/system_test3.psf",
    #     "replicas": {
    #         "Rep. 1": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/traj_test3_rep1.dcd"],

    #         "Rep. 2": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/traj_test3_rep2.dcd"],

    #         "Rep. 3": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/traj_test3_rep3.dcd"],
    #     },
    #     "color": "#a1ff0a",   
    #     "role": "test",
    #     "ligand_sel": "resname UNK",
    # },

    # MCM12 - Test Ligand 4
    "MCM12": {
        "psf": "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm12_system/production_analyses/system_mcm12_wi.psf",
        "replicas": {
            "Rep. 1": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm12_system/production_analyses/prod_mcm12_rep1_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm12_system/production_analyses/prod_mcm12_rep1_2.dcd",],

            "Rep. 2": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm12_system/production_analyses/prod_mcm12_rep2_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm12_system/production_analyses/prod_mcm12_rep2_2.dcd",],

            "Rep. 3": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm12_system/production_analyses/prod_mcm12_rep3_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm12_system/production_analyses/prod_mcm12_rep3_2.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm12_system/production_analyses/prod_mcm12_rep3_3.dcd",],
        },
        "color": "#b81f80",   
        "role": "test",
        "ligand_sel": "resname UNK",
    },

    # MCM13 - Test Ligand 5
    "MCM13": {
        "psf": "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm13_system/production_analyses/system_mcm13_wi.psf",
        "replicas": {
            "Rep. 1": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm13_system/production_analyses/prod_mcm13_rep1_1.dcd"],

            "Rep. 2": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm13_system/production_analyses/prod_mcm13_rep2_1.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm13_system/production_analyses/prod_mcm13_rep2_2.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm13_system/production_analyses/prod_mcm13_rep2_3.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm13_system/production_analyses/prod_mcm13_rep2_4.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm13_system/production_analyses/prod_mcm13_rep2_5.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm13_system/production_analyses/prod_mcm13_rep2_6.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm13_system/production_analyses/prod_mcm13_rep2_7.dcd",
                     "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm13_system/production_analyses/prod_mcm13_rep2_8.dcd",],

            "Rep. 3": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm13_system/production_analyses/prod_mcm13_rep3_1.dcd"],
        },
        "color": "#ffd92f",  
        "role": "test",
        "ligand_sel": "resname UNK",
    },

    # MCM16 - Test Ligand 6
    "MCM16": {
        "psf": "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/system_test6.psf",
        "replicas": {
            "Rep. 1": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep1_1.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep1_2.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep1_3.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep1_4.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep1_5.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep1_6.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep1_7.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep1_8.dcd",],

            "Rep. 2": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep2_1.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep2_2.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep2_3.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep2_4.dcd",],

            "Rep. 3": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep3_1.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep3_2.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep3_3.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/prod_mcm16_rep3_4.dcd",],
        },
        "color": "#00cab1",  
        "role": "test",
        "ligand_sel": "resname UNK",
    },
}

# Control system names (used in differential analysis, Plot F)
#    These are the systems that test ligands will be compared against.
control_systems = ["LPC", "PAF", "WEB"]


# Output directory
out_dir = "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/production_analyses/out_analyses/ProLIF"



#%% 
# Fixed variables — analysis parameters

# Shared selections (same across all systems)

# Zinc ion selection string (MDAnalysis syntax)
zinc_sel = "resname ZN2"

# Lipid selection string — all lipid residue names in your membrane
lipid_sel = "resname CHL1 SLPI DSM ERG POPC PLPS DOPE PSPG CER2 POGL"
# lipid_sel = "resname SLPI DSM POPC PLPS DOPE PSPG CER2 POGL" # no Sterol - RDKit does deal well with them

# Water selection only within 5 Å of the ligand at each frame — needed for water-bridge detection
water_sel = "resname TIP3"


# Cavity residues
# List of residue numbers (integers) that define the binding cavity.
# Used in Stage 2 to filter heatmap columns to cavity-only views.
cavity_residues = [16, 17, 126, 130, 133, 134, 150, 153, 154, 157, 207, 210, 211, 214, 215, 218, 219, 249, 252, 253, 255, 256, 257, 259, 260, 262, 310, 311, 314, 315, 318]


# Handle simulation time correctly
timestep_fs = 2       # integration timestep in femtoseconds
dcdfreq     = 5000    # frames saved every N steps
frame_dt_ns = timestep_fs * dcdfreq / 1e6   # time per frame in ns (0.01 ns)
frame_dt_ps = frame_dt_ns * 1000.0          # time per frame in ps (10 ps)


# ProLIF interaction types
#    Full list of interaction types to compute for protein+zinc ↔ ligand.
#    WaterBridge requires water molecules to be present in the trajectory.
prot_interactions = [
    "HBDonor", "HBAcceptor", "Hydrophobic", "PiStacking",
    "PiCation", "CationPi", "Anionic", "Cationic",
    "MetalDonor", "MetalAcceptor", #"WaterBridge", "VdWContact"
]

# Interaction types for lipid ↔ ligand (no metal coordination or water bridges since lipids don't coordinate metals and water bridges are protein-specific).
lipid_interactions = [
    "HBDonor", "HBAcceptor", "Hydrophobic", #"VdWContact",
]


# Colour palette for interaction types
# Used in bar charts and stacked bar plots.
interaction_colors = {
    "HBDonor":      "#4878CF",
    "HBAcceptor":   "#6ACC65",
    "Hydrophobic":  "#D65F5F",
    "PiStacking":   "#B47CC7",
    "PiCation":     "#C4AD66",
    "CationPi":     "#77BEDB",
    "Anionic":      "#F0A500",   # was Ionic
    "Cationic":     "#E05C00",   # new — give it a distinct color
    "MetalDonor":   "#8B4513",   # was MetalCoordination
    "MetalAcceptor":"#A0522D",   # new — slightly lighter brown
    "VdWContact":   "#A9A9A9",
    "WaterBridge":  "#00CED1",
}


# Analysis thresholds
# Minimum mean frequency (across replicas) to include an interaction in plots.
freq_threshold       = 0.05   # 5% of frames — filters out very transient contacts
# Minimum |Δfrequency| for differential analysis (Plot F).
delta_freq_threshold = 0.10   # 10% difference
# FDR-adjusted p-value threshold for Fisher's exact test (Plot F).
fdr_threshold        = 0.05
# Minimum replica Pearson correlation to trigger a warning (Plot C).
replica_corr_warning = 0.70
# Number of top interactions to show in per-system bar chart (Plot B).
top_n_interactions   = 20
# Number of top PCA loadings to show in the loadings bar chart (Plot D2).
top_n_loadings       = 20
# Maximum number of frames to analyse per replica (set to None to use all frames)
max_frames = 40000
# Stride for ProLIF fingerprint computation (1 = every frame, 5 = every 5th frame)
prolif_stride = 10

# Seaborn
sns.set_context("paper")
sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})


# Output subdirectories
fp_dir        = os.path.join(out_dir, "fingerprints")   # Stage 1 CSVs
pca_coord_dir = os.path.join(out_dir, "pca_coords")     # Cα PCA CSVs
diff_dir      = os.path.join(out_dir, "differential")   # differential CSVs
plot_dir      = os.path.join(out_dir, "plots")          # all PNG figures

for d in [fp_dir, pca_coord_dir, diff_dir, plot_dir]:
    os.makedirs(d, exist_ok=True)

# Ordered system list for plots (controls first, then test ligands)
#   Apo is excluded from fingerprint plots but included in conformational PCA.
ligand_systems_ordered = (
    [s for s in systems if systems[s]["role"] == "activator"] +
    [s for s in systems if systems[s]["role"] == "inhibitor"] +
    [s for s in systems if systems[s]["role"] == "test"]
)
all_systems_ordered = (
    [s for s in systems if systems[s]["role"] == "apo"] +
    ligand_systems_ordered
)

print(f"\nSystems loaded: {list(systems.keys())}")
print(f"Output directory: {out_dir}\n")

#%% 
# Define Functions

# Analysis functions — fingerprint computation
#   These functions read trajectories and compute fingerprints.

def load_universe(psf, dcd_list):
    """
    Load an MDAnalysis Universe from a PSF topology and one or more DCD files.

    Parameters
    ----------
    psf      : str  — path to PSF topology file
    dcd_list : list — list of DCD trajectory file paths (in order)
                      Multiple DCDs are treated as one continuous trajectory.

    Returns
    -------
    MDAnalysis.Universe
    """
    if len(dcd_list) == 1:
        u = mda.Universe(psf, dcd_list[0])
    else:
        # Multiple DCDs per replica: MDAnalysis concatenates them in order
        u = mda.Universe(psf, *dcd_list)
    return u


def compute_prolif_fingerprint(u, ligand_sel, zinc_sel, lipid_sel, water_sel, n_frames=None):
    """
    Compute the ProLIF interaction fingerprint for one trajectory (one replica).

    Two fingerprints are computed and merged:
      1. (Protein + Zinc) ↔ Ligand  — all interaction types including WaterBridge
      2. Lipid             ↔ Ligand  — hydrophobic, H-bond, VdW only

    Lipid-derived columns are prefixed with "LIP_" to distinguish them from
    protein residue columns in downstream analyses.

    Parameters
    ----------
    u          : MDAnalysis.Universe
    ligand_sel : str — MDAnalysis selection string for the ligand
    zinc_sel   : str — MDAnalysis selection string for the zinc ion
    lipid_sel  : str — MDAnalysis selection string for membrane lipids
    water_sel  : str — MDAnalysis selection string for water molecules

    Returns
    -------
    pd.DataFrame — rows = frames, columns = interaction features
                   Column names: "ResName_ResNum_InteractionType"
                   Lipid columns prefixed with "LIP_"
    """
    # Select atom groups
    # Merge protein + zinc into one receptor AtomGroup so ProLIF treats zinc
    # as part of the receptor and reports ZN_MetalCoordination contacts.
    protein_atoms = u.select_atoms("protein")
    zinc_atoms    = u.select_atoms(zinc_sel)
    receptor      = protein_atoms + zinc_atoms   # combined receptor

    ligand_atoms  = u.select_atoms(ligand_sel)
    #OLD: water_atoms   = u.select_atoms(f"({water_sel}) and around 5 ({ligand_sel})", updating=True) # tava demorando muito

    if len(ligand_atoms) == 0:
        raise ValueError(f"Ligand selection '{ligand_sel}' returned 0 atoms. "
                         "Check your ligand_sel string.")
    if len(zinc_atoms) == 0:
        print(f"  WARNING: Zinc selection '{zinc_sel}' returned 0 atoms.")

    # Guess elements (required by ProLIF 2.1 RDKitConverter)
    # PSF topologies often lack explicit element records; MDAnalysis can infer
    # them from atom names. This must be done on the Universe, not the AtomGroup.
    if not hasattr(u.atoms, 'elements') or (u.atoms.elements == '').all():
        guessed_elements = guess_types(u.atoms.names)
        u.add_TopologyAttr('elements', guessed_elements)

    # Fingerprint 1: Protein+Zinc ↔ Ligand
    # Convert MDAnalysis AtomGroups to RDKit molecules via ProLIF
    fp_prot = prolif.Fingerprint(
        interactions=prot_interactions,
        count=False,
        # parameters={"WaterBridge": {"water": water_atoms}},
    )
    # water= argument enables water-bridge detection using explicit water atoms
    print("\n Running f_prot.run()")
    fp_prot.run(
        u.trajectory[:n_frames:prolif_stride],
        ligand_atoms,
        receptor,
        residues=None,   # scan all receptor residues
        converter_kwargs=({}, {"force": True}),  # (ligand_kwargs, receptor_kwargs)
        progress=True,
    )
    df_prot = fp_prot.to_dataframe()

    # Flatten MultiIndex columns: ("ResName_ResNum", "InteractionType")
    # → "ResName_ResNum_InteractionType"
    # handles both 2-level and 3-level MultiIndex
    if isinstance(df_prot.columns, pd.MultiIndex):
        df_prot.columns = ["_".join(str(x) for x in col).strip("_")
                        for col in df_prot.columns]
    else:
        df_prot.columns = [str(c) for c in df_prot.columns]

    # Fingerprint 2: Lipid ↔ Ligand
    # Lipid contacts (manual, bypasses RDKit crash)
    # All lipid types including sterols — no ProLIF, no segfault
    print("Running lipid fingerprint")
    df_lipid = compute_lipid_contacts(
        u, ligand_sel, lipid_sel,
        n_frames=n_frames, stride=prolif_stride,
    )

    # Reset indices so concat aligns by position
    df_prot = df_prot.reset_index(drop=True)
    df_lipid = df_lipid.reset_index(drop=True)

    # Merge protein + lipid fingerprints
    df_merged = pd.concat([df_prot, df_lipid], axis=1)
    df_merged = df_merged.fillna(0).astype(int)

    return df_merged

def compute_lipid_contacts(u, ligand_sel, lipid_sel, n_frames=None, stride=1,
                           hydro_cutoff=4.5, hbond_cutoff=3.5):
    """
    Compute all lipid-ligand contacts manually using MDAnalysis distances.
    Bypasses ProLIF entirely — avoids RDKit segfaults with complex lipids.
    
    Contacts are classified as:
      - Hydrophobic: any heavy atom within hydro_cutoff Å of ligand
      - HBDonor: lipid O/N atoms within hbond_cutoff Å of ligand
      - HBAcceptor: lipid O/N atoms within hbond_cutoff Å of ligand
        (simplified — true donor/acceptor classification would require
         hydrogen positions, which are often missing in coarse-grained or
         extended-system lipids)
    
    Returns DataFrame with LIP_ prefixed columns matching ProLIF format.
    """

    ligand = u.select_atoms(ligand_sel)
    # Updating selection — re-evaluated each frame for consistency
    nearby_lipids = u.select_atoms(
        f"({lipid_sel}) and around 10 ({ligand_sel})", updating=True
    )

    records = []
    for ts in u.trajectory[:n_frames:stride]:
        frame_contacts = {}
        
        if len(nearby_lipids) == 0:
            records.append(frame_contacts)
            continue

        for lipid_res in nearby_lipids.residues:
            lipid_atoms = lipid_res.atoms

            # Hydrophobic: any heavy atom within cutoff
            pairs, dists = capped_distance(
                ligand.positions, lipid_atoms.positions,
                max_cutoff=hydro_cutoff,
                box=u.dimensions,
            )

            if len(pairs) > 0:
                col = f"LIP_{lipid_res.resname}_{lipid_res.resid}_Hydrophobic"
                frame_contacts[col] = 1

                # H-bond capable atoms (O and N) — simplified classification
                hb_atoms = lipid_atoms.select_atoms("name O* or name N*")
                if len(hb_atoms) > 0:
                    hb_pairs, hb_dists = capped_distance(
                        ligand.positions, hb_atoms.positions,
                        max_cutoff=hbond_cutoff,
                        box=u.dimensions,
                    )
                    if len(hb_pairs) > 0:
                        col_hb = f"LIP_{lipid_res.resname}_{lipid_res.resid}_HBDonor"
                        frame_contacts[col_hb] = 1

        records.append(frame_contacts)

    df = pd.DataFrame(records).fillna(0).astype(int)
    return df

def run_system_fingerprints(system_name, system_info):
    """
    Compute and save ProLIF fingerprints for all 3 replicas of one system.

    For each replica:
      - Loads the Universe
      - Runs compute_prolif_fingerprint()
      - Adds metadata columns (system_name, replica_id, frame_index, time_ns)
      - Saves to CSV: {fp_dir}/{system_name}_rep{N}_fingerprint.csv

    Also saves a combined CSV with all replicas stacked:
      {fp_dir}/{system_name}_all_reps_fingerprint.csv

    Parameters
    ----------
    system_name : str  — key from the systems dict
    system_info : dict — value from the systems dict

    Returns
    -------
    dict : replica_id → pd.DataFrame (per-replica fingerprint with metadata)
    """
    print(f"\n{'─'*50}")
    print(f"  Computing fingerprints: {system_name}")
    print(f"{'─'*50}")

    replica_dfs = {}

    for rep_id, dcd_list in system_info["replicas"].items():
        print(f"\n  Replica: {rep_id}")

        # Skip if this replica's CSV already exists
        out_path = os.path.join(fp_dir, f"{system_name}_{rep_id}_fingerprint.csv")
        if os.path.isfile(out_path):
            with open(out_path) as f:
                complete = any(line.strip() == "# COMPLETE" for line in f)
            if complete:
                print(f"  Already complete — skipping: {rep_id}\n{out_path}\n")
                replica_dfs[rep_id] = pd.read_csv(out_path, comment="#")
                continue
            else:
                print(f"  Incomplete file detected — recomputing: {out_path}")

        # Load Universe for this replica
        u = load_universe(system_info["psf"], dcd_list)
        n_frames_total = len(u.trajectory)
        n_frames = min(n_frames_total, max_frames) if max_frames is not None else n_frames_total
        if n_frames < n_frames_total:
            print(f"  Frames: {n_frames_total} total — analysing first {n_frames} ({n_frames * frame_dt_ns:.1f} ns)")
        else:
            print(f"  Frames: {n_frames}  ({n_frames * frame_dt_ns:.1f} ns)")


        # Compute fingerprint
        df = compute_prolif_fingerprint(
            u,
            ligand_sel=system_info["ligand_sel"],
            zinc_sel=zinc_sel,
            lipid_sel=lipid_sel,
            water_sel=water_sel,
            n_frames=n_frames
        )

        # Add metadata columns for traceability
        df.insert(0, "system",   system_name)
        df.insert(1, "replica",  rep_id)
        df.insert(2, "frame",    np.arange(len(df)))
        df.insert(3, "time_ns",  np.arange(len(df)) * frame_dt_ns * prolif_stride)

        # Save per-replica CSV
        out_path = os.path.join(fp_dir, f"{system_name}_{rep_id}_fingerprint.csv")
        df.to_csv(out_path, index=False)
        # Append sentinel line — confirms the file was written completely
        with open(out_path, "a") as f:
            f.write("# COMPLETE")
        print(f"  Saved: {out_path}")

        replica_dfs[rep_id] = df

    # Save combined (all replicas) CSV for this system
    df_all = pd.concat(replica_dfs.values(), ignore_index=True)
    out_all = os.path.join(fp_dir, f"{system_name}_all_reps_fingerprint.csv")
    df_all.to_csv(out_all, index=False)
    # Append sentinel line — confirms the file was written completely
    with open(out_all, "a") as f:
        f.write("# COMPLETE")
    print(f"\n  Combined CSV saved: {out_all}")

    return replica_dfs


def compute_ca_pca_coords(system_name, system_info):
    """
    Compute Cα coordinate PCA for one system (all replicas concatenated).

    This is used to include the apo system in the conformational PCA (Plot D).
    The raw Cα coordinates (not PCA-projected) are saved; projection happens
    in Stage 2 after pooling all systems so the PCA space is shared.

    For each replica:
      - Extracts Cα XYZ coordinates per frame → flattened vector
      - Saves to CSV: {pca_coord_dir}/{system_name}_{rep_id}_ca_coords.csv

    Parameters
    ----------
    system_name : str
    system_info : dict

    Returns
    -------
    None (saves CSVs to disk)
    """
    print(f"\n == Computing Cα coordinates for PCA: {system_name} ==")

    for rep_id, dcd_list in system_info["replicas"].items():

        # Skip if this replica's CSV already exists
        out_path = os.path.join(pca_coord_dir, f"{system_name}_{rep_id}_ca_coords.csv")
        if os.path.isfile(out_path):
            with open(out_path) as f:
                complete = any(line.strip() == "# COMPLETE" for line in f)
            if complete:
                print(f"    Already complete — skipping: {rep_id}\n{out_path}\n")
                continue
            else:
                print(f"    Incomplete file detected — recomputing: {out_path}")


        u = load_universe(system_info["psf"], dcd_list)

        # Select only Cα atoms for the conformational PCA
        ca_atoms = u.select_atoms("name CA")
        n_ca     = len(ca_atoms)
        n_frames_total = len(u.trajectory)
        n_frames = min(n_frames_total, max_frames) if max_frames is not None else n_frames_total

        if n_frames < n_frames_total:
            print(f"    Truncating Ca PCA to first {n_frames} frames (of {n_frames_total})")

        # Collect flattened Cα XYZ per frame: shape (n_frames, n_ca * 3)
        # coords = ca_atoms.positions.copy()  # just to get shape — not used
        # Use AnalysisFromFunction for fast C-level frame iteration
        ca_analysis = AnalysisFromFunction(
            lambda ag: ag.positions.flatten().copy(),
            ca_atoms
        )
        ca_analysis.run(start=0, stop=n_frames, step=1)
        coords = np.array(ca_analysis.results["timeseries"])  # shape: (n_frames, n_ca*3)

        # Build DataFrame with metadata
        col_names = [f"CA{j}_{ax}" for j in range(n_ca) for ax in ["x", "y", "z"]]
        df_coords = pd.DataFrame(coords, columns=col_names)
        df_coords.insert(0, "system",  system_name)
        df_coords.insert(1, "replica", rep_id)
        df_coords.insert(2, "frame",   np.arange(n_frames))

        # Save per-replica CSV
        out_path = os.path.join(pca_coord_dir, f"{system_name}_{rep_id}_ca_coords.csv")
        df_coords.to_csv(out_path, index=False)
        # Append sentinel line — confirms the file was written completely
        with open(out_path, "a") as f:
            f.write("# COMPLETE")
        print(f"    Saved: {out_path}")
    print(f"\n == Done computing Cα coordinates for PCA: {system_name} ==")


# Helper functions — data loading and aggregation

def load_all_fingerprints():
    """
    Load the combined (all-replica) fingerprint CSV for every ligand system.

    Returns
    -------
    dict : system_name → pd.DataFrame (all replicas, with metadata columns)
    """
    all_fps = {}
    for sname in ligand_systems_ordered:
        csv_path = os.path.join(fp_dir, f"{sname}_all_reps_fingerprint.csv")
        if not os.path.exists(csv_path):
            print(f"  WARNING: Missing fingerprint CSV for {sname}: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        all_fps[sname] = df
        print(f"  Loaded: {sname}  ({len(df)} frames, {len(df.columns)-4} features)")
    return all_fps


def get_feature_columns(df):
    """
    Return only the interaction feature columns (exclude metadata columns).

    Metadata columns are: system, replica, frame, time_ns
    """
    meta_cols = {"system", "replica", "frame", "time_ns"}
    return [c for c in df.columns if c not in meta_cols]


def compute_per_replica_frequencies(df):
    """
    Compute the mean interaction frequency for each replica independently.

    Parameters
    ----------
    df : pd.DataFrame — all-replica fingerprint DataFrame (with metadata cols)

    Returns
    -------
    pd.DataFrame — rows = replicas, columns = interaction features
                   Values = fraction of frames where interaction is active (0–1)
    """
    feat_cols = get_feature_columns(df)
    rep_freqs = (
        df.groupby("replica")[feat_cols]
        .mean()   # mean over frames within each replica
    )
    return rep_freqs


def compute_system_frequency_stats(df):
    """
    Compute mean and SD of interaction frequencies across the 3 replicas.

    Steps:
      1. Compute per-replica frequency vector (fraction of frames active)
      2. Take mean and SD across replicas

    Parameters
    ----------
    df : pd.DataFrame — all-replica fingerprint DataFrame

    Returns
    -------
    mean_freq : pd.Series — mean frequency per feature across replicas
    std_freq  : pd.Series — SD of frequency per feature across replicas
    """
    rep_freqs = compute_per_replica_frequencies(df)
    mean_freq = rep_freqs.mean(axis=0)
    std_freq  = rep_freqs.std(axis=0, ddof=1)   # sample SD (ddof=1)
    return mean_freq, std_freq


def align_columns(fps_dict):
    """
    Align all system DataFrames to a common set of feature columns.

    When different systems have different interaction columns (e.g., a contact
    present in one system but not another), this fills missing columns with 0
    so all DataFrames share the same column space for PCA and heatmaps.

    Parameters
    ----------
    fps_dict : dict — system_name → pd.DataFrame

    Returns
    -------
    dict — system_name → pd.DataFrame (aligned, same columns in all)
    list — sorted list of all feature column names
    """
    meta_cols = ["system", "replica", "frame", "time_ns"]

    # Collect union of all feature columns across systems
    all_feat_cols = set()
    for df in fps_dict.values():
        all_feat_cols.update(get_feature_columns(df))
    all_feat_cols = sorted(all_feat_cols)

    # Reindex each DataFrame to the full column set, filling missing with 0
    aligned = {}
    for sname, df in fps_dict.items():
        feat_df = df[get_feature_columns(df)].reindex(
            columns=all_feat_cols, fill_value=0
        )
        # Re-attach metadata columns
        meta_df = df[meta_cols].reset_index(drop=True)
        aligned[sname] = pd.concat(
            [meta_df, feat_df.reset_index(drop=True)], axis=1
        )

    return aligned, all_feat_cols


def filter_cavity_columns(feat_cols, cavity_residues):
    """
    Filter feature column names to those involving cavity residues.

    Column name format: "ResName_ResNum_InteractionType"
    or for lipids: "LIP_ResName_ResNum_InteractionType"

    Parameters
    ----------
    feat_cols      : list of str — all feature column names
    cavity_residues: list of int — residue numbers defining the cavity

    Returns
    -------
    list of str — subset of feat_cols matching cavity residues
    """
    cavity_set = set(str(r) for r in cavity_residues)
    cavity_cols = []
    for col in feat_cols:
        parts = col.split("_")
        # Residue number is the second-to-last part before InteractionType
        # Format: ResName_ResNum_InteractionType  → parts[-2] is ResNum
        # For LIP_ prefix: LIP_ResName_ResNum_InteractionType → parts[-2] is ResNum
        if len(parts) >= 3 and parts[-2] in cavity_set:
            cavity_cols.append(col)
    return cavity_cols


def get_interaction_type(col_name):
    """
    Extract the interaction type from a column name.

    Column format: "ResName_ResNum_InteractionType"
    Lipid format:  "LIP_ResName_ResNum_InteractionType"

    Returns the interaction type string (last underscore-separated token),
    prefixed with "Lipid_" for lipid columns.
    """
    if col_name.startswith("LIP_"):
        return "Lipid_" + col_name.split("_")[-1]
    return col_name.split("_")[-1]


#%% 
# Define Plotting functions 

def plot_A_heatmap(fps_dict, all_feat_cols, systems, plot_dir):
    """
    Plot A — Interaction frequency heatmap across all systems.

    Produces three variants:
      A1: All interactions (full protein scan)
      A2: Cavity-only interactions
      A3: Cavity-only with lipid interactions shown as a separate column block

    Rows    = systems (controls first, then test ligands)
    Columns = (residue, interaction_type) pairs, clustered by similarity
    Color   = mean frequency across replicas (0–1)
    Row labels are colored by system color.

    Parameters
    ----------
    fps_dict     : dict — aligned system_name → pd.DataFrame
    all_feat_cols: list — all feature column names
    systems      : dict — systems configuration dict
    plot_dir     : str  — output directory for plots
    """
    print("\n  Plotting A: Interaction frequency heatmap...")

    # Build frequency matrix: rows = systems, cols = features
    freq_matrix = {}
    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        mean_freq, _ = compute_system_frequency_stats(fps_dict[sname])
        freq_matrix[sname] = mean_freq

    freq_df = pd.DataFrame(freq_matrix, index=all_feat_cols).T
    # Rows = systems, columns = features

    # Remove features that are never active above threshold in any system
    active_cols = freq_df.columns[freq_df.max(axis=0) >= freq_threshold]
    freq_df = freq_df[active_cols]

    # Row colors (system colors)
    row_colors = pd.Series(
        {sname: systems[sname]["color"] for sname in freq_df.index},
        name="System"
    )

    def _draw_heatmap(data, title, filename, row_colors):
        """Internal helper to draw and save one heatmap variant."""
        if data.empty or data.shape[1] == 0:
            print(f"    Skipping {filename}: no features pass threshold.")
            return

        fig_width  = max(14, min(data.shape[1] * 0.35, 60))
        fig_height = max(5,  data.shape[0] * 0.7 + 2)

        g = sns.clustermap(
            data,
            figsize=(fig_width, fig_height),
            cmap="YlOrRd",
            vmin=0, vmax=1,
            row_cluster=False,    # preserve system order (controls first)
            col_cluster=True,     # cluster similar interaction patterns
            row_colors=row_colors,
            linewidths=0.3,
            linecolor="white",
            xticklabels=True,
            yticklabels=True,
            cbar_kws={"label": "Frequência de interação", "shrink": 0.5},
        )

        # Annotate cells with frequency value if > 0.3 (avoid clutter)
        ax = g.ax_heatmap
        for i, row_label in enumerate(g.dendrogram_row.reordered_ind
                                       if g.dendrogram_row else range(data.shape[0])):
            for j, col_idx in enumerate(g.dendrogram_col.reordered_ind):
                val = data.iloc[row_label, col_idx]
                if val > 0.30:
                    ax.text(j + 0.5, i + 0.5, f"{val:.2f}",
                            ha="center", va="center",
                            fontsize=6, color="black")

        # Color row tick labels by system color
        for tick_label in ax.get_yticklabels():
            sname = tick_label.get_text()
            if sname in systems:
                tick_label.set_color(systems[sname]["color"])
                tick_label.set_fontweight("bold")

        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Tipo de interação de cada resíduo", fontsize=10)
        plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)

        out_path = os.path.join(plot_dir, filename)
        g.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"    Saved: {out_path}")

    # A1: All interactions
    _draw_heatmap(freq_df, "Frequência de interação - todos os resíduos",
                  "plot_A1_heatmap_all.png", row_colors)

    # A2: Cavity-only
    cavity_cols = filter_cavity_columns(list(freq_df.columns), cavity_residues)
    cavity_cols = [c for c in cavity_cols if not c.startswith("LIP_")]
    _draw_heatmap(freq_df[cavity_cols] if cavity_cols else freq_df,
                  "Frequência de interação - resíduos da cavidade",
                  "plot_A2_heatmap_cavity.png", row_colors)

    # A3: Cavity + lipid block
    lipid_cols  = [c for c in freq_df.columns if c.startswith("LIP_")]
    combined_cols = cavity_cols + lipid_cols
    _draw_heatmap(freq_df[combined_cols] if combined_cols else freq_df,
                  "Frequência de interação - reasíduos da cavidade + contatos lipídicos",
                  "plot_A3_heatmap_cavity_lipid.png", row_colors)


def plot_B_top_interactions(fps_dict, systems, plot_dir):
    """
    Plot B — Top N interactions bar chart, one subplot per system.

    Shows the TOP_N_INTERACTIONS most frequent interactions for each system.
    Bars are colored by interaction type. Error bars show SD across replicas.
    Produces both individual per-system PNGs and one combined grid figure.

    Parameters
    ----------
    fps_dict : dict — aligned system_name → pd.DataFrame
    systems  : dict — systems configuration dict
    plot_dir : str
    """
    print("\n  Plotting B: Top interactions bar charts...")

    n_systems = len(ligand_systems_ordered)
    ncols = 3
    nrows = int(np.ceil(n_systems / ncols))
    fig_grid, axes_grid = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 8, nrows * 5),
        constrained_layout=True
    )
    axes_flat = axes_grid.flatten() if n_systems > 1 else [axes_grid]

    for ax_idx, sname in enumerate(ligand_systems_ordered):
        if sname not in fps_dict:
            continue

        mean_freq, std_freq = compute_system_frequency_stats(fps_dict[sname])

        # Filter to features above threshold and take top N
        active = mean_freq[mean_freq >= freq_threshold]
        top    = active.nlargest(top_n_interactions)
        top_std = std_freq[top.index]

        # Assign bar colors by interaction type
        bar_colors = [
            interaction_colors.get(get_interaction_type(col), "#333333")
            for col in top.index
        ]

        # Individual figure 
        fig_ind, ax_ind = plt.subplots(figsize=(9, 6))
        ax_ind.barh(
            range(len(top)), top.values[::-1],
            xerr=top_std.values[::-1],
            color=bar_colors[::-1],
            edgecolor="white", linewidth=0.5,
            error_kw={"elinewidth": 1.2, "capsize": 3, "ecolor": "black"},
        )
        ax_ind.set_yticks(range(len(top)))
        ax_ind.set_yticklabels(top.index[::-1], fontsize=8)
        ax_ind.set_xlabel("Frequência de interação média ± SD", fontsize=10)
        ax_ind.set_title(
            f"Top {top_n_interactions} interações — {sname}",
            fontsize=12, fontweight="bold",
            color=systems[sname]["color"]
        )
        ax_ind.set_xlim(0, 1.05)
        ax_ind.axvline(0.5, color="grey", linestyle="--", linewidth=0.8,
                       alpha=0.5, label="Frequência 50%")
        ax_ind.legend(fontsize=8)
        sns.despine(ax=ax_ind)

        ind_path = os.path.join(plot_dir, f"plot_B_top_interactions_{sname}.png")
        fig_ind.savefig(ind_path, dpi=150, bbox_inches="tight")
        plt.close(fig_ind)

        # Grid subplot
        ax = axes_flat[ax_idx]
        ax.barh(
            range(len(top)), top.values[::-1],
            xerr=top_std.values[::-1],
            color=bar_colors[::-1],
            edgecolor="white", linewidth=0.3,
            error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "black"},
        )
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top.index[::-1], fontsize=6)
        ax.set_xlabel("Frequ^ncia ± SD", fontsize=8)
        ax.set_title(sname, fontsize=9, color=systems[sname]["color"])
        ax.set_xlim(0, 1.05)
        sns.despine(ax=ax)

    # Hide unused subplots in the grid
    for ax in axes_flat[n_systems:]:
        ax.set_visible(False)

    # Add a shared legend for interaction type colors
    legend_patches = [
        Patch(color=col, label=itype)
        for itype, col in interaction_colors.items()
    ]
    fig_grid.legend(
        handles=legend_patches,
        title="Tipo de interação",
        loc="lower right",
        fontsize=7, title_fontsize=8,
        ncol=2, framealpha=0.8
    )
    fig_grid.suptitle("Top interações por sistena", fontsize=14, y=1.01)

    grid_path = os.path.join(plot_dir, "plot_B_top_interactions_all_systems.png")
    fig_grid.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig_grid)
    print(f"    Saved grid: {grid_path}")


def plot_C_replica_consistency(fps_dict, systems, plot_dir):
    """
    Plot C — Replica consistency heatmap (3×3 Pearson correlation matrix).

    For each system, computes the Pearson correlation between per-replica
    frequency vectors. Values close to 1.0 indicate good convergence.
    Prints a warning to stdout if any pairwise correlation < REPLICA_CORR_WARNING.

    Parameters
    ----------
    fps_dict : dict — aligned system_name → pd.DataFrame
    systems  : dict
    plot_dir : str
    """
    print("\n  Plotting C: Replica consistency heatmaps...")

    n_systems = len(ligand_systems_ordered)
    ncols = 3
    nrows = int(np.ceil(n_systems / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 4, nrows * 3.5),
        constrained_layout=True
    )
    axes_flat = axes.flatten() if n_systems > 1 else [axes]

    for ax_idx, sname in enumerate(ligand_systems_ordered):
        if sname not in fps_dict:
            continue

        rep_freqs = compute_per_replica_frequencies(fps_dict[sname])
        # rep_freqs: rows = replicas, cols = features
        # Pearson correlation between replicas (transpose so replicas are columns)
        corr_matrix = rep_freqs.T.corr()

        ax = axes_flat[ax_idx]
        sns.heatmap(
            corr_matrix,
            ax=ax,
            annot=True, fmt=".3f",
            cmap="RdYlGn",
            vmin=0.5, vmax=1.0,
            linewidths=0.5,
            cbar=False,
            annot_kws={"size": 9},
        )
        ax.set_title(sname, fontsize=9, fontweight="bold",
                     color=systems[sname]["color"])
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=8)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=8, rotation=0)

        # Warn if any pairwise correlation is below threshold
        for i in range(len(corr_matrix)):
            for j in range(i + 1, len(corr_matrix)):
                val = corr_matrix.iloc[i, j]
                if val < replica_corr_warning:
                    print(f"  ⚠ WARNING: {sname} — replicas "
                          f"{corr_matrix.index[i]} vs {corr_matrix.columns[j]} "
                          f"correlaçã = {val:.3f} (abaixo {replica_corr_warning})")

    for ax in axes_flat[n_systems:]:
        ax.set_visible(False)

    fig.suptitle("Consistência de réplicas - Correlação de Pearson de vetores de frequência", fontsize=12)

    out_path = os.path.join(plot_dir, "plot_C_replica_consistency.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


def plot_D_pca_fingerprints(fps_dict, all_feat_cols, systems, pca_coord_dir, plot_dir):
    """
    Plot D — PCA of interaction fingerprints across all ligand systems.

    Each point = one trajectory frame. Color = system color.
    A convex hull is drawn around each system's frames to show its "territory".
    Variance explained is shown on axis labels.

    Also produces Plot D2: PCA loadings bar chart showing which interactions
    drive PC1 and PC2 — this is the key mechanistic read-out.

    The apo system is shown in a separate inset panel using Cα-based PCA
    coordinates (saved in Stage 1).

    Parameters
    ----------
    fps_dict      : dict — aligned system_name → pd.DataFrame
    all_feat_cols : list
    systems       : dict
    pca_coord_dir : str — directory with Cα PCA CSVs
    plot_dir      : str
    """
    print("\n  Plotting D: PCA of interaction fingerprints...")

    # Build pooled feature matrix (all systems, all replicas, all frames)
    frames_list  = []
    labels_list  = []

    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        df = fps_dict[sname]
        feat_cols = get_feature_columns(df)
        frames_list.append(df[feat_cols].values)
        labels_list.extend([sname] * len(df))

    X      = np.vstack(frames_list)   # shape: (total_frames, n_features)
    labels = np.array(labels_list)

    # Run PCA 
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    var_explained = pca.explained_variance_ratio_ * 100

    # Plot D1: PCA scatter with convex hulls
    fig, ax = plt.subplots(figsize=(10, 8))

    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        mask   = labels == sname
        pts    = X_pca[mask]
        color  = systems[sname]["color"]
        role   = systems[sname]["role"]

        # Scatter points (semi-transparent to show density)
        ax.scatter(
            pts[:, 0], pts[:, 1],
            c=color, alpha=0.25, s=8,
            label=f"{sname} ({role})", rasterized=True
        )

        # Convex hull around this system's frames (requires ≥ 3 points)
        if len(pts) >= 3:
            try:
                hull = ConvexHull(pts)
                hull_pts = np.append(hull.vertices, hull.vertices[0])
                ax.plot(
                    pts[hull_pts, 0], pts[hull_pts, 1],
                    color=color, linewidth=1.5, alpha=0.8
                )
                ax.fill(
                    pts[hull.vertices, 0], pts[hull.vertices, 1],
                    alpha=0.08, color=color
                )
            except Exception:
                pass  # ConvexHull fails if all points are collinear

    ax.set_xlabel(f"PC1 ({var_explained[0]:.1f}% variância)", fontsize=12)
    ax.set_ylabel(f"PC2 ({var_explained[1]:.1f}% variância)", fontsize=12)
    ax.set_title("PCA dos fingerprints de interação - todos os sistemas", fontsize=13)

    # Legend: one entry per system, colored
    legend_handles = [
        mpatches.Patch(
            color=systems[s]["color"],
            label=f"{s} ({systems[s]['role']})"
        )
        for s in ligand_systems_ordered if s in fps_dict
    ]
    ax.legend(handles=legend_handles, fontsize=9, loc="best",
              framealpha=0.8, title="Sistema")
    sns.despine(ax=ax)

    out_path = os.path.join(plot_dir, "plot_D1_pca_fingerprints.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")

    # Plot D2: PCA loadings — which interactions drive PC1 and PC2
    #    Loadings = contribution of each feature to each PC.
    #    High positive loading on PC1 → feature is enriched in systems on the positive PC1 side. This is the mechanistic read-out.
    loadings = pd.DataFrame(
        pca.components_.T,
        index=all_feat_cols,
        columns=["PC1", "PC2"]
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)

    for pc_idx, pc_name in enumerate(["PC1", "PC2"]):
        ax = axes[pc_idx]
        pc_load = loadings[pc_name].sort_values()

        # Show top N positive and top N negative loadings
        n_show = top_n_loadings // 2
        top_pos = pc_load.nlargest(n_show)
        top_neg = pc_load.nsmallest(n_show)
        to_plot = pd.concat([top_neg, top_pos]).sort_values()

        bar_colors = [
            interaction_colors.get(get_interaction_type(col), "#333333")
            for col in to_plot.index
        ]

        ax.barh(
            range(len(to_plot)), to_plot.values,
            color=bar_colors, edgecolor="white", linewidth=0.4
        )
        ax.set_yticks(range(len(to_plot)))
        ax.set_yticklabels(to_plot.index, fontsize=7)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(f"{pc_name} loading", fontsize=10)
        ax.set_title(
            f"{pc_name} ({var_explained[pc_idx]:.1f}% variance) — "
            f"Top {n_show} driving interactions",
            fontsize=10, fontweight="bold"
        )
        sns.despine(ax=ax)

    fig.suptitle("PCA Loadings — Interactions Driving System Separation",
                 fontsize=13, fontweight="bold")

    out_path = os.path.join(plot_dir, "plot_D2_pca_loadings.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")

    # Apo conformational PCA panel
    #    Load Cα coordinate CSVs for all systems (including apo) and run aseparate PCA on backbone coordinates to show conformational space.
    print("    Computing Cα conformational PCA (includes apo)...")

    ca_frames = []
    ca_labels = []

    for sname in all_systems_ordered:
        for rep_id in systems[sname]["replicas"]:
            csv_path = os.path.join(
                pca_coord_dir, f"{sname}_{rep_id}_ca_coords.csv"
            )
            if not os.path.exists(csv_path):
                print(f"    WARNING: Missing Cα CSV for {sname} {rep_id}")
                continue
            df_ca = pd.read_csv(csv_path)
            coord_cols = [c for c in df_ca.columns
                          if c not in {"system", "replica", "frame"}]
            ca_frames.append(df_ca[coord_cols].values)
            ca_labels.extend([sname] * len(df_ca))

    if ca_frames:
        X_ca     = np.vstack(ca_frames)
        ca_labels = np.array(ca_labels)

        # Center coordinates before PCA (no scaling — all in Å)
        X_ca_centered = X_ca - X_ca.mean(axis=0)
        pca_ca = PCA(n_components=2, random_state=42)
        X_ca_pca = pca_ca.fit_transform(X_ca_centered)
        var_ca = pca_ca.explained_variance_ratio_ * 100

        fig, ax = plt.subplots(figsize=(10, 8))

        for sname in all_systems_ordered:
            mask  = ca_labels == sname
            pts   = X_ca_pca[mask]
            color = systems[sname]["color"]
            role  = systems[sname]["role"]

            ax.scatter(pts[:, 0], pts[:, 1],
                       c=color, alpha=0.2, s=6,
                       label=f"{sname} ({role})", rasterized=True)

            if len(pts) >= 3:
                try:
                    hull = ConvexHull(pts)
                    hull_pts = np.append(hull.vertices, hull.vertices[0])
                    ax.plot(pts[hull_pts, 0], pts[hull_pts, 1],
                            color=color, linewidth=1.5, alpha=0.8)
                    ax.fill(pts[hull.vertices, 0], pts[hull.vertices, 1],
                            alpha=0.08, color=color)
                except Exception:
                    pass

        ax.set_xlabel(f"PC1 ({var_ca[0]:.1f}%)", fontsize=12)
        ax.set_ylabel(f"PC2 ({var_ca[1]:.1f}%)", fontsize=12)
        ax.set_title("PCA conformacional de Cα - todos os sistemas", fontsize=13)

        legend_handles = [
            mpatches.Patch(color=systems[s]["color"],
                           label=f"{s} ({systems[s]['role']})")
            for s in all_systems_ordered
        ]
        ax.legend(handles=legend_handles, fontsize=9, loc="best",
                  framealpha=0.8, title="Sistema")
        sns.despine(ax=ax)

        out_path = os.path.join(plot_dir, "plot_D3_ca_conformational_pca.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved: {out_path}")


def plot_E_interaction_type_breakdown(fps_dict, systems, plot_dir):
    """
    Plot E — Stacked bar chart of interaction type breakdown per system.

    Each bar = one system. Stacked segments = interaction types.
    Bar height = total mean frequency summed across all residues for that type.
    This shows the overall "interaction chemistry" of each ligand.

    X-axis tick labels are colored by system color.

    Parameters
    ----------
    fps_dict : dict — aligned system_name → pd.DataFrame
    systems  : dict
    plot_dir : str
    """
    print("\n  Plotting E: Interaction type breakdown (stacked bar)...")

    # Aggregate frequency by interaction type per system
    records = []
    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        mean_freq, _ = compute_system_frequency_stats(fps_dict[sname])

        # Group columns by interaction type and sum frequencies
        for col, freq in mean_freq.items():
            itype = get_interaction_type(col)
            records.append({"system": sname, "interaction_type": itype,
                             "frequency": freq})

    df_records = pd.DataFrame(records)
    pivot = df_records.groupby(["system", "interaction_type"])["frequency"].sum().unstack(
        fill_value=0
    )
    # Reorder rows to match LIGAND_SYSTEMS_ORDERED
    pivot = pivot.reindex(
        [s for s in ligand_systems_ordered if s in pivot.index]
    )

    # Plot 
    fig, ax = plt.subplots(figsize=(max(10, len(pivot) * 1.2), 6))

    bottom = np.zeros(len(pivot))
    x_pos  = np.arange(len(pivot))

    for itype in pivot.columns:
        color = interaction_colors.get(itype, "#333333")
        ax.bar(
            x_pos, pivot[itype].values,
            bottom=bottom,
            color=color, label=itype,
            edgecolor="white", linewidth=0.5,
            width=0.7,
        )
        bottom += pivot[itype].values

    ax.set_xticks(x_pos)
    ax.set_xticklabels(pivot.index, rotation=30, ha="right", fontsize=10)

    # Color x-axis tick labels by system color
    for tick, sname in zip(ax.get_xticklabels(), pivot.index):
        tick.set_color(systems[sname]["color"])
        tick.set_fontweight("bold")

    ax.set_ylabel("Frequência de interações", fontsize=11)
    ax.set_title("Tipos de interação por sistema", fontsize=13)
    ax.legend(title="Tipo de interação", bbox_to_anchor=(1.01, 1),
              loc="upper left", fontsize=9, title_fontsize=10)
    sns.despine(ax=ax)

    out_path = os.path.join(plot_dir, "plot_E_interaction_type_breakdown.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


def plot_F_differential(fps_dict, systems, control_systems, diff_dir, plot_dir):
    """
    Plot F — Differential interaction analysis: each test ligand vs. all controls.

    For each (test ligand, control) pair:
      - Computes Δfrequency = freq(test) − freq(control) per interaction feature
      - Runs Fisher's exact test on per-frame binary values (all replicas pooled)
      - Applies Benjamini-Hochberg FDR correction
      - Plots only features with |Δfreq| > DELTA_FREQ_THRESHOLD AND padj < FDR_THRESHOLD
      - Saves significant results to CSV

    One figure per test ligand, with one subplot per control system.

    Parameters
    ----------
    fps_dict        : dict — aligned system_name → pd.DataFrame
    systems         : dict
    control_systems : list — names of control systems to compare against
    diff_dir        : str  — directory for differential CSVs
    plot_dir        : str
    """
    print("\n  Plotting F: Differential interaction analysis...")

    test_systems = [s for s in ligand_systems_ordered
                    if systems[s]["role"] == "test"]

    for test_name in test_systems:
        if test_name not in fps_dict:
            continue

        df_test = fps_dict[test_name]
        feat_cols = get_feature_columns(df_test)

        # Per-frame binary values for the test system (all replicas concatenated)
        X_test = df_test[feat_cols].values   # shape: (n_frames_test, n_features)

        n_controls = len([c for c in control_systems if c in fps_dict])
        if n_controls == 0:
            continue

        fig, axes = plt.subplots(
            1, n_controls,
            figsize=(n_controls * 9, 7),
            constrained_layout=True
        )
        if n_controls == 1:
            axes = [axes]

        ax_idx = 0
        for ctrl_name in control_systems:
            if ctrl_name not in fps_dict:
                continue

            df_ctrl = fps_dict[ctrl_name]
            X_ctrl  = df_ctrl[feat_cols].values  # (n_frames_ctrl, n_features)

            # Compute Δfrequency
            mean_test = X_test.mean(axis=0)
            mean_ctrl = X_ctrl.mean(axis=0)
            delta     = mean_test - mean_ctrl   # positive = more in test

            # Fisher's exact test per feature
            # Contingency table for feature i:
            #   [[test_active, test_inactive],
            #    [ctrl_active, ctrl_inactive]]
            p_values = np.ones(len(feat_cols))
            n_test   = len(X_test)
            n_ctrl   = len(X_ctrl)

            for i in range(len(feat_cols)):
                a = int(X_test[:, i].sum())   # test active
                b = n_test - a                # test inactive
                c = int(X_ctrl[:, i].sum())   # ctrl active
                d = n_ctrl - c                # ctrl inactive

                # Skip if both groups have zero counts (no variation)
                if a + c == 0 or b + d == 0:
                    p_values[i] = 1.0
                    continue

                _, p = fisher_exact([[a, b], [c, d]], alternative="two-sided")
                p_values[i] = p

            # FDR correction (Benjamini-Hochberg)
            _, padj, _, _ = multipletests(p_values, method="fdr_bh")

            # Filter: |Δfreq| > threshold AND padj < FDR_THRESHOLD 
            sig_mask = (np.abs(delta) > delta_freq_threshold) & (padj < fdr_threshold)
            sig_features = np.array(feat_cols)[sig_mask]
            sig_delta    = delta[sig_mask]
            sig_padj     = padj[sig_mask]

            # Sort by Δfrequency for the plot
            sort_idx     = np.argsort(sig_delta)
            sig_features = sig_features[sort_idx]
            sig_delta    = sig_delta[sort_idx]
            sig_padj     = sig_padj[sort_idx]

            # Save significant results to CSV
            df_sig = pd.DataFrame({
                "feature":        sig_features,
                "delta_freq":     sig_delta,
                "padj":           sig_padj,
                "mean_freq_test": mean_test[sig_mask][sort_idx],
                "mean_freq_ctrl": mean_ctrl[sig_mask][sort_idx],
            })
            csv_path = os.path.join(
                diff_dir, f"{test_name}_vs_{ctrl_name}_significant.csv"
            )
            df_sig.to_csv(csv_path, index=False)

            # Plot diverging bar chart
            ax = axes[ax_idx]

            if len(sig_features) == 0:
                ax.text(0.5, 0.5,
                        f"No significant differences\n(|Δfreq| > {delta_freq_threshold}"
                        f" & padj < {fdr_threshold})",
                        ha="center", va="center", transform=ax.transAxes,
                        fontsize=10, color="grey")
            else:
                bar_colors = [
                    interaction_colors.get(get_interaction_type(col), "#333333")
                    for col in sig_features
                ]
                ax.barh(
                    range(len(sig_features)), sig_delta,
                    color=bar_colors, edgecolor="white", linewidth=0.4
                )
                ax.set_yticks(range(len(sig_features)))
                ax.set_yticklabels(sig_features, fontsize=7)

                # Annotate bars with padj value
                for i, (dval, pval) in enumerate(zip(sig_delta, sig_padj)):
                    x_pos_ann = dval + (0.01 if dval >= 0 else -0.01)
                    ha = "left" if dval >= 0 else "right"
                    ax.text(x_pos_ann, i, f"p={pval:.3f}",
                            va="center", ha=ha, fontsize=6, color="black")

            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Δ frequência (teste − controle)", fontsize=9)
            ax.set_title(f"{test_name} vs. {ctrl_name}\n"
                f"(+) enriquecido em {test_name}   (−) enriquecido em {ctrl_name}",
                fontsize=9)
            sns.despine(ax=ax)
            ax_idx += 1

        fig.suptitle(
            f"Interações diferenciais — {test_name} vs. Controles\n"
            f"Limite: |Δfreq| > {delta_freq_threshold}, FDR < {fdr_threshold}",
            fontsize=12,
            color=systems[test_name]["color"]
        )

        out_path = os.path.join(plot_dir, f"plot_F_differential_{test_name}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved: {out_path}")


def plot_G_lipid_interactions(fps_dict, systems, plot_dir):
    """
    Plot G — Lipid–ligand interaction frequency summary.

    For each system, shows the top lipid–ligand interactions (LIP_ columns)
    as a bar chart with mean ± SD across replicas.
    Only systems where at least one lipid interaction has mean frequency
    above FREQ_THRESHOLD are shown.

    Produces both individual per-system PNGs and one combined grid figure.

    Parameters
    ----------
    fps_dict : dict — aligned system_name → pd.DataFrame
    systems  : dict
    plot_dir : str
    """
    print("\n  Plotting G: Lipid interaction frequency...")

    # Identify systems with meaningful lipid contacts
    active_systems = []
    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        mean_freq, _ = compute_system_frequency_stats(fps_dict[sname])
        lipid_freq   = mean_freq[[c for c in mean_freq.index
                                  if c.startswith("LIP_")]]
        if lipid_freq.max() >= freq_threshold:
            active_systems.append(sname)

    if not active_systems:
        print("    No systems have lipid interactions above threshold. Skipping Plot G.")
        return

    n_systems = len(active_systems)
    ncols = min(3, n_systems)
    nrows = int(np.ceil(n_systems / ncols))
    fig_grid, axes_grid = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 7, nrows * 5),
        constrained_layout=True
    )
    axes_flat = axes_grid.flatten() if n_systems > 1 else [axes_grid]

    for ax_idx, sname in enumerate(active_systems):
        mean_freq, std_freq = compute_system_frequency_stats(fps_dict[sname])

        # Filter to lipid columns above threshold
        lipid_cols  = [c for c in mean_freq.index if c.startswith("LIP_")]
        lipid_freq  = mean_freq[lipid_cols]
        lipid_std   = std_freq[lipid_cols]
        active_lip  = lipid_freq[lipid_freq >= freq_threshold].nlargest(top_n_interactions)
        active_std  = lipid_std[active_lip.index]

        bar_colors = [
            interaction_colors.get(get_interaction_type(col), "#333333")
            for col in active_lip.index
        ]

        # Individual figure
        fig_ind, ax_ind = plt.subplots(figsize=(9, 5))
        ax_ind.barh(
            range(len(active_lip)), active_lip.values[::-1],
            xerr=active_std.values[::-1],
            color=bar_colors[::-1],
            edgecolor="white", linewidth=0.5,
            error_kw={"elinewidth": 1.2, "capsize": 3, "ecolor": "black"},
        )
        ax_ind.set_yticks(range(len(active_lip)))
        ax_ind.set_yticklabels(active_lip.index[::-1], fontsize=8)
        ax_ind.set_xlabel("Frequência média de interação lipídica ± SD", fontsize=10)
        ax_ind.set_title(f"Interações lipídio-ligante — {sname}",
            fontsize=12, color=systems[sname]["color"])
        ax_ind.set_xlim(0, 1.05)
        sns.despine(ax=ax_ind)

        ind_path = os.path.join(plot_dir, f"plot_G_lipid_interactions_{sname}.png")
        fig_ind.savefig(ind_path, dpi=150, bbox_inches="tight")
        plt.close(fig_ind)

        # Grid subplot
        ax = axes_flat[ax_idx]
        ax.barh(
            range(len(active_lip)), active_lip.values[::-1],
            xerr=active_std.values[::-1],
            color=bar_colors[::-1],
            edgecolor="white", linewidth=0.3,
            error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "black"},
        )
        ax.set_yticks(range(len(active_lip)))
        ax.set_yticklabels(active_lip.index[::-1], fontsize=6)
        ax.set_xlabel("Frequência ± SD", fontsize=8)
        ax.set_title(sname, fontsize=9, color=systems[sname]["color"])
        ax.set_xlim(0, 1.05)
        sns.despine(ax=ax)

    for ax in axes_flat[n_systems:]:
        ax.set_visible(False)

    fig_grid.suptitle("Frequência de interações lipídio-ligante", fontsize=13)

    grid_path = os.path.join(plot_dir, "plot_G_lipid_interactions_all.png")
    fig_grid.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig_grid)
    print(f"    Saved grid: {grid_path}")




##############
# Run the script
##############
#%% 
# Run for all replicas

# Compute fingerprints 

# Reads trajectories, computes ProLIF fingerprints, saves CSVs.

# After the first run, fingerprint CSVs are saved to disk and you can skip this cell on subsequent runs (go straight to the next cell).


print("\n" + "=" * 60)
print("  Computing fingerprints (reading trajectories)...")
print("=" * 60)

for sname, sinfo in systems.items():

    # Apo system: no ligand → skip fingerprint, compute Cα PCA only
    if sinfo["role"] == "apo":
        print(f"\n  Skipping fingerprint for apo system (no ligand).")
        compute_ca_pca_coords(sname, sinfo)
        continue

    # Ligand systems: compute fingerprint + Cα PCA
    run_system_fingerprints(sname, sinfo)
    compute_ca_pca_coords(sname, sinfo)

print("\n" + "=" * 60)
print("  Fingerprint computation complete.")
print(f"  Fingerprint CSVs saved to: {fp_dir}")
print(f"  Cα coordinate CSVs saved to: {pca_coord_dir}")
print("  You can now run Cell 8 onwards without re-reading trajectories.")
print("=" * 60)



# Load fingerprint CSVs and align columns

# Loads saved fingerprint CSVs for all systems and aligns feature columns.


print("\n" + "=" * 60)
print("  Loading fingerprint CSVs...")
print("=" * 60)

fps_dict_raw = load_all_fingerprints()

if not fps_dict_raw:
    raise RuntimeError(
        "No fingerprint CSVs found. Run Cell 7 first to compute fingerprints."
    )

# Align all systems to a common feature column set.
# This fills missing interaction columns with 0 so all DataFrames have
# the same shape — required for PCA and heatmap comparisons.
print("\nAligning feature columns across systems...")
fps_dict, all_feat_cols = align_columns(fps_dict_raw)
print(f"  Total interaction features (union): {len(all_feat_cols)}")
print("  Ready to plot. Run any plotting cell below.")


#%% Plot the Graphs

# Plot A — Interaction frequency heatmap
#    Three variants: all residues, cavity-only, cavity + lipid block.
plot_A_heatmap(fps_dict, all_feat_cols, systems, plot_dir)

# Plot B — Top interactions bar chart (per system + grid)
plot_B_top_interactions(fps_dict, systems, plot_dir)

# Plot C — Replica consistency heatmap
plot_C_replica_consistency(fps_dict, systems, plot_dir)

# Plot D — PCA of fingerprints + loadings + Cα conformational PCA
plot_D_pca_fingerprints(fps_dict, all_feat_cols, systems, pca_coord_dir, plot_dir)

# Plot E — Interaction type breakdown (stacked bar)
plot_E_interaction_type_breakdown(fps_dict, systems, plot_dir)

# Plot F — Differential analysis (test ligands vs. controls)
plot_F_differential(fps_dict, systems, control_systems, diff_dir, plot_dir)

# Plot G — Lipid–ligand interaction summary
plot_G_lipid_interactions(fps_dict, systems, plot_dir)


# Done
print("Done")
print("\n" + "=" * 60)
print("  All plots complete.")
print(f"  Plots:              {plot_dir}")
print(f"  Differential CSVs:  {diff_dir}")
print("=" * 60)
print(f"Outputs saved at {out_dir} in ")

