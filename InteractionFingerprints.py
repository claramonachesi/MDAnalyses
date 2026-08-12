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

V2 IMPROVEMENTS:
  - Replica-consistency filter: interactions must appear in ≥2 of 3 replicas
    at ≥5% frequency in at least one system
  - Non-hydrophobic plot variants (_noHydro) for all plots A-G
  - Improved PCA: D0 (archival), D1 (filtered frames), D2 (per-replica freq),
    D3 (comparison panel), each with its own loadings chart
  - Improved differential: F1 (effect-size only), F2 (concordance + permutation)
  - Differential F2 requires interaction to pass replica filter in BOTH systems

Dependencies:
  MDAnalysis >= 2.4, prolif >= 2.0, rdkit, numpy, pandas,
  scipy, scikit-learn, statsmodels, seaborn, matplotlib
"""


##############
# Define all
##############
print("############################################################")
print("###ProLIF Protein-Ligand Interaction Fingerprint Analysis###")
print("############################################################")

#%%
# Imports

import os
import sys
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Patch
from matplotlib.animation import FuncAnimation, PillowWriter
import seaborn as sns
from scipy.spatial import ConvexHull
from scipy.stats import fisher_exact
from itertools import combinations
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests
import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance
from MDAnalysis.topology.guessers import guess_types
from MDAnalysis.analysis.base import AnalysisFromFunction
from MDAnalysis.transformations import fit_rot_trans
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

    # MCM8 - Test Ligand 3
    "MCM8": {
        "psf": "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/system_mcm8_wi.psf",
        "replicas": {
            "Rep. 1": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep1_1.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep1_2.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep1_3.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep1_4.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep1_5.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep1_6.dcd",],

            "Rep. 2": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep2_1.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep2_2.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep2_3.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep2_4.dcd",],

            "Rep. 3": ["/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep3_1.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep3_2.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep3_3.dcd",
                       "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm8_system/production_analyses/prod_mcm8_rep3_4.dcd",],
        },
        "color": "#a1ff0a",   
        "role": "test",
        "ligand_sel": "resname UNK",
    },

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
        "psf": "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/mcm16_system/production_analyses/system_mcm16_wi.psf",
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
water_sel = "resname TIP3"

# Cavity residues
# List of residue numbers (integers) that define the binding cavity.
# Used in Stage 2 to filter heatmap columns to cavity-only views.
cavity_residues = [16, 17, 126, 130, 133, 134, 150, 153, 154, 157, 207, 210, 211, 214, 215, 218, 219, 249, 252, 253, 255, 256, 257, 259, 260, 262, 310, 311, 314, 315, 318]

# Handle simulation time correctly
timestep_fs = 2       # integration timestep in femtoseconds
dcdfreq     = 5000    # frames saved every N steps
frame_dt_ns = timestep_fs * dcdfreq / 1e6   # 0.01 ns per frame
frame_dt_ps = frame_dt_ns * 1000.0          # 10 ps per frame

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
    "HBDonor":      "#214FA3",
    "HBAcceptor":   "#0AC0D8",
    "Hydrophobic":  "#D65F5F",
    "PiStacking":   "#B47CC7",
    "PiCation":     "#C4AD66",
    "CationPi":     "#77BEDB",
    "Anionic":      "#F0A500",   # was Ionic
    "Cationic":     "#E05C00",   # new — give it a distinct color
    "MetalDonor":   "#8B4513",   # was MetalCoordination
    "MetalAcceptor":"#A15E3F",   # new — slightly lighter brown
    # "VdWContact":   "#A9A9A9",
    # "WaterBridge":  "#00CED1",
    "Lipid_HBDonor":"#196D14",
    "Lipid_HBAcceptor":"#6ACC65",
    "Lipid_Hydrophobic": "#585858",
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
# Time range for analysis (ns) -- Set to 0 to analyse the full trajectory, or e.g. 100 to skip the first 100 ns
start_time_ns = 100   # skip equilibration; use 0 for full trajectory
# Build time-range suffix for output filenames
if start_time_ns > 0:
    # Determine end time from the data (will be applied after loading)
    time_suffix = f"_{int(start_time_ns)}-400ns"   # adjust 400 if your simulations differ
else:
    time_suffix = ""

# V2 — Replica-consistency filter threshold
# An interaction must appear in at least this many replicas at >= freq_threshold
# in at least one system to be kept.
replica_consistency_min = 2

# V2 — Concordance threshold for differential analysis (Plot F2)
# Fraction of (test_rep, ctrl_rep) pairwise comparisons that must agree on direction.
# 0.75 = at least 9 of 12 pairs agree.
concordance_threshold = 0.75


# ── Execution toggles ──────────────────────────────────────────
# Set to True/False to control which stage runs.
# If fingerprint CSVs already exist from a previous run, set run_stage_1 = False
# and go straight to Stage 2 (plotting).
run_stage_1 = True  # Read trajectories, compute fingerprints, save CSVs
run_stage_2 = True  # Load CSVs, produce all plots

# Seaborn
sns.set_context("paper")
sns.set_style("whitegrid", {"grid.color": "#F0F0F0"})

# Output subdirectories
fp_dir        = os.path.join(out_dir, "data/fingerprints")   # Stage 1 CSVs
pca_coord_dir = os.path.join(out_dir, "data/pca_coords")     # Cα PCA CSVs
diff_dir      = os.path.join(out_dir, "data/differential")   # differential CSVs
plot_dir      = os.path.join(out_dir, "PCA_3D_300ns/plots")          # all PNG figures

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

# Analysis functions — fingerprint computation (Stage 1, unchanged)
#   These functions read trajectories and compute fingerprints.

# ──────────────────────────────────────────────────────────────
# STAGE 1 FUNCTIONS — Compute fingerprints from trajectories
# ──────────────────────────────────────────────────────────────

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
        df_prot.columns = [re.sub(r'\.\d+', '', "_".join(str(x) for x in col).strip("_")) for col in df_prot.columns]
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


def compute_ca_pca_coords(system_name, system_info, ref_u=None, align_sel="protein and name CA"):
    """
    Compute Cα coordinate PCA for one system (all replicas concatenated).

    This is used to include the apo system in the conformational PCA (Plot D).
    The raw Cα coordinates (not PCA-projected) are saved; projection happens
    in Stage 2 after pooling all systems so the PCA space is shared.

    For each replica:
      - Extracts Cα XYZ coordinates per frame → flattened vector
      - Saves to CSV: {pca_coord_dir}/{system_name}_{rep_id}_ca_coords.csv
    
    If ref_u is provided, on-the-fly RMSD alignment is applied to remove
    global rotation/translation before extracting Cα coordinates.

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

        if ref_u is not None:
            u = apply_alignment_transform(u, ref_u, align_sel)
            print(f"    On-the-fly RMSD alignment applied (sel: {align_sel})")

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
    """
    feat_cols = get_feature_columns(df)
    rep_freqs = (
        df.groupby("replica")[feat_cols]
        .mean()
    )
    return rep_freqs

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
    """
    rep_freqs = compute_per_replica_frequencies(df)
    mean_freq = rep_freqs.mean(axis=0)
    std_freq  = rep_freqs.std(axis=0, ddof=1)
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


# ──────────────────────────────────────────────────────────────
# V2 NEW HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────

def filter_by_replica_consistency(fps_dict, min_replicas=2, min_freq=None):
    """
    Filter feature columns to only those where the interaction is present
    in >= min_replicas replicas at >= min_freq frequency in at least one system.

    This removes interactions that appear in only 1 replica of a system
    (one-off replica noise) while preserving system-specific contacts that
    are reproducible across replicas.

    Parameters
    ----------
    fps_dict     : dict — system_name → pd.DataFrame (aligned, with metadata)
    min_replicas : int  — minimum number of replicas that must have freq >= min_freq
    min_freq     : float — minimum frequency threshold (defaults to freq_threshold)

    Returns
    -------
    filtered_fps_dict : dict — system_name → pd.DataFrame (with inconsistent columns zeroed)
    filtered_feat_cols : list — sorted list of consistent feature column names
    removed_cols : list — columns that were removed
    """
    if min_freq is None:
        min_freq = freq_threshold

    # For each system, compute per-replica frequencies
    # and check which columns pass the consistency filter
    system_consistent = {}  # sname -> set of consistent columns

    for sname, df in fps_dict.items():
        rep_freqs = compute_per_replica_frequencies(df)
        consistent_cols = set()
        for col in rep_freqs.columns:
            n_replicas_above = (rep_freqs[col] >= min_freq).sum()
            if n_replicas_above >= min_replicas:
                consistent_cols.add(col)
        system_consistent[sname] = consistent_cols

    # A column is kept globally if it passes in at least one system
    all_feat_cols = get_feature_columns(list(fps_dict.values())[0])
    kept_cols = set()
    for col in all_feat_cols:
        for sname in fps_dict:
            if col in system_consistent[sname]:
                kept_cols.add(col)
                break

    removed_cols = sorted(set(all_feat_cols) - kept_cols)
    kept_cols = sorted(kept_cols)

    # Build filtered fps_dict: zero out removed columns
    meta_cols = ["system", "replica", "frame", "time_ns"]
    filtered_fps = {}
    for sname, df in fps_dict.items():
        feat_df = df[get_feature_columns(df)].reindex(
            columns=kept_cols, fill_value=0
        )
        meta_df = df[meta_cols].reset_index(drop=True)
        filtered_fps[sname] = pd.concat(
            [meta_df, feat_df.reset_index(drop=True)], axis=1
        )

    print(f"  Replica-consistency filter: {len(all_feat_cols)} → {len(kept_cols)} features "
          f"({len(removed_cols)} removed)")
    if removed_cols:
        print(f"  Removed columns: {removed_cols[:20]}{'...' if len(removed_cols) > 20 else ''}")

    return filtered_fps, kept_cols, removed_cols

def filter_non_hydrophobic(feat_cols):
    """
    Filter feature columns to exclude all Hydrophobic interactions.
    Removes both protein *_Hydrophobic and lipid LIP_*_Hydrophobic columns.

    Parameters
    ----------
    feat_cols : list — feature column names

    Returns
    -------
    list — columns that are NOT Hydrophobic
    """
    return [c for c in feat_cols
            if not c.endswith("_Hydrophobic")]

def filter_rare_features(fps_dict, feat_cols, min_freq=None):
    """
    Remove features that are active in < min_freq fraction of frames
    across ALL systems combined. Used for PCA filtering.

    Parameters
    ----------
    fps_dict  : dict — system_name → pd.DataFrame
    feat_cols : list — feature column names
    min_freq  : float — minimum frequency across all systems (defaults to freq_threshold)

    Returns
    -------
    list — filtered feature column names
    """
    if min_freq is None:
        min_freq = freq_threshold

    # Compute overall frequency across all systems
    total_active = np.zeros(len(feat_cols))
    total_frames = 0
    for sname in fps_dict:
        df = fps_dict[sname]
        feat_data = df[feat_cols].fillna(0).values
        total_active += feat_data.sum(axis=0)
        total_frames += len(df)

    overall_freq = total_active / total_frames
    kept = [feat_cols[i] for i in range(len(feat_cols)) if overall_freq[i] >= min_freq]

    removed = len(feat_cols) - len(kept)
    print(f"  Rare-feature filter (<{min_freq} across all systems): "
          f"{len(feat_cols)} → {len(kept)} features ({removed} removed)")

    return kept

def remove_all_zero_frames(fps_dict, feat_cols):
    """
    Remove frames where every feature is zero (ligand has no detected interactions).

    Parameters
    ----------
    fps_dict  : dict — system_name → pd.DataFrame
    feat_cols : list — feature column names

    Returns
    -------
    dict — system_name → pd.DataFrame (with all-zero frames removed)
    """
    filtered = {}
    total_removed = 0
    for sname, df in fps_dict.items():
        feat_data = df[feat_cols].fillna(0).values
        non_zero_mask = feat_data.sum(axis=1) > 0
        n_removed = (~non_zero_mask).sum()
        total_removed += n_removed
        filtered[sname] = df[non_zero_mask].reset_index(drop=True)

    print(f"  All-zero frame removal: {total_removed} frames removed across all systems")
    return filtered

def compute_concordance(test_freqs, ctrl_freqs):
    """
    Compute directional concordance between test and control replica frequencies.

    Concordance = fraction of (test_rep, ctrl_rep) pairs where
    test frequency > control frequency.

    Range: 0.0 (all ctrl > test) to 1.0 (all test > ctrl).
    0.5 = no consistent direction.

    Parameters
    ----------
    test_freqs : array-like — per-replica frequencies for test system (3 values)
    ctrl_freqs : array-like — per-replica frequencies for control system (3 values)

    Returns
    -------
    float — concordance score (0–1)
    """
    test_vals = np.array(test_freqs)
    ctrl_vals = np.array(ctrl_freqs)
    n_agree = 0
    n_total = 0
    for tv in test_vals:
        for cv in ctrl_vals:
            n_total += 1
            if tv > cv:
                n_agree += 1
    return n_agree / n_total if n_total > 0 else 0.5

def permutation_test_delta(test_freqs, ctrl_freqs):
    """
    Exact permutation test for difference in mean frequency between two groups.

    Pools all 6 replica frequencies (3 test + 3 control), enumerates all
    C(6,3) = 20 possible assignments of 3 to "test" and 3 to "control",
    and computes the p-value as the fraction of permutations where
    |permuted delta| >= |observed delta|.

    With 3 vs 3 replicas, the minimum possible p-value is 1/20 = 0.05.

    Parameters
    ----------
    test_freqs : array-like — per-replica frequencies for test system (3 values)
    ctrl_freqs : array-like — per-replica frequencies for control system (3 values)

    Returns
    -------
    float — permutation p-value (two-sided)
    """
    pooled = list(test_freqs) + list(ctrl_freqs)
    observed_delta = np.mean(test_freqs) - np.mean(ctrl_freqs)
    observed_abs = abs(observed_delta)

    n_extreme = 0
    n_total = 0
    # Enumerate all C(6,3) = 20 ways to pick 3 items as "test"
    for combo in combinations(range(len(pooled)), 3):
        perm_test = [pooled[i] for i in combo]
        perm_ctrl = [pooled[i] for i in range(len(pooled)) if i not in combo]
        perm_delta = np.mean(perm_test) - np.mean(perm_ctrl)
        if abs(perm_delta) >= observed_abs:
            n_extreme += 1
        n_total += 1

    return n_extreme / n_total if n_total > 0 else 1.0


#%%
# Define Plotting functions

# ──────────────────────────────────────────────────────────────
# Plot A — Interaction frequency heatmap (with optional feat_cols_subset)
# ──────────────────────────────────────────────────────────────

def plot_A_heatmap(fps_dict, all_feat_cols, systems, plot_dir, feat_cols_subset=None, suffix=""):
    """
    Plot A — Interaction frequency heatmap across all systems.

    Produces three variants:
      A1: All interactions (full protein scan)
      A2: Cavity-only interactions
      A3: Cavity-only with lipid interactions shown as a separate column block

    Parameters
    ----------
    fps_dict        : dict — aligned system_name → pd.DataFrame
    all_feat_cols   : list — all feature column names
    systems         : dict — systems configuration dict
    plot_dir        : str  — output directory for plots
    feat_cols_subset: list or None — if provided, use only these feature columns
    suffix          : str  — suffix for output filenames (e.g., "_noHydro")
    """
    label = f" (non-hydrophobic)" if "noHydro" in suffix else ""
    print(f"\n  Plotting A: Interaction frequency heatmap{label}...")

    # Use subset if provided
    feat_cols = feat_cols_subset if feat_cols_subset is not None else all_feat_cols

    # Build frequency matrix: rows = systems, cols = features
    freq_matrix = {}
    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        mean_freq, _ = compute_system_frequency_stats(fps_dict[sname])
        freq_matrix[sname] = mean_freq

    freq_df = pd.DataFrame(freq_matrix, index=feat_cols).T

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

        # Remove zero-variance columns (constant across all systems)
        # — these produce NaN distances and crash scipy.cluster.hierarchy
        col_var = data.var(axis=0)
        variable_cols = col_var[col_var > 0].index.tolist()
        if not variable_cols:
            print(f"    Skipping {filename}: all features have zero variance.")
            return
        if len(variable_cols) < data.shape[1]:
            n_removed = data.shape[1] - len(variable_cols)
            data = data[variable_cols]
            print(f"    Removed {n_removed} zero-variance column(s) from {filename}")

        # Need at least 2 columns for column clustering
        do_col_cluster = data.shape[1] >= 2

        fig_width  = max(14, min(data.shape[1] * 0.35, 60))
        fig_height = max(5,  data.shape[0] * 0.7 + 2)

        g = sns.clustermap(
            data,
            figsize=(fig_width, fig_height),
            cmap="YlOrRd",
            vmin=0, vmax=1,
            row_cluster=False,
            col_cluster=do_col_cluster,
            row_colors=row_colors,
            linewidths=0.3,
            linecolor="white",
            xticklabels=True,
            yticklabels=True,
            cbar_kws={"label": "Frequência de interação", "shrink": 0.5},
        )

        ax = g.ax_heatmap
        row_order = g.dendrogram_row.reordered_ind if g.dendrogram_row else list(range(data.shape[0]))
        col_order = g.dendrogram_col.reordered_ind if g.dendrogram_col else list(range(data.shape[1]))
        for i, row_label in enumerate(row_order):
            for j, col_idx in enumerate(col_order):
                val = data.iloc[row_label, col_idx]
                if val > 0.30:
                    ax.text(j + 0.5, i + 0.5, f"{val:.2f}",
                            ha="center", va="center",
                            fontsize=6, color="black")

        for tick_label in ax.get_yticklabels():
            sname = tick_label.get_text()
            if sname in systems:
                tick_label.set_color(systems[sname]["color"])
                tick_label.set_fontweight("bold")

        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Tipo de interação de cada resíduo", fontsize=10)
        plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)

        out_path = os.path.join(plot_dir, filename)
        g.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"    Saved: {out_path}")

    # A1: All interactions
    _draw_heatmap(freq_df, f"Frequência de interação - todos os resíduos{label}",
                  f"plot_A1_heatmap_all{suffix}.png", row_colors)

    # A2: Cavity-only
    cavity_cols = filter_cavity_columns(list(freq_df.columns), cavity_residues)
    cavity_cols = [c for c in cavity_cols if not c.startswith("LIP_")]
    _draw_heatmap(freq_df[cavity_cols] if cavity_cols else freq_df,
                  f"Frequência de interação - resíduos da cavidade{label}",
                  f"plot_A2_heatmap_cavity{suffix}.png", row_colors)

    # A3: Cavity + lipid block
    lipid_cols  = [c for c in freq_df.columns if c.startswith("LIP_")]
    combined_cols = cavity_cols + lipid_cols
    _draw_heatmap(freq_df[combined_cols] if combined_cols else freq_df,
                  f"Frequência de interação - resíduos da cavidade + contatos lipídicos{label}",
                  f"plot_A3_heatmap_cavity_lipid{suffix}.png", row_colors)


# ──────────────────────────────────────────────────────────────
# Plot B — Top interactions bar chart (with optional feat_cols_subset)
# ──────────────────────────────────────────────────────────────

def plot_B_top_interactions(fps_dict, systems, plot_dir, feat_cols_subset=None, suffix=""):
    """
    Plot B — Top N interactions bar chart, one subplot per system.
    """
    label = f" (non-hydrophobic)" if "noHydro" in suffix else ""
    print(f"\n  Plotting B: Top interactions bar charts{label}...")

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

        # Apply subset filter if provided
        if feat_cols_subset is not None:
            mean_freq = mean_freq.reindex(
                [c for c in feat_cols_subset if c in mean_freq.index]
            ).dropna()
            std_freq = std_freq.reindex(mean_freq.index).fillna(0)

        active = mean_freq[mean_freq >= freq_threshold]
        top    = active.nlargest(top_n_interactions)
        top_std = std_freq[top.index]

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
            f"Top {top_n_interactions} interações{label} — {sname}",
            fontsize=12, fontweight="bold",
            color=systems[sname]["color"]
        )
        ax_ind.set_xlim(0, 1.05)
        ax_ind.axvline(0.5, color="grey", linestyle="--", linewidth=0.8,
                       alpha=0.5, label="Frequência 50%")
        ax_ind.legend(fontsize=8)
        sns.despine(ax=ax_ind)

        ind_path = os.path.join(plot_dir, f"plot_B_top_interactions_{sname}{suffix}.png")
        fig_ind.savefig(ind_path, dpi=300, bbox_inches="tight")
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
        ax.set_xlabel("Frequência ± SD", fontsize=8)
        ax.set_title(sname, fontsize=9, color=systems[sname]["color"])
        ax.set_xlim(0, 1.05)
        sns.despine(ax=ax)

    for ax in axes_flat[n_systems:]:
        ax.set_visible(False)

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
    fig_grid.suptitle(f"Top interações por sistema{label}", fontsize=14, y=1.01)

    grid_path = os.path.join(plot_dir, f"plot_B_top_interactions_all_systems{suffix}.png")
    fig_grid.savefig(grid_path, dpi=300, bbox_inches="tight")
    plt.close(fig_grid)
    print(f"    Saved grid: {grid_path}")


# ──────────────────────────────────────────────────────────────
# Plot C — Replica consistency (with optional feat_cols_subset)
# ──────────────────────────────────────────────────────────────

def plot_C_replica_consistency(fps_dict, systems, plot_dir, feat_cols_subset=None, suffix=""):
    """
    Plot C — Replica consistency heatmap (3×3 Pearson correlation matrix).
    """
    label = f" (non-hydrophobic)" if "noHydro" in suffix else ""
    print(f"\n  Plotting C: Replica consistency heatmaps{label}...")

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

        df = fps_dict[sname]
        if feat_cols_subset is not None:
            # Filter to subset columns for frequency computation
            feat_cols = [c for c in feat_cols_subset if c in get_feature_columns(df)]
            meta_cols_df = df[["system", "replica", "frame", "time_ns"]]
            feat_df = df[feat_cols]
            df_sub = pd.concat([meta_cols_df.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)
            rep_freqs = compute_per_replica_frequencies(df_sub)
        else:
            rep_freqs = compute_per_replica_frequencies(df)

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

        for i in range(len(corr_matrix)):
            for j in range(i + 1, len(corr_matrix)):
                val = corr_matrix.iloc[i, j]
                if val < replica_corr_warning:
                    print(f"  ⚠ WARNING: {sname} — replicas "
                          f"{corr_matrix.index[i]} vs {corr_matrix.columns[j]} "
                          f"correlação = {val:.3f} (abaixo {replica_corr_warning})")

    for ax in axes_flat[n_systems:]:
        ax.set_visible(False)

    fig.suptitle(f"Consistência de réplicas - Correlação de Pearson{label}", fontsize=12)

    out_path = os.path.join(plot_dir, f"plot_C_replica_consistency{suffix}.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ──────────────────────────────────────────────────────────────
# Plot D0 — Archival PCA (original, unchanged)
# ──────────────────────────────────────────────────────────────

def plot_D0_pca_archival(fps_dict, all_feat_cols, systems, plot_dir, suffix=""):
    """
    Plot D0 — Archival PCA of interaction fingerprints (original method).

    Per-frame binary data, all features, no filtering.
    Preserved for comparison with improved PCA variants.
    """
    print("\n  Plotting D0: Archival PCA (original, unfiltered)...")

    label = f" (non-hydrophobic)" if "noHydro" in suffix else ""

    frames_list  = []
    labels_list  = []

    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        df = fps_dict[sname]
        feat_cols = get_feature_columns(df)
        frames_list.append(df[feat_cols].values)
        labels_list.extend([sname] * len(df))

    X      = np.vstack(frames_list)
    X      = np.nan_to_num(X, nan=0.0)
    labels = np.array(labels_list)

    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(X)
    var_explained = pca.explained_variance_ratio_ * 100

    # Scatter plot
    fig = plt.figure(figsize=(15, 8))
    ax = fig.add_subplot(111, projection='3d')
    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        mask   = labels == sname
        pts    = X_pca[mask]
        color  = systems[sname]["color"]
        role   = systems[sname]["role"]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=color, alpha=0.25, s=8,
                   label=f"{sname} ({role})", rasterized=True)
        if len(pts) >= 4:   # needs ≥4 points in 3D
            try:
                hull = ConvexHull(pts)
                # Draw each triangular face as a semi-transparent surface
                for simplex in hull.simplices:
                    triangle = pts[simplex]
                    ax.plot_trisurf(triangle[:, 0], triangle[:, 1], triangle[:, 2],
                                    color=color, alpha=0.06, edgecolor=color,
                                    linewidth=0.3)
            except Exception:
                pass
    
    sns.set_context("paper")
    ax.set_xlabel(f"PC1 ({var_explained[0]:.1f}% variância)", fontsize=12)
    ax.set_ylabel(f"PC2 ({var_explained[1]:.1f}% variância)", fontsize=12)
    ax.set_zlabel(f"PC3 ({var_explained[2]:.1f}% variância)", fontsize=12)
    ax.set_title(f"PCA dos fingerprints — Arquivo (sem filtro) {label}", fontsize=13)
    legend_handles = [
        mpatches.Patch(color=systems[s]["color"], label=f"{s} ({systems[s]['role']})")
        for s in ligand_systems_ordered if s in fps_dict
    ]
    ax.legend(handles=legend_handles, fontsize=9, loc="upper left", bbox_to_anchor=(1.05, 0.85), framealpha=0.8, title="Sistema")
    fig.subplots_adjust(right=0.80)
    sns.despine(ax=ax)

    # Save static PNG
    out_path = os.path.join(plot_dir, f"plot_D0_pca_archival_{suffix}.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")

    # Save rotating GIF
    def _rotate(angle):
        ax.view_init(elev=25, azim=angle)

    anim = FuncAnimation(fig, _rotate, frames=range(0, 360, 3), interval=500, blit=False)
    gif_path = out_path.replace(".png", ".gif")
    anim.save(gif_path, writer=PillowWriter(fps=20))
    
    plt.close(fig)
    print(f"    Saved GIF: {gif_path}")
    print(f"    Saved: {out_path}")

    # Loadings
    loadings = pd.DataFrame(pca.components_.T, index=all_feat_cols, columns=["PC1", "PC2", "PC3"])
    _plot_pca_loadings(loadings, var_explained, "D0", plot_dir, suffix)


def _plot_pca_loadings(loadings, var_explained, label, plot_dir, suffix=""):
    """
    Internal helper: plot PCA loadings bar chart for PC1 and PC2.
    """
    fig, axes = plt.subplots(1, 3, figsize=(24, 6), constrained_layout=True)

    for pc_idx, pc_name in enumerate(["PC1", "PC2", "PC3"]):
        ax = axes[pc_idx]
        pc_load = loadings[pc_name].sort_values()

        n_show = top_n_loadings // 2
        top_pos = pc_load.nlargest(n_show)
        top_neg = pc_load.nsmallest(n_show)
        to_plot = pd.concat([top_neg, top_pos]).sort_values()

        bar_colors = [
            interaction_colors.get(get_interaction_type(col), "#333333")
            for col in to_plot.index
        ]

        ax.barh(range(len(to_plot)), to_plot.values,
                color=bar_colors, edgecolor="white", linewidth=0.4)
        ax.set_yticks(range(len(to_plot)))
        ax.set_yticklabels(to_plot.index, fontsize=7)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(f"{pc_name} loading", fontsize=10)
        ax.set_title(
            f"{pc_name} ({var_explained[pc_idx]:.1f}% variância) — "
            f"Top {n_show} interações", fontsize=10, fontweight="bold"
        )
        sns.despine(ax=ax)

    fig.suptitle(f"PCA Loadings — {label}{suffix}", fontsize=13, fontweight="bold")
    out_path = os.path.join(plot_dir, f"plot_{label}_pca_loadings{suffix}.png")
    fig.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ──────────────────────────────────────────────────────────────
# Plot D1 — Per-frame PCA with filtering (all-zero removal + rare feature removal)
# ──────────────────────────────────────────────────────────────

def plot_D1_pca_filtered_frames(fps_dict, all_feat_cols, systems, plot_dir, feat_cols_subset=None, suffix=""):
    """
    Plot D1 — Per-frame PCA with filtering.

    Removes all-zero frames and features active in <5% of frames across ALL systems.
    Same visual format as D0 (scatter + convex hull).
    """
    label_str = f" (non-hydrophobic)" if suffix == "_noHydro" else ""
    print(f"\n  Plotting D1: Per-frame PCA with filtering{label_str}...")

    feat_cols = feat_cols_subset if feat_cols_subset is not None else all_feat_cols

    # Filter rare features
    filtered_feat_cols = filter_rare_features(fps_dict, feat_cols)

    # Remove all-zero frames
    fps_nozero = remove_all_zero_frames(fps_dict, filtered_feat_cols)

    # Build pooled matrix
    frames_list = []
    labels_list = []
    for sname in ligand_systems_ordered:
        if sname not in fps_nozero:
            continue
        df = fps_nozero[sname]
        cols_in_df = [c for c in filtered_feat_cols if c in df.columns]
        frames_list.append(df[cols_in_df].fillna(0).values)
        labels_list.extend([sname] * len(df))

    if not frames_list:
        print("    No data after filtering. Skipping D1.")
        return None, None

    X = np.vstack(frames_list)
    X = np.nan_to_num(X, nan=0.0)
    labels = np.array(labels_list)

    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(X)
    var_explained = pca.explained_variance_ratio_ * 100

    # Scatter plot
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    for sname in ligand_systems_ordered:
        if sname not in fps_nozero:
            continue
        mask = labels == sname
        pts = X_pca[mask]
        color = systems[sname]["color"]
        role = systems[sname]["role"]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=color, alpha=0.25, s=8,
                   label=f"{sname} ({role})", rasterized=True)
        if len(pts) >= 4:   # needs ≥4 points in 3D
            try:
                hull = ConvexHull(pts)
                # Draw each triangular face as a semi-transparent surface
                for simplex in hull.simplices:
                    triangle = pts[simplex]
                    ax.plot_trisurf(triangle[:, 0], triangle[:, 1], triangle[:, 2],
                                    color=color, alpha=0.06, edgecolor=color,
                                    linewidth=0.3)
            except Exception:
                pass

    sns.set_context("paper")
    ax.set_xlabel(f"PC1 ({var_explained[0]:.1f}% variância)")
    ax.set_ylabel(f"PC2 ({var_explained[1]:.1f}% variância)")
    ax.set_zlabel(f"PC3 ({var_explained[2]:.1f}% variância)")
    ax.set_title(f"PCA dos fingerprints — Frames filtrados{label_str}")
    legend_handles = [
        mpatches.Patch(color=systems[s]["color"], label=f"{s} ({systems[s]['role']})")
        for s in ligand_systems_ordered if s in fps_nozero
    ]
    ax.legend(handles=legend_handles, loc="upper left", framealpha=0.8, title="Sistema", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    sns.despine(ax=ax)

    # Save static PNG
    out_path = os.path.join(plot_dir, f"plot_D1_pca_filtered_frames{suffix}.png")
    fig.subplots_adjust(right=0.78)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)

    # Save rotating GIF
    def _rotate(angle):
        ax.view_init(elev=25, azim=angle)

    anim = FuncAnimation(fig, _rotate, frames=range(0, 360, 3), interval=50, blit=False)
    gif_path = out_path.replace(".png", ".gif")
    anim.save(gif_path, writer=PillowWriter(fps=20))
    
    plt.close(fig)
    print(f"    Saved: {out_path}")
    print(f"    Saved GIF: {gif_path}")

    # Loadings
    loadings = pd.DataFrame(pca.components_.T, index=filtered_feat_cols, columns=["PC1", "PC2", "PC3"])
    _plot_pca_loadings(loadings, var_explained, "D1", plot_dir, suffix)

    return pca, var_explained


# ──────────────────────────────────────────────────────────────
# Plot D2 — Per-replica frequency vector PCA
# ──────────────────────────────────────────────────────────────

def plot_D2_pca_replica_frequencies(fps_dict, all_feat_cols, systems, plot_dir, feat_cols_subset=None, suffix=""):
    """
    Plot D2 — PCA on per-replica frequency vectors.

    Each data point = one replica (9 systems × 3 replicas = 27 points).
    Features filtered same as D1 (remove <5% across all systems).
    """
    label_str = f" (non-hydrophobic)" if suffix == "_noHydro" else ""
    print(f"\n  Plotting D2: Per-replica frequency PCA{label_str}...")

    feat_cols = feat_cols_subset if feat_cols_subset is not None else all_feat_cols

    # Filter rare features
    filtered_feat_cols = filter_rare_features(fps_dict, feat_cols)

    # Build per-replica frequency matrix
    rep_vectors = []
    rep_labels = []
    rep_ids = []

    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        rep_freqs = compute_per_replica_frequencies(fps_dict[sname])
        cols_in_df = [c for c in filtered_feat_cols if c in rep_freqs.columns]
        for rep_id in rep_freqs.index:
            vec = rep_freqs.loc[rep_id, cols_in_df].fillna(0).values
            rep_vectors.append(vec)
            rep_labels.append(sname)
            rep_ids.append(rep_id)

    if not rep_vectors:
        print("    No data. Skipping D2.")
        return None, None

    X = np.array(rep_vectors)
    labels = np.array(rep_labels)

    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(X)
    var_explained = pca.explained_variance_ratio_ * 100

    # Scatter plot — each point = one replica
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    for sname in ligand_systems_ordered:
        mask = labels == sname
        pts = X_pca[mask]
        color = systems[sname]["color"]
        role = systems[sname]["role"]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=color, alpha=0.8, s=80,
                   label=f"{sname} ({role})", edgecolors="black", linewidth=0.5)
        # Label each point with replica ID
        for k, rep_id in enumerate(np.array(rep_ids)[mask]):
            ax.text(pts[k, 0], pts[k, 1], pts[k, 2], str(rep_id),
                    fontsize=7, ha="left", va="bottom",
                    color=color, fontweight="bold")
        # Draw triangle (convex hull with 3 points)
        if len(pts) >= 4:   # needs ≥4 points in 3D
            try:
                hull = ConvexHull(pts)
                # Draw each triangular face as a semi-transparent surface
                for simplex in hull.simplices:
                    triangle = pts[simplex]
                    ax.plot_trisurf(triangle[:, 0], triangle[:, 1], triangle[:, 2],
                                    color=color, alpha=0.06, edgecolor=color,
                                    linewidth=0.3)
            except Exception:
                pass

    sns.set_context("paper")
    ax.set_xlabel(f"PC1 ({var_explained[0]:.1f}% variância)", fontsize=12)
    ax.set_ylabel(f"PC2 ({var_explained[1]:.1f}% variância)", fontsize=12)
    ax.set_zlabel(f"PC3 ({var_explained[2]:.1f}% variância)", fontsize=12)
    ax.set_title(f"PCA dos fingerprints — Vetores de frequência por réplica{label_str}", fontsize=13)
    legend_handles = [
        mpatches.Patch(color=systems[s]["color"], label=f"{s} ({systems[s]['role']})")
        for s in ligand_systems_ordered if s in fps_dict
    ]
    ax.legend(handles=legend_handles, fontsize=9, loc="best", framealpha=0.8, title="Sistema")
    sns.despine(ax=ax)

    # Save static PNG
    out_path = os.path.join(plot_dir, f"plot_D2_pca_replica_frequencies{suffix}.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")

    # Save rotating GIF
    def _rotate(angle):
        ax.view_init(elev=25, azim=angle)

    anim = FuncAnimation(fig, _rotate, frames=range(0, 360, 3), interval=50, blit=False)
    gif_path = out_path.replace(".png", ".gif")
    anim.save(gif_path, writer=PillowWriter(fps=20))
    
    plt.close(fig)
    print(f"    Saved: {out_path}")
    print(f"    Saved GIF: {gif_path}")

    # Loadings
    loadings = pd.DataFrame(pca.components_.T, index=filtered_feat_cols, columns=["PC1", "PC2", "PC3"])
    _plot_pca_loadings(loadings, var_explained, "D2", plot_dir, suffix)

    return pca, var_explained


# ──────────────────────────────────────────────────────────────
# Plot D3 — Comparison panel (D0 + D1 + D2 side by side)
# ──────────────────────────────────────────────────────────────

def plot_D3_pca_comparison(fps_dict, all_feat_cols, systems, plot_dir, feat_cols_subset=None, suffix=""):
    """
    Plot D3 — Three-panel comparison of PCA variants (D0, D1, D2).
    """
    label_str = f" (non-hydrophobic)" if suffix == "_noHydro" else ""
    print(f"\n  Plotting D3: PCA comparison panel{label_str}...")

    feat_cols = feat_cols_subset if feat_cols_subset is not None else all_feat_cols

    # --- D0 data (unfiltered) ---
    frames_list_0 = []
    labels_list_0 = []
    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        df = fps_dict[sname]
        fc = get_feature_columns(df)
        frames_list_0.append(df[fc].values)
        labels_list_0.extend([sname] * len(df))
    X0 = np.vstack(frames_list_0)
    X0 = np.nan_to_num(X0, nan=0.0)
    labels0 = np.array(labels_list_0)
    pca0 = PCA(n_components=3, random_state=42)
    X_pca0 = pca0.fit_transform(X0)
    var0 = pca0.explained_variance_ratio_ * 100

    # --- D1 data (filtered frames) ---
    filtered_feat = filter_rare_features(fps_dict, feat_cols)
    fps_nozero = remove_all_zero_frames(fps_dict, filtered_feat)
    frames_list_1 = []
    labels_list_1 = []
    for sname in ligand_systems_ordered:
        if sname not in fps_nozero:
            continue
        df = fps_nozero[sname]
        cols_in_df = [c for c in filtered_feat if c in df.columns]
        frames_list_1.append(df[cols_in_df].fillna(0).values)
        labels_list_1.extend([sname] * len(df))
    if frames_list_1:
        X1 = np.vstack(frames_list_1)
        X1 = np.nan_to_num(X1, nan=0.0)
        labels1 = np.array(labels_list_1)
        pca1 = PCA(n_components=3, random_state=42)
        X_pca1 = pca1.fit_transform(X1)
        var1 = pca1.explained_variance_ratio_ * 100
    else:
        X_pca1 = None
        var1 = [0, 0]

    # --- D2 data (per-replica frequencies) ---
    rep_vectors = []
    rep_labels = []
    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        rep_freqs = compute_per_replica_frequencies(fps_dict[sname])
        cols_in_df = [c for c in filtered_feat if c in rep_freqs.columns]
        for rep_id in rep_freqs.index:
            vec = rep_freqs.loc[rep_id, cols_in_df].fillna(0).values
            rep_vectors.append(vec)
            rep_labels.append(sname)
    if rep_vectors:
        X2 = np.array(rep_vectors)
        labels2 = np.array(rep_labels)
        pca2 = PCA(n_components=3, random_state=42)
        X_pca2 = pca2.fit_transform(X2)
        var2 = pca2.explained_variance_ratio_ * 100
    else:
        X_pca2 = None
        var2 = [0, 0]

    # --- Draw 3-panel figure ---
    fig = plt.figure(figsize=(30, 8), constrained_layout=True)
    axes = [fig.add_subplot(1, 3, i+1, projection='3d') for i in range(3)]

    datasets = [
        (X_pca0, labels0, var0, "D0: Arquivo (sem filtro)"),
        (X_pca1, labels1, var1, "D1: Frames filtrados"),
        (X_pca2, labels2, var2, "D2: Freq. por réplica"),
    ]

    for panel_idx, (X_pca, lbls, var, title) in enumerate(datasets):
        ax = axes[panel_idx]
        if X_pca is None:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=11)
            continue

        for sname in ligand_systems_ordered:
            mask = lbls == sname
            pts = X_pca[mask]
            color = systems[sname]["color"]
            alpha = 0.8 if panel_idx == 2 else 0.25
            size = 80 if panel_idx == 2 else 8
            ax.scatter(pts[:, 0], pts[:, 1], c=color, alpha=alpha, s=size,
                      rasterized=True if panel_idx < 2 else False)
            if len(pts) >= 4:   # needs ≥4 points in 3D
                try:
                    hull = ConvexHull(pts)
                    # Draw each triangular face as a semi-transparent surface
                    for simplex in hull.simplices:
                        triangle = pts[simplex]
                        ax.plot_trisurf(triangle[:, 0], triangle[:, 1], triangle[:, 2],
                                        color=color, alpha=0.06, edgecolor=color,
                                        linewidth=0.3)
                except Exception:
                    pass

        ax.set_xlabel(f"PC1 ({var[0]:.1f}%)", fontsize=10)
        ax.set_ylabel(f"PC2 ({var[1]:.1f}%)", fontsize=10)
        ax.set_zlabel(f"PC3 ({var[2]:.1f}%)", fontsize=10)
        ax.set_title(f"{title}{label_str}", fontsize=11, fontweight="bold")
        sns.despine(ax=ax)

    fig.suptitle(f"Comparação de métodos PCA{label_str}", fontsize=14, fontweight="bold")
    out_path = os.path.join(plot_dir, f"plot_D3_pca_comparison{suffix}.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ──────────────────────────────────────────────────────────────
# Plot D4 — Cα conformational PCA (unchanged from original)
# ──────────────────────────────────────────────────────────────

def plot_D4_ca_conformational_pca(systems, pca_coord_dir, plot_dir, suffix=""):
    """
    Plot D4 — Cα conformational PCA (includes apo).
    """
    print("\n  Plotting D4: Cα conformational PCA (includes apo)...")

    label = f" (non-hydrophobic)" if "noHydro" in suffix else ""

    if start_time_ns > 0:
        min_frame = int(start_time_ns / frame_dt_ns)
        for sname in all_systems_ordered:
            for rep_id in systems[sname]["replicas"]:
                csv_path = os.path.join(pca_coord_dir, f"{sname}_{rep_id}_ca_coords.csv")
                if os.path.exists(csv_path):
                    df_ca = pd.read_csv(csv_path)
                    df_ca = df_ca[df_ca["frame"] >= min_frame]

    ca_frames = []
    ca_labels = []

    for sname in all_systems_ordered:
        for rep_id in systems[sname]["replicas"]:
            csv_path = os.path.join(pca_coord_dir, f"{sname}_{rep_id}_ca_coords.csv")
            if not os.path.exists(csv_path):
                print(f"    WARNING: Missing Cα CSV for {sname} {rep_id}")
                continue
            df_ca = pd.read_csv(csv_path)
            coord_cols = [c for c in df_ca.columns
                          if c not in {"system", "replica", "frame"}]
            ca_data = df_ca[coord_cols].values[::prolif_stride]
            ca_frames.append(ca_data)
            ca_labels.extend([sname] * len(ca_data))

    if ca_frames:
        X_ca = np.vstack(ca_frames)
        X_ca = np.nan_to_num(X_ca, nan=0.0)
        ca_labels = np.array(ca_labels)

        X_ca_centered = X_ca - X_ca.mean(axis=0)
        pca_ca = PCA(n_components=3, random_state=42)
        X_ca_pca = pca_ca.fit_transform(X_ca_centered)
        var_ca = pca_ca.explained_variance_ratio_ * 100

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        for sname in all_systems_ordered:
            mask = ca_labels == sname
            pts = X_ca_pca[mask]
            color = systems[sname]["color"]
            role = systems[sname]["role"]
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=color, alpha=0.2, s=6,
                       label=f"{sname} ({role})", rasterized=True)
            if len(pts) >= 4:   # needs ≥4 points in 3D
                try:
                    hull = ConvexHull(pts)
                    # Draw each triangular face as a semi-transparent surface
                    for simplex in hull.simplices:
                        triangle = pts[simplex]
                        ax.plot_trisurf(triangle[:, 0], triangle[:, 1], triangle[:, 2],
                                        color=color, alpha=0.06, edgecolor=color,
                                        linewidth=0.3)
                except Exception:
                    pass

        sns.set_context("paper")
        ax.set_xlabel(f"PC1 ({var_ca[0]:.1f}%)", fontsize=12)
        ax.set_ylabel(f"PC2 ({var_ca[1]:.1f}%)", fontsize=12)
        ax.set_zlabel(f"PC3 ({var_ca[2]:.1f}% variância)", fontsize=12)
        ax.set_title(f"PCA conformacional de Cα - todos os sistemas {label}", fontsize=13)
        legend_handles = [
            mpatches.Patch(color=systems[s]["color"], label=f"{s} ({systems[s]['role']})")
            for s in all_systems_ordered
        ]
        ax.legend(handles=legend_handles, fontsize=9, loc="best", framealpha=0.8, title="Sistema")
        sns.despine(ax=ax)

        # Save static PNG
        out_path = os.path.join(plot_dir, f"plot_D4_ca_conformational_pca_{suffix}.png")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")

        # Save rotating GIF
        def _rotate(angle):
            ax.view_init(elev=25, azim=angle)

        anim = FuncAnimation(fig, _rotate, frames=range(0, 360, 3), interval=50, blit=False)
        gif_path = out_path.replace(".png", ".gif")
        anim.save(gif_path, writer=PillowWriter(fps=20))
        
        plt.close(fig)
        print(f"    Saved: {out_path}")
        print(f"    Saved GIF: {gif_path}")


# ──────────────────────────────────────────────────────────────
# Plot E — Interaction type breakdown (with optional feat_cols_subset)
# ──────────────────────────────────────────────────────────────

def plot_E_interaction_type_breakdown(fps_dict, systems, plot_dir, feat_cols_subset=None, suffix=""):
    """
    Plot E — Stacked bar chart of interaction type breakdown per system.
    """
    label = f" (non-hydrophobic)" if "noHydro" in suffix else ""
    print(f"\n  Plotting E: Interaction type breakdown{label}...")

    records = []
    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue
        mean_freq, _ = compute_system_frequency_stats(fps_dict[sname])

        # Apply subset filter
        if feat_cols_subset is not None:
            mean_freq = mean_freq.reindex(
                [c for c in feat_cols_subset if c in mean_freq.index]
            ).dropna()

        for col, freq in mean_freq.items():
            itype = get_interaction_type(col)
            records.append({"system": sname, "interaction_type": itype, "frequency": freq})

    df_records = pd.DataFrame(records)
    pivot = df_records.groupby(["system", "interaction_type"])["frequency"].sum().unstack(fill_value=0)
    pivot = pivot.reindex([s for s in ligand_systems_ordered if s in pivot.index])

    fig, ax = plt.subplots(figsize=(max(10, len(pivot) * 1.2), 6))
    bottom = np.zeros(len(pivot))
    x_pos = np.arange(len(pivot))

    for itype in pivot.columns:
        color = interaction_colors.get(itype, "#333333")
        ax.bar(x_pos, pivot[itype].values, bottom=bottom, color=color, label=itype,
               edgecolor="white", linewidth=0.5, width=0.7)
        bottom += pivot[itype].values

    ax.set_xticks(x_pos)
    ax.set_xticklabels(pivot.index, rotation=30, ha="right", fontsize=10)
    for tick, sname in zip(ax.get_xticklabels(), pivot.index):
        tick.set_color(systems[sname]["color"])
        tick.set_fontweight("bold")

    ax.set_ylabel("Frequência de interações", fontsize=11)
    ax.set_title(f"Tipos de interação por sistema{label}", fontsize=13)
    ax.legend(title="Tipo de interação", bbox_to_anchor=(1.01, 1),
              loc="upper left", fontsize=9, title_fontsize=10)
    sns.despine(ax=ax)

    out_path = os.path.join(plot_dir, f"plot_E_interaction_type_breakdown{suffix}.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ──────────────────────────────────────────────────────────────
# Plot F0 — Archival differential analysis (original Fisher's exact test)
# ──────────────────────────────────────────────────────────────

def plot_F0_differential_archival(fps_dict, all_feat_cols, systems, plot_dir, suffix=""):
    """
    Plot F0 — Archival differential analysis using Fisher's exact test.
    Preserved for reference; p-values are anti-conservative due to
    autocorrelated frames and enormous sample sizes.
    """
    print("\n  Plotting F0: Archival differential analysis (Fisher's exact test)...")

    label = f" (non-hydrophobic)" if "noHydro" in suffix else ""

    ctrl_systems = [s for s in ligand_systems_ordered if systems[s]["role"] in ("activator", "inhibitor")]
    test_systems = [s for s in ligand_systems_ordered if systems[s]["role"] == "test"]

    all_results = []

    for test_sname in test_systems:
        if test_sname not in fps_dict:
            continue
        test_df = fps_dict[test_sname]
        test_feat = test_df[all_feat_cols].fillna(0).values

        for ctrl_sname in ctrl_systems:
            if ctrl_sname not in fps_dict:
                continue
            ctrl_df = fps_dict[ctrl_sname]
            ctrl_feat = ctrl_df[all_feat_cols].fillna(0).values

            for col_idx, col_name in enumerate(all_feat_cols):
                test_freq = test_feat[:, col_idx].mean()
                ctrl_freq = ctrl_feat[:, col_idx].mean()
                delta = test_freq - ctrl_freq

                if abs(delta) < delta_freq_threshold:
                    continue

                # Fisher's exact test on 2x2 contingency table
                test_active = int(test_feat[:, col_idx].sum())
                test_inactive = len(test_df) - test_active
                ctrl_active = int(ctrl_feat[:, col_idx].sum())
                ctrl_inactive = len(ctrl_df) - ctrl_active

                table = [[test_active, test_inactive],
                         [ctrl_active, ctrl_inactive]]
                try:
                    _, p_val = fisher_exact(table, alternative="two-sided")
                except Exception:
                    p_val = 1.0

                all_results.append({
                    "test_system": test_sname,
                    "control_system": ctrl_sname,
                    "interaction": col_name,
                    "test_freq": test_freq,
                    "ctrl_freq": ctrl_freq,
                    "delta_freq": delta,
                    "p_value": p_val,
                })

    if not all_results:
        print("    No significant differences found. Skipping F0.")
        return

    df_results = pd.DataFrame(all_results)

    # FDR correction
    _, df_results["q_value"] = multipletests(
        df_results["p_value"], method="fdr_bh", alpha=fdr_threshold
    )[:2]

    # Filter
    sig = df_results[
        (df_results["q_value"] < fdr_threshold) &
        (df_results["delta_freq"].abs() >= delta_freq_threshold)
    ].copy()

    if sig.empty:
        print("    No significant differences after FDR. Skipping F0 plot.")
        return

    # Plot
    for test_sname in test_systems:
        test_sig = sig[sig["test_system"] == test_sname]
        if test_sig.empty:
            continue

        fig, ax = plt.subplots(figsize=(max(8, len(test_sig) * 0.4), 6))
        y_pos = range(len(test_sig))
        bar_colors = [
            interaction_colors.get(get_interaction_type(row["interaction"]), "#333333")
            for _, row in test_sig.iterrows()
        ]
        ax.barh(y_pos, test_sig["delta_freq"].values, color=bar_colors,
                edgecolor="white", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(test_sig["interaction"].values, fontsize=7)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Delta frequência (test - control)", fontsize=10)
        ax.set_title(f"Diferenças significativas — {test_sname} (Fisher + FDR, arquivo) {label}",
                     fontsize=11, fontweight="bold", color=systems[test_sname]["color"])
        sns.despine(ax=ax)

        out_path = os.path.join(plot_dir, f"plot_F0_differential_{test_sname}_archival_{suffix}.png")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved: {out_path}")

    # Save CSV
    csv_path = os.path.join(plot_dir, f"plot_F0_differential_archival_results_{suffix}.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"    Saved CSV: {csv_path}")


# ──────────────────────────────────────────────────────────────
# Plot F1 — Differential analysis (effect-size only, no p-values)
# ──────────────────────────────────────────────────────────────

def plot_F1_differential_effect_size(fps_dict, all_feat_cols, systems, plot_dir,
                                      feat_cols_subset=None, suffix=""):
    """
    Plot F1 — Differential analysis using effect size only.

    For each (test, control) pair, computes delta frequency (mean across replicas)
    and reports interactions where |delta_freq| >= delta_freq_threshold.
    No p-values are computed — effect size is the sole criterion.

    Parameters
    ----------
    fps_dict        : dict — aligned system_name → pd.DataFrame
    all_feat_cols   : list — all feature column names
    systems         : dict — systems configuration
    plot_dir        : str  — output directory
    feat_cols_subset: list or None — if provided, use only these feature columns
    suffix          : str  — suffix for output filenames
    """
    label = f" (non-hydrophobic)" if "noHydro" in suffix else ""
    print(f"\n  Plotting F1: Differential effect-size analysis{label}...")

    feat_cols = feat_cols_subset if feat_cols_subset is not None else all_feat_cols

    ctrl_systems = [s for s in ligand_systems_ordered if systems[s]["role"] in ("activator", "inhibitor")]
    test_systems = [s for s in ligand_systems_ordered if systems[s]["role"] == "test"]

    all_results = []

    for test_sname in test_systems:
        if test_sname not in fps_dict:
            continue
        test_mean, test_std = compute_system_frequency_stats(fps_dict[test_sname])

        for ctrl_sname in ctrl_systems:
            if ctrl_sname not in fps_dict:
                continue
            ctrl_mean, ctrl_std = compute_system_frequency_stats(fps_dict[ctrl_sname])

            for col in feat_cols:
                test_freq = test_mean.get(col, 0.0)
                ctrl_freq = ctrl_mean.get(col, 0.0)
                delta = test_freq - ctrl_freq

                if abs(delta) < delta_freq_threshold:
                    continue

                # Only include if at least one system has freq >= threshold
                if test_freq < freq_threshold and ctrl_freq < freq_threshold:
                    continue

                all_results.append({
                    "test_system": test_sname,
                    "control_system": ctrl_sname,
                    "interaction": col,
                    "test_freq": test_freq,
                    "test_sd": test_std.get(col, 0.0),
                    "ctrl_freq": ctrl_freq,
                    "ctrl_sd": ctrl_std.get(col, 0.0),
                    "delta_freq": delta,
                    "abs_delta": abs(delta),
                })

    if not all_results:
        print("    No differences above threshold. Skipping F1.")
        return

    df_results = pd.DataFrame(all_results)

    # Plot per test system
    for test_sname in test_systems:
        test_data = df_results[df_results["test_system"] == test_sname]
        if test_data.empty:
            continue

        # Sort by absolute delta
        test_data = test_data.sort_values("abs_delta", ascending=True)

        n_interactions = len(test_data)
        fig_height = max(6, n_interactions * 0.35)
        fig, ax = plt.subplots(figsize=(max(10, n_interactions * 0.4), fig_height))

        y_pos = range(n_interactions)
        bar_colors = [
            interaction_colors.get(get_interaction_type(row["interaction"]), "#333333")
            for _, row in test_data.iterrows()
        ]

        # Draw bars colored by direction
        for i, (_, row) in enumerate(test_data.iterrows()):
            color = bar_colors[i]
            ax.barh(i, row["delta_freq"], color=color if row["delta_freq"] > 0 else color,
                    edgecolor="white", linewidth=0.5, alpha=0.85)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(test_data["interaction"].values, fontsize=7)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.axvline(delta_freq_threshold, color="grey", linewidth=0.6, linestyle="--", alpha=0.5)
        ax.axvline(-delta_freq_threshold, color="grey", linewidth=0.6, linestyle="--", alpha=0.5)
        ax.set_xlabel("Delta frequência (test - control)", fontsize=10)
        ax.set_title(f"Diferenças por tamanho de efeito — {test_sname}{label}",
                     fontsize=11, fontweight="bold", color=systems[test_sname]["color"])
        sns.despine(ax=ax)

        out_path = os.path.join(plot_dir, f"plot_F1_differential_effect_size_{test_sname}{suffix}.png")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved: {out_path}")

    # Save CSV
    csv_path = os.path.join(plot_dir, f"plot_F1_differential_effect_size_results{suffix}.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"    Saved CSV: {csv_path}")


# ──────────────────────────────────────────────────────────────
# Plot F2 — Differential analysis with concordance + permutation test
# ──────────────────────────────────────────────────────────────

def plot_F2_differential_concordance(fps_dict, all_feat_cols, systems, plot_dir,
                                      feat_cols_subset=None, suffix=""):
    """
    Plot F2 — Differential analysis with concordance + permutation test.

    For each (test, control) pair and each interaction:
      1. Compute delta frequency (mean across replicas)
      2. Compute directional concordance (fraction of 3×3 replica pairs
         where test > control)
      3. Run exact permutation test (C(6,3)=20 permutations)
      4. An interaction is "significant" if:
         - |delta_freq| >= delta_freq_threshold
         - concordance >= concordance_threshold (0.75)
         - permutation p <= 0.05
         - interaction passes replica filter in BOTH systems

    Parameters
    ----------
    fps_dict        : dict — aligned system_name → pd.DataFrame (already replica-filtered)
    all_feat_cols   : list — all feature column names
    systems         : dict — systems configuration
    plot_dir        : str  — output directory
    feat_cols_subset: list or None — if provided, use only these feature columns
    suffix          : str  — suffix for output filenames
    """
    label = f" (non-hydrophobic)" if "noHydro" in suffix else ""
    print(f"\n  Plotting F2: Differential concordance + permutation analysis{label}...")

    feat_cols = feat_cols_subset if feat_cols_subset is not None else all_feat_cols

    ctrl_systems = [s for s in ligand_systems_ordered if systems[s]["role"] in ("activator", "inhibitor")]
    test_systems = [s for s in ligand_systems_ordered if systems[s]["role"] == "test"]

    all_results = []

    for test_sname in test_systems:
        if test_sname not in fps_dict:
            continue
        test_rep_freqs = compute_per_replica_frequencies(fps_dict[test_sname])
        test_mean = test_rep_freqs.mean(axis=0)

        for ctrl_sname in ctrl_systems:
            if ctrl_sname not in fps_dict:
                continue
            ctrl_rep_freqs = compute_per_replica_frequencies(fps_dict[ctrl_sname])
            ctrl_mean = ctrl_rep_freqs.mean(axis=0)

            for col in feat_cols:
                test_freq = test_mean.get(col, 0.0)
                ctrl_freq = ctrl_mean.get(col, 0.0)
                delta = test_freq - ctrl_freq

                # Quick filter: skip if below threshold
                if abs(delta) < delta_freq_threshold:
                    continue

                # Skip if neither system has meaningful frequency
                if test_freq < freq_threshold and ctrl_freq < freq_threshold:
                    continue

                # Get per-replica frequencies for this interaction
                test_rep_vals = test_rep_freqs[col].values if col in test_rep_freqs.columns else np.zeros(3)
                ctrl_rep_vals = ctrl_rep_freqs[col].values if col in ctrl_rep_freqs.columns else np.zeros(3)

                # Concordance
                concordance = compute_concordance(test_rep_vals, ctrl_rep_vals)

                # Permutation test
                perm_p = permutation_test_delta(test_rep_vals, ctrl_rep_vals)

                # Determine significance
                is_sig = (
                    abs(delta) >= delta_freq_threshold
                    and concordance >= concordance_threshold
                    and perm_p <= 0.05
                )

                all_results.append({
                    "test_system": test_sname,
                    "control_system": ctrl_sname,
                    "interaction": col,
                    "test_freq": test_freq,
                    "ctrl_freq": ctrl_freq,
                    "delta_freq": delta,
                    "abs_delta": abs(delta),
                    "concordance": concordance,
                    "perm_p": perm_p,
                    "significant": is_sig,
                })

    if not all_results:
        print("    No differences above threshold. Skipping F2.")
        return

    df_results = pd.DataFrame(all_results)

    # Plot per test system — only significant interactions
    sig_results = df_results[df_results["significant"]]

    if sig_results.empty:
        print("    No interactions pass concordance + permutation criteria.")
        print("    Plotting all interactions above threshold with concordance annotation instead.")

        # Fallback: plot all above threshold, annotated with concordance
        for test_sname in test_systems:
            test_data = df_results[df_results["test_system"] == test_sname]
            if test_data.empty:
                continue
            test_data = test_data.sort_values("abs_delta", ascending=True)

            n_interactions = len(test_data)
            fig_height = max(6, n_interactions * 0.35)
            fig, ax = plt.subplots(figsize=(max(10, n_interactions * 0.5), fig_height))

            y_pos = range(n_interactions)
            for i, (_, row) in enumerate(test_data.iterrows()):
                color = interaction_colors.get(get_interaction_type(row["interaction"]), "#333333")
                alpha = 0.85 if row["concordance"] >= concordance_threshold else 0.35
                ax.barh(i, row["delta_freq"], color=color,
                        edgecolor="white", linewidth=0.5, alpha=alpha)
                # Annotate concordance
                ax.text(row["delta_freq"], i,
                        f" c={row['concordance']:.2f} p={row['perm_p']:.2f}",
                        fontsize=6, va="center",
                        ha="left" if row["delta_freq"] > 0 else "right")

            ax.set_yticks(y_pos)
            ax.set_yticklabels(test_data["interaction"].values, fontsize=7)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Delta frequência (test - control)", fontsize=10)
            ax.set_title(f"Diferenças (concordância + permutação) — {test_sname}{label}\n"
                         f"(sólido: concordância ≥ {concordance_threshold}; transparente: < {concordance_threshold})",
                         fontsize=10, fontweight="bold", color=systems[test_sname]["color"])
            sns.despine(ax=ax)

            out_path = os.path.join(plot_dir, f"plot_F2_differential_concordance_{test_sname}{suffix}.png")
            fig.savefig(out_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"    Saved: {out_path}")
    else:
        # Plot only significant interactions
        for test_sname in test_systems:
            test_sig = sig_results[sig_results["test_system"] == test_sname]
            if test_sig.empty:
                continue
            test_sig = test_sig.sort_values("abs_delta", ascending=True)

            n_interactions = len(test_sig)
            fig_height = max(6, n_interactions * 0.4)
            fig, ax = plt.subplots(figsize=(max(10, n_interactions * 0.5), fig_height))

            y_pos = range(n_interactions)
            for i, (_, row) in enumerate(test_sig.iterrows()):
                color = interaction_colors.get(get_interaction_type(row["interaction"]), "#333333")
                ax.barh(i, row["delta_freq"], color=color,
                        edgecolor="white", linewidth=0.5, alpha=0.85)
                # Annotate concordance and p-value
                ax.text(row["delta_freq"], i,
                        f" c={row['concordance']:.2f} p={row['perm_p']:.2f}",
                        fontsize=6, va="center",
                        ha="left" if row["delta_freq"] > 0 else "right")

            ax.set_yticks(y_pos)
            ax.set_yticklabels(test_sig["interaction"].values, fontsize=7)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Delta frequência (test - control)", fontsize=10)
            ax.set_title(f"Diferenças significativas (concordância + permutação) — {test_sname}{label}",
                         fontsize=11, fontweight="bold", color=systems[test_sname]["color"])
            sns.despine(ax=ax)

            out_path = os.path.join(plot_dir, f"plot_F2_differential_concordance_{test_sname}{suffix}.png")
            fig.savefig(out_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"    Saved: {out_path}")

    # Save CSV with all results (significant and non-significant)
    csv_path = os.path.join(plot_dir, f"plot_F2_differential_concordance_results{suffix}.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"    Saved CSV: {csv_path}")

    # Summary table
    n_total = len(df_results)
    n_sig = len(sig_results)
    print(f"    Summary: {n_total} interactions above threshold, "
          f"{n_sig} significant (concordance ≥ {concordance_threshold} + perm p ≤ 0.05)")


# ──────────────────────────────────────────────────────────────
# Plot G — Time series of interaction frequencies (with optional feat_cols_subset)
# ──────────────────────────────────────────────────────────────

def plot_G_time_series(fps_dict, systems, plot_dir, feat_cols_subset=None, suffix=""):
    """
    Plot G — Time series of top interaction frequencies per system.
    One subplot per system, showing the top N interactions over time.
    """
    label = f" (non-hydrophobic)" if "noHydro" in suffix else ""
    print(f"\n  Plotting G: Time series of interaction frequencies{label}...")

    for sname in ligand_systems_ordered:
        if sname not in fps_dict:
            continue

        df = fps_dict[sname]
        mean_freq, _ = compute_system_frequency_stats(df)

        # Apply subset filter
        if feat_cols_subset is not None:
            mean_freq = mean_freq.reindex(
                [c for c in feat_cols_subset if c in mean_freq.index]
            ).dropna()

        active = mean_freq[mean_freq >= freq_threshold]
        top = active.nlargest(top_n_interactions)
        top_cols = list(top.index)

        if not top_cols:
            print(f"    No active interactions for {sname}. Skipping.")
            continue

        fig, ax = plt.subplots(figsize=(14, 5))

        for col in top_cols:
            # Compute per-frame rolling mean (window=50 frames)
            feat_data = df[col].fillna(0).values
            if len(feat_data) >= 50:
                rolling = pd.Series(feat_data).rolling(window=50, center=True, min_periods=1).mean()
            else:
                rolling = pd.Series(feat_data)

            color = interaction_colors.get(get_interaction_type(col), "#333333")
            ax.plot(df["time_ns"].values, rolling.values, color=color,
                    alpha=0.8, linewidth=1.0, label=col)

        ax.set_xlabel("Tempo (ns)", fontsize=10)
        ax.set_ylabel("Frequência de interação (média móvel)", fontsize=10)
        ax.set_title(f"Série temporal das top interações — {sname}{label}",
                     fontsize=12, fontweight="bold", color=systems[sname]["color"])
        ax.legend(fontsize=7, loc="upper right", ncol=2, framealpha=0.8)
        ax.set_ylim(0, 1.05)
        sns.despine(ax=ax)

        out_path = os.path.join(plot_dir, f"plot_G_time_series_{sname}{suffix}.png")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved: {out_path}")


#%%
# ══════════════════════════════════════════════════════════════
# EXECUTION BLOCK
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("=" * 70)
    print("  ProLIF Interaction Fingerprint Analysis — V2")
    print("=" * 70)

    # ──────────────────────────────────────────────────────────
    # STAGE 1: Compute fingerprints from trajectories
    # ──────────────────────────────────────────────────────────
    if run_stage_1:
        print("\n" + "=" * 70)
        print("  STAGE 1: Computing interaction fingerprints")
        print("=" * 70)

        # Load reference structure for Cα PCA alignment
        # Uses the first frame of the first ligand system's first replica
        _ref_sname = ligand_systems_ordered[0]
        _ref_sinfo = systems[_ref_sname]
        _ref_u = load_universe(_ref_sinfo["psf"], [_ref_sinfo["replicas"]["Rep. 1"][0]])

        for sname in all_systems_ordered:
            print(f"\n  Processing system: {sname}")
            sinfo = systems[sname]

            # Apo system: no ligand → skip fingerprint, compute Cα PCA only
            if sinfo["role"] == "apo":
                print(f"  Skipping fingerprint for apo system (no ligand).")
                compute_ca_pca_coords(sname, sinfo, ref_u=_ref_u)
                continue

            # Ligand systems: compute fingerprint + Cα PCA
            run_system_fingerprints(sname, sinfo)
            compute_ca_pca_coords(sname, sinfo)

        print("\n  Stage 1 complete.")
        print(f"  Fingerprint CSVs saved to: {fp_dir}")
        print(f"  Cα coordinate CSVs saved to: {pca_coord_dir}")

    # ──────────────────────────────────────────────────────────
    # STAGE 2: Load fingerprints and produce plots
    # ──────────────────────────────────────────────────────────
    if run_stage_2:
        print("\n" + "=" * 70)
        print("  STAGE 2: Loading fingerprints and producing plots")
        print("=" * 70)

        # Load all fingerprints
        print("\n  Loading fingerprint CSVs...")
        fps_dict = load_all_fingerprints()

        # ── Filter by time range ──
        if start_time_ns > 0:
            print(f"Filtering to t ≥ {start_time_ns} ns (skipping first {start_time_ns} ns)...")
            for sname in fps_dict:
                df = fps_dict[sname]
                n_before = len(df)
                fps_dict[sname] = df[df["time_ns"] >= start_time_ns].reset_index(drop=True)
                n_after = len(fps_dict[sname])
                print(f"    {sname}: {n_before} → {n_after} frames "
                    f"({n_before - n_after} removed)")

        if not fps_dict:
            print("  ERROR: No fingerprint data loaded. Exiting.")
            sys.exit(1)

        # Align columns across systems
        print("\n  Aligning feature columns across systems...")
        fps_dict, all_feat_cols = align_columns(fps_dict)
        print(f"  Total aligned features: {len(all_feat_cols)}")

        # ── Apply replica-consistency filter ──
        print("\n  Applying replica-consistency filter "
              f"(≥{replica_consistency_min} of 3 replicas at ≥{freq_threshold} frequency)...")
        fps_dict, consistent_feat_cols, removed_cols = filter_by_replica_consistency(
            fps_dict, min_replicas=replica_consistency_min, min_freq=freq_threshold
        )

        # ── Build non-hydrophobic feature subset ──
        nohydro_feat_cols = filter_non_hydrophobic(consistent_feat_cols)
        print(f"  Non-hydrophobic features: {len(nohydro_feat_cols)} "
              f"(removed {len(consistent_feat_cols) - len(nohydro_feat_cols)} Hydrophobic columns)")

        # ──────────────────────────────────────────────────────
        # STANDARD PLOTS (all features, with replica filter)
        # ──────────────────────────────────────────────────────
        print("\n" + "-" * 60)
        print("  Standard plots (all features, replica-filtered)")
        print("-" * 60)

        # Plot A: Heatmap
        plot_A_heatmap(fps_dict, consistent_feat_cols, systems, plot_dir, suffix=time_suffix)

        # Plot B: Top interactions
        plot_B_top_interactions(fps_dict, systems, plot_dir,
                                feat_cols_subset=consistent_feat_cols, suffix=time_suffix)

        # Plot C: Replica consistency
        plot_C_replica_consistency(fps_dict, systems, plot_dir,
                                   feat_cols_subset=consistent_feat_cols, suffix=time_suffix)

        # Plot D0: Archival PCA
        plot_D0_pca_archival(fps_dict, consistent_feat_cols, systems, plot_dir, suffix=time_suffix)

        # Plot D1: Filtered frames PCA
        plot_D1_pca_filtered_frames(fps_dict, consistent_feat_cols, systems, plot_dir, suffix=time_suffix)

        # Plot D2: Per-replica frequency PCA
        plot_D2_pca_replica_frequencies(fps_dict, consistent_feat_cols, systems, plot_dir, suffix=time_suffix)

        # Plot D3: Comparison panel
        plot_D3_pca_comparison(fps_dict, consistent_feat_cols, systems, plot_dir, suffix=time_suffix)

        # Plot D4: Cα conformational PCA
        plot_D4_ca_conformational_pca(systems, pca_coord_dir, plot_dir, suffix=time_suffix)

        # Plot E: Interaction type breakdown
        plot_E_interaction_type_breakdown(fps_dict, systems, plot_dir,
                                          feat_cols_subset=consistent_feat_cols, suffix=time_suffix)

        # Plot F0: Archival differential (Fisher's exact)
        plot_F0_differential_archival(fps_dict, consistent_feat_cols, systems, plot_dir, suffix=time_suffix)

        # Plot F1: Effect-size only
        plot_F1_differential_effect_size(fps_dict, consistent_feat_cols, systems, plot_dir, suffix=time_suffix)

        # Plot F2: Concordance + permutation
        plot_F2_differential_concordance(fps_dict, consistent_feat_cols, systems, plot_dir, suffix=time_suffix)

        # Plot G: Time series
        plot_G_time_series(fps_dict, systems, plot_dir,
                           feat_cols_subset=consistent_feat_cols, suffix=time_suffix)

        # ──────────────────────────────────────────────────────
        # NO-HYDRO PLOTS (non-hydrophobic features only)
        # ──────────────────────────────────────────────────────
        print("\n" + "-" * 60)
        print("  Non-hydrophobic plots (Hydrophobic excluded)")
        print("-" * 60)

        # Plot A: Heatmap (noHydrophobic)
        plot_A_heatmap(fps_dict, consistent_feat_cols, systems, plot_dir,
                       feat_cols_subset=nohydro_feat_cols, suffix=time_suffix + "_noHydro")

        # Plot B: Top interactions (noHydrophobic)
        plot_B_top_interactions(fps_dict, systems, plot_dir,
                                feat_cols_subset=nohydro_feat_cols, suffix=time_suffix + "_noHydro")

        # Plot C: Replica consistency (noHydrophobic)
        plot_C_replica_consistency(fps_dict, systems, plot_dir,
                                   feat_cols_subset=nohydro_feat_cols, suffix=time_suffix + "_noHydro")

        # Plot D1: Filtered frames PCA (noHydrophobic)
        plot_D1_pca_filtered_frames(fps_dict, consistent_feat_cols, systems, plot_dir,
                                    feat_cols_subset=nohydro_feat_cols, suffix=time_suffix + "_noHydro")

        # Plot D2: Per-replica frequency PCA (noHydrophobic)
        plot_D2_pca_replica_frequencies(fps_dict, consistent_feat_cols, systems, plot_dir,
                                        feat_cols_subset=nohydro_feat_cols, suffix=time_suffix + "_noHydro")

        # Plot D3: Comparison panel (noHydrophobic)
        plot_D3_pca_comparison(fps_dict, consistent_feat_cols, systems, plot_dir,
                               feat_cols_subset=nohydro_feat_cols, suffix=time_suffix + "_noHydro")

        # Plot E: Interaction type breakdown (noHydrophobic)
        plot_E_interaction_type_breakdown(fps_dict, systems, plot_dir,
                                          feat_cols_subset=nohydro_feat_cols, suffix=time_suffix + "_noHydro")

        # Plot F1: Effect-size only (noHydrophobic)
        plot_F1_differential_effect_size(fps_dict, consistent_feat_cols, systems, plot_dir,
                                         feat_cols_subset=nohydro_feat_cols, suffix=time_suffix + "_noHydro")

        # Plot F2: Concordance + permutation (noHydrophobic)
        plot_F2_differential_concordance(fps_dict, consistent_feat_cols, systems, plot_dir,
                                         feat_cols_subset=nohydro_feat_cols, suffix=time_suffix + "_noHydro")

        # Plot G: Time series (noHydrophobic)
        plot_G_time_series(fps_dict, systems, plot_dir,
                           feat_cols_subset=nohydro_feat_cols, suffix=time_suffix + "_noHydro")

# Done
print("\n" + "=" * 60)
print("  All plots complete!")
print(f"  Plots:              {plot_dir}")
print(f"  Differential CSVs:  {diff_dir}")
print("=" * 60)
print(f"Outputs saved at {out_dir} in ")
