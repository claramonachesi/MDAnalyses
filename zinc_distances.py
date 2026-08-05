"""
Calcular as distâncias entre os resíduos de coordenação e o zinco ao longo da trajetória
Resíduos de coordenação: His 134, His 311, His 315 e Asp 153
Created with the help of Biomni
"""


##############
# Define all
##############
print("###########################################")
print("### Zinc-Coordination Residue Distances ###")
print("###########################################")

#%%
# Imports

import os
import numpy as np
import pandas as pd
import MDAnalysis as mda
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# Plot settings
sns.set_theme(style="whitegrid", context="paper")
matplotlib.rcParams['font.family'] = ['Liberation Sans', 'Arimo', 'DejaVu Sans']
matplotlib.rcParams['svg.fonttype'] = 'none'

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

# Control system names 
control_systems = ["APO", "LPC", "PAF", "WEB"]


# Output directory
out_dir = "/media/clara/a8f0e024-773d-4080-adbb-0e2d9d38cf95/dinamica/production_analyses/out_analyses/zn_dist"



#%%
# Fixed variables — analysis parameters

# Shared selections (same across all systems)

# Zinc ion selection string (MDAnalysis syntax)
zinc_sel = "resname ZN2"

# Coordination residues
cavity_residues = [134, 153, 311, 315]

# Coordination residue details: resid -> {resname, atom, label}
# All protein residues use segid PROA to exclude membrane atoms
coord_residues = {
    134: {"resname": "HSD", "atom": "NE2", "label": "His 134"},
    153: {"resname": "ASP", "atom": "OD1", "label": "Asp 153"},
    311: {"resname": "HSD", "atom": "NE2", "label": "His 311"},
    315: {"resname": "HSD", "atom": "NE2", "label": "His 315"},
}

# Handle simulation time correctly
timestep_fs = 2       # integration timestep in femtoseconds
dcdfreq     = 5000    # frames saved every N steps
frame_dt_ns = timestep_fs * dcdfreq / 1e6   # 0.01 ns per frame
frame_dt_ps = frame_dt_ns * 1000.0          # 10 ps per frame

# Frame limit: analyze only the first 40000 frames (400 ns)
max_frames = 40000

# Last 100 ns window (for scatter highlighting)
last_100ns_start_frame = 30000   # frame index for 300 ns
last_100ns_start_ns    = 300.0   # time in ns

# Binning parameters (for scatter and line plots)
bin_ns     = 0.5     # bin width in nanoseconds
bin_frames = 50      # frames per bin (0.5 ns / 0.01 ns per frame)
n_bins     = 800     # expected bins over 400 ns (for reference)
last_100ns_start_bin = last_100ns_start_frame // bin_frames  # = 600

# Line plot y-axis cap (Angstroms) - dissociated frames go off-top
y_cap = 20.0

# Scatter parameters
early_size   = 15     # marker size for first 300 ns dots
late_size    = 40     # marker size for last 100 ns dots
early_alpha  = 0.3
late_alpha   = 0.7
early_color  = "gray"
jitter_width = 0.2   # scatter x-jitter range (+/-)

# Output subdirectories
csv_dir        = os.path.join(out_dir, "data")   # Save CSVs here
plot_dir      = os.path.join(out_dir, "plots")   # all PNG figures

for d in [csv_dir, plot_dir]:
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

# Per-replica x-axis category order (for boxplots)
per_rep_order = []
for _sys in all_systems_ordered:
    for _rep in systems[_sys]["replicas"]:
        per_rep_order.append(f"{_sys}\n{_rep}")

print(f"\nSystems loaded: {list(systems.keys())}")
print(f"Output directory: {out_dir}\n")


#%%
# Define Functions

def load_universe(psf, dcd_list):
    """Load a Universe from a PSF topology and one or more DCD trajectories."""
    return mda.Universe(psf, *dcd_list)

def select_coord_atoms(u):
    """
    Select Zn atom and coordination residue atoms, with validation.

    Returns:
        zn : AtomGroup containing exactly 1 Zn atom
        coord_atoms : dict of resid -> AtomGroup (1 atom each)
    """
    # Zn selection - try resname first, fall back to segid HETA
    zn = u.select_atoms(zinc_sel)
    if zn.n_atoms == 0:
        zn = u.select_atoms("segid HETA")
    assert zn.n_atoms == 1, (
        f"Expected exactly 1 Zn atom with selection '{zinc_sel}' "
        f"(or 'segid HETA' fallback), found {zn.n_atoms}."
    )

    # Coordination residue selections - all use segid PROA
    coord_atoms = {}
    for resid, info in coord_residues.items():
        sel_str = (f"segid PROA and resname {info['resname']} "
                   f"and resid {resid} and name {info['atom']}")
        ag = u.select_atoms(sel_str)
        assert ag.n_atoms == 1, (
            f"Expected exactly 1 atom for {info['label']} "
            f"with selection '{sel_str}', found {ag.n_atoms}."
        )
        coord_atoms[resid] = ag

    return zn, coord_atoms

def compute_distances(u, zn, coord_atoms, n_frames):
    """
    Compute Zn-to-coordination-residue distances for each frame.

    Returns:
        dict of resid -> np.array of distances (Angstroms), length n_frames
    """
    distances = {resid: np.empty(n_frames) for resid in coord_residues}

    for i, ts in enumerate(u.trajectory[:n_frames]):
        zn_pos = zn.positions[0]
        for resid, ag in coord_atoms.items():
            distances[resid][i] = np.linalg.norm(zn_pos - ag.positions[0])

    return distances

def process_replica(system_name, rep_name, psf, dcd_list):
    """
    Process a single replica: load trajectory, compute distances, return DataFrame.

    DataFrame columns: system, replica, frame, time_ns, His 134, Asp 153, His 311, His 315
    """
    print(f"  Processing {system_name} - {rep_name}...")

    u = load_universe(psf, dcd_list)
    zn, coord_atoms = select_coord_atoms(u)

    n_frames = min(max_frames, u.trajectory.n_frames)
    distances = compute_distances(u, zn, coord_atoms, n_frames)

    # Build DataFrame
    frames = np.arange(n_frames)
    time_ns = frames * frame_dt_ns

    data = {
        "system": system_name,
        "replica": rep_name,
        "frame": frames,
        "time_ns": time_ns,
    }
    for resid, info in coord_residues.items():
        data[info["label"]] = distances[resid]

    df = pd.DataFrame(data)
    print(f"    {n_frames} frames processed")
    return df

def process_all_systems():
    """
    Process all systems and replicas.

    Saves one CSV per replica (30 total) and returns a master DataFrame.
    """
    all_dfs = []

    for system_name in all_systems_ordered:
        sys_info = systems[system_name]
        psf = sys_info["psf"]

        for rep_name, dcd_list in sys_info["replicas"].items():
            try:
                df = process_replica(system_name, rep_name, psf, dcd_list)

                # Save CSV with ZN_ prefix
                rep_clean = rep_name.replace(" ", "").replace(".", "")
                csv_path = os.path.join(
                    csv_dir, f"ZN_{system_name}_{rep_clean}_zinc_distances.csv"
                )
                df.to_csv(csv_path, index=False)
                print(f"    Saved {csv_path}")

                all_dfs.append(df)
            except Exception as e:
                print(f"    ERROR: {type(e).__name__}: {e}")
                continue

    master_df = pd.concat(all_dfs, ignore_index=True)
    print(f"\nAll replicas processed. Master DataFrame: {len(master_df)} rows")
    return master_df

def bin_distances(df, group_cols):
    """
    Bin per-frame distances by 0.5 ns and average within each bin.

    Args:
        df : DataFrame with per-frame distances
        group_cols : list of columns to group by (e.g. ["system", "replica"]
                     or ["system"])

    Returns:
        DataFrame with one row per group+bin, with mean distances,
        bin_time_ns (bin center), and is_late flag.
    """
    df = df.copy()
    # Compute bin from frame index (integer division - no floating point issues)
    df["bin"] = (df["frame"] // bin_frames).astype(int)

    # Distance columns to average
    dist_cols = [info["label"] for info in coord_residues.values()]
    agg_dict = {col: "mean" for col in dist_cols}

    binned = df.groupby(group_cols + ["bin"]).agg(agg_dict).reset_index()
    binned["bin_time_ns"] = binned["bin"] * bin_ns + bin_ns / 2  # bin center
    binned["is_late"] = binned["bin"] >= last_100ns_start_bin

    return binned


#%%
# Define plotting functions

def _make_palette_per_replica():
    """Return dict mapping 'System\\nRep N' -> system color for all 30 replicas."""
    palette = {}
    for sys_name in all_systems_ordered:
        for rep_name in systems[sys_name]["replicas"]:
            palette[f"{sys_name}\n{rep_name}"] = systems[sys_name]["color"]
    return palette

def _make_palette_per_system():
    """Return dict mapping system name -> system color for all 10 systems."""
    return {s: systems[s]["color"] for s in all_systems_ordered}

def plot_boxplot(df, residue_col, plot_title, grouping, out_path):
    """
    Create a boxplot of distances for one residue.

    Args:
        df : master DataFrame with per-frame distances
        residue_col : column name for the residue distance (e.g. "His 134")
        plot_title : title string for the plot
        grouping : "per_replica" or "per_system"
        out_path : path to save the PNG
    """
    if grouping == "per_replica":
        x_col = "system_rep"
        order = per_rep_order
        palette = _make_palette_per_replica()
        figsize = (18, 7)
    else:  # per_system
        x_col = "system"
        order = all_systems_ordered
        palette = _make_palette_per_system()
        figsize = (12, 7)

    fig, ax = plt.subplots(figsize=figsize)
    sns.boxplot(data=df, x=x_col, y=residue_col, order=order,
                hue=x_col, palette=palette, showfliers=False,
                legend=False, ax=ax)

    ax.set_xlabel("")
    ax.set_ylabel("Distance (A)")
    ax.set_title(plot_title)

    if grouping == "per_replica":
        ax.tick_params(axis='x', rotation=90, labelsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_boxplot_scatter(df, binned, residue_col, plot_title, grouping, out_path):
    """
    Create a boxplot with scatter overlay for one residue.

    Scatter dots are binned by 0.5 ns:
      - First 300 ns: small gray dots (behind box)
      - Last 100 ns:  large system-colored dots (in front of box)

    Args:
        df : master DataFrame with per-frame distances (for boxplot)
        binned : pre-computed binned DataFrame (for scatter)
        residue_col : column name for the residue distance
        plot_title : title string for the plot
        grouping : "per_replica" or "per_system"
        out_path : path to save the PNG
    """
    if grouping == "per_replica":
        x_col = "system_rep"
        order = per_rep_order
        palette = _make_palette_per_replica()
        figsize = (18, 7)
    else:  # per_system
        x_col = "system"
        order = all_systems_ordered
        palette = _make_palette_per_system()
        figsize = (12, 7)

    # Create boxplot
    fig, ax = plt.subplots(figsize=figsize)
    sns.boxplot(data=df, x=x_col, y=residue_col, order=order,
                hue=x_col, palette=palette, showfliers=False,
                legend=False, ax=ax)

    # Prepare scatter data
    binned = binned.copy()
    if grouping == "per_replica" and "system_rep" not in binned.columns:
        binned["system_rep"] = binned["system"] + "\n" + binned["replica"]

    # Map categories to x-positions
    x_pos_map = {cat: i for i, cat in enumerate(order)}
    binned["x_pos"] = binned[x_col].map(x_pos_map)

    # Add jitter
    rng = np.random.default_rng(42)
    binned["x_jitter"] = binned["x_pos"] + rng.uniform(
        -jitter_width, jitter_width, len(binned)
    )

    # Split into early (first 300 ns) and late (last 100 ns)
    early = binned[~binned["is_late"]]
    late = binned[binned["is_late"]]

    # Early dots: small, gray, behind box
    ax.scatter(early["x_jitter"], early[residue_col],
               s=early_size, c=early_color, alpha=early_alpha,
               zorder=0, edgecolors='none')

    # Late dots: large, system-colored, in front of box
    sys_color_map = {s: systems[s]["color"] for s in all_systems_ordered}
    late_colors = late["system"].map(sys_color_map)
    ax.scatter(late["x_jitter"], late[residue_col],
               s=late_size, c=late_colors, alpha=late_alpha,
               zorder=3, edgecolors='none')

    # Legend for scatter
    ax.plot([], [], 'o', color=early_color, markersize=5,
            alpha=early_alpha, label='First 300 ns')
    ax.plot([], [], 'o', color='black', markersize=8,
            alpha=late_alpha, label='Last 100 ns')
    ax.legend(loc='upper right', framealpha=0.8)

    ax.set_xlabel("")
    ax.set_ylabel("Distance (A)")
    ax.set_title(plot_title)

    if grouping == "per_replica":
        ax.tick_params(axis='x', rotation=90, labelsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_lineplot(df, residue_col, plot_title, system_name, out_path):
    """
    Create a line plot of binned distances for one residue and one system.

    Shows 3 lighter replica lines + 1 solid average line.
    Y-axis capped at y_cap (20 A) - dissociated frames go off-top.

    Args:
        df : master DataFrame with per-frame distances
        residue_col : column name for the residue distance
        plot_title : base title string (system name appended)
        system_name : name of the system to plot
        out_path : path to save the PNG
    """
    sys_color = systems[system_name]["color"]
    sys_df = df[df["system"] == system_name].copy()

    # Bin each replica by 0.5 ns
    binned = bin_distances(sys_df, ["system", "replica"])

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot replica lines (lighter)
    for rep_name in systems[system_name]["replicas"]:
        rep_data = binned[binned["replica"] == rep_name]
        ax.plot(rep_data["bin_time_ns"], rep_data[residue_col],
                color=sys_color, alpha=0.3, linewidth=1, label=rep_name)

    # Plot average line (solid, on top)
    avg = binned.groupby("bin").agg(
        {residue_col: "mean", "bin_time_ns": "first"}
    ).reset_index()
    ax.plot(avg["bin_time_ns"], avg[residue_col],
            color=sys_color, alpha=1.0, linewidth=2, label="Mean")

    ax.set_xlim(0, 400)
    ax.set_ylim(0, y_cap)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Distance (A)")
    ax.set_title(f"{plot_title} - {system_name}")
    ax.legend(loc='best', framealpha=0.8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_all(df):
    """
    Generate all plots for all residues.

    Per residue (4 residues):
        A: boxplot per-replica (30 boxes)
        B: boxplot per-system pooled (10 boxes)
        C: boxplot + scatter per-replica
        D: boxplot + scatter per-system pooled
        E: line plot per system (10 plots)

    Total: 4 x (4 + 10) = 56 plots
    """
    print("\nGenerating plots...")

    # Create combined system_rep column for per-replica plots
    df = df.copy()
    df["system_rep"] = df["system"] + "\n" + df["replica"]

    # Pre-compute binned data (computed once, reused for all residues)
    binned_per_rep = bin_distances(df, ["system", "replica"])
    binned_per_rep["system_rep"] = (
        binned_per_rep["system"] + "\n" + binned_per_rep["replica"]
    )

    binned_per_sys = bin_distances(df, ["system"])

    for resid, info in coord_residues.items():
        label = info["label"]
        atom = info["atom"]
        col = label
        label_clean = label.replace(" ", "")
        plot_title = f"Zn - {label} ({atom}) distance"

        print(f"  Plotting {label}...")

        # Plot A: boxplot per-replica
        plot_boxplot(df, col, plot_title, "per_replica",
                     os.path.join(plot_dir, f"ZN_boxplot_perrep_{label_clean}.png"))

        # Plot B: boxplot per-system
        plot_boxplot(df, col, plot_title, "per_system",
                     os.path.join(plot_dir, f"ZN_boxplot_persys_{label_clean}.png"))

        # Plot C: boxplot + scatter per-replica
        plot_boxplot_scatter(df, binned_per_rep, col, plot_title, "per_replica",
                             os.path.join(plot_dir, f"ZN_boxscatter_perrep_{label_clean}.png"))

        # Plot D: boxplot + scatter per-system
        plot_boxplot_scatter(df, binned_per_sys, col, plot_title, "per_system",
                             os.path.join(plot_dir, f"ZN_boxscatter_persys_{label_clean}.png"))

        # Plot E: line plots per system
        for sys_name in all_systems_ordered:
            plot_lineplot(df, col, plot_title, sys_name,
                          os.path.join(plot_dir, f"ZN_lineplot_{label_clean}_{sys_name}.png"))

    print(f"\nDone! All plots saved at {plot_dir}")


#%%
# Run the script

master_df = process_all_systems()


#%%
# Plotting

plot_all(master_df)


#%% 
# Done

print(f"\nDone with Zinc Distances - all")
print(f"Outputs saved at {out_dir} as \"ZN_[...]\"")
print(f"CSVs saved at {csv_dir}")
print(f"Plots saved at {plot_dir}")




print(f"\nDone with Zinc Distances — all")
print(f"Outputs saved at {out_dir} as \"NC_[...]\" and  as \"HX_[...]\"")
# %%
#
