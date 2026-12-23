"""Runs scFEA on the prepared input matrices and collects the flux and balance tables.

scFEA (Alghamdi et al. 2021) is cloned separately and configured through the scfea path entry;
this wrapper only calls its own src/scFEA.py once per input matrix, with the M168 human module
set (module_gene_m168.csv), the c70/m168 stoichiometry matrix and compound names, single-cell
imputation off and 100 training epochs. The flux and balance tables of every run are written
next to each other for the summaries of script 03.

Inputs:  scfea (clone of the scFEA repository), results/metabolic_flux/scfea_input/*.csv
Outputs: results/metabolic_flux/scfea/flux_<run>.csv, balance_<run>.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import os
import runpy

import pandas as pd

OUT = "metabolic_flux"

MODULE_GENE_FILE = "module_gene_m168.csv"
STOICHIOMETRY_FILE = "cmMat_c70_m168.csv"
COMPOUND_NAME_FILE = "cName_c70_m168.csv"
IMPUTATION = "False"
EPOCHS = "100"

# one scFEA run per input matrix: run name -> input file written by script 01
RUNS = {"visium_polyA": "visium_compartments_cpm.csv",
        "mouse_bins": "mouse_compartment_bins_cpm.csv",
        "mouse_humanreads": "mouse_humanreads_bins_cpm.csv",
        "mouse_spots": "mouse_spots_cpm.csv",
        "human_spots": "human_spots_cpm.csv",
        "eg_spots": "eg_spots_cpm.csv"}


def _append(self, other, ignore_index=False, verify_integrity=False, sort=False):
    """pandas 2 removed DataFrame.append, which scFEA still uses; thin pd.concat stand-in."""
    other = other if isinstance(other, pd.DataFrame) else pd.DataFrame(other)
    return pd.concat([self, other], ignore_index=ignore_index, sort=sort)


pd.DataFrame.append = _append

scfea = data_path("scfea")
input_dir = results_path(OUT, "scfea_input")
output_dir = results_path(OUT, "scfea")
output_dir.mkdir(parents=True, exist_ok=True)

# scFEA resolves its data directory and source tree relative to the working directory
os.chdir(scfea)
sys.path.insert(0, "src")
for run, input_file in RUNS.items():
    flux_file = output_dir / f"flux_{run}.csv"
    balance_file = output_dir / f"balance_{run}.csv"
    sys.argv = ["scFEA.py",
                "--data_dir", "data",
                "--input_dir", str(input_dir),
                "--res_dir", str(output_dir),
                "--test_file", input_file,
                "--moduleGene_file", MODULE_GENE_FILE,
                "--stoichiometry_matrix", STOICHIOMETRY_FILE,
                "--cName_file", COMPOUND_NAME_FILE,
                "--sc_imputation", IMPUTATION,
                "--output_flux_file", str(flux_file),
                "--output_balance_file", str(balance_file),
                "--train_epoch", EPOCHS]
    print(f"--- scFEA: {run} ({input_file})", flush=True)
    runpy.run_path("src/scFEA.py", run_name="__main__")
    flux = pd.read_csv(flux_file, index_col=0)
    print(f"{run}: {flux.shape[0]} samples x {flux.shape[1]} modules", flush=True)

print(f"{len(RUNS)} scFEA runs finished")
