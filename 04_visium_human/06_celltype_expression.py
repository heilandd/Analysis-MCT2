"""Split spot counts into cell-type-specific expression and score it per compartment.

Each spot's observed counts of a gene are divided among the reference classes in proportion to
their expected contribution w_sf * g_fg * m_g under the q05 posterior, the remainder going to the
additive background s_g (cell2location's compute_expected_per_cell_type).

Inputs:  visium_processed (<section>_annotated.h5ad and <section>_model/model.pt),
         msigdb (h.all.2024.1.Hs.gmt), results/visium_human/section_scores.csv
Outputs: results/visium_human/celltype_expression/<section>.parquet,
         results/visium_human/ctexpr_sections.csv, ctexpr_spots.parquet,
         ctexpr_section_scores.csv, ctexpr_effects.csv, ctexpr_pairs.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sparse
import torch
from scipy import stats

from common.gene_sets import PROGRAMMES, TRANSPORTERS
from common.stats import cliffs_delta

OUT = "visium_human"
LIB_MIN = 300  # attributed counts a spot needs to carry a compartment-specific read-out
MIN_SPOTS = 20  # kept spots a section x compartment needs for a pseudobulk profile
DETECTION_CUTOFF = 0.5  # attributed counts above which a gene counts as detected in a spot
INITIAL, EARLY, LATE = "initial", "early (7-10 d)", "late (>100 d)"

MALIGNANT = ["AC-gliosis-like", "AC-progenitor-like", "Gliosis-like", "Hypoxic",
             "NPC-neuronal-like", "OPC-NPC-like", "OPC-like", "OPC-neuronal-like",
             "Proliferative"]
CELL_GROUPS = {
    "neurons": ["Neurons (Exc)", "Neurons (Inh)"],
    "astrocytes": ["Astrocytes"],
    "malignant": MALIGNANT,
    "myeloid": ["Myeloid", "Macrophages", "Intermediate macrophages", "Tissue Res. Macrophages",
                "Classical monocytes"],
    "vascular": ["Vascular-associated"],
    "oligodendrocytes": ["Oligodendrocytes"],
}

# panels scored on the split counts; injury, lactate metabolism, the neurotrophic factors and the
# neuron markers are the narrower panels of this analysis, not the cohort-wide programmes
INJURY = ["ATF3", "JUN", "GAP43", "GAL", "NPY", "SOX11", "SPRR1A", "KLF6"]
LACTATE_METABOLISM = ["LDHA", "LDHB", "PDK1", "PDHA1", "PDHB", "MPC1", "MPC2", "PKM", "ENO1",
                      "ENO2", "GAPDH", "PGK1", "HK1", "HK2", "PFKFB3", "SLC2A1", "SLC2A3"]
NEUROTROPHIC = ["NTRK2", "VGF", "NPTX2", "SCG2"]
NEURON_MARKERS = ["RBFOX3", "SNAP25", "SYT1", "SLC17A7", "GAD1", "CAMK2A"]
SINGLE = ["SLC16A7", "SLC16A1", "SLC16A3", "ATF3", "JUN", "GAP43", "SOX11", "FOS", "EGR1", "ARC",
          "NR4A1", "NTRK2", "VGF", "NPTX2", "PDK1", "PDHA1", "MPC1", "HK2", "PFKFB3", "SLC2A1",
          "SLC2A3"]
PAIR_SCORES = ["injury", "activity", "lactate_transport", "lactate_metabolism", "SLC16A7",
               "SLC16A1", "SLC16A3", "oxphos_hallmark", "neurotrophic"]
EFFECT_COMPARTMENTS = ["neurons", "all", "astrocytes", "malignant"]


def read_gmt(path):
    """Gene-set name -> gene list from a GMT file."""
    with open(path) as fh:
        return {line.split("\t")[0]: [g for g in line.rstrip("\n").split("\t")[2:] if g]
                for line in fh}


def split_section(sid):
    """Group-specific counts per spot for one section, or None when no model was saved."""
    annotated = data_path("visium_processed", f"{sid}_annotated.h5ad")
    checkpoint = data_path("visium_processed", f"{sid}_model", "model.pt")
    if not (annotated.exists() and checkpoint.exists()):
        return None
    adata = ad.read_h5ad(annotated)
    posterior = adata.uns["mod"]["post_sample_q05"]
    states = torch.load(checkpoint, map_location="cpu",
                        weights_only=False)["attr_dict"]["cell_state_df_"]
    factors = list(adata.uns["mod"]["factor_names"])
    assert list(states.columns) == factors, sid
    states = states.loc[adata.var_names].values.astype(np.float32)  # genes x factors
    w = np.asarray(posterior["w_sf"], dtype=np.float32)
    m_g = np.asarray(posterior["m_g"], dtype=np.float32).reshape(1, -1)
    s_g = np.asarray(posterior["s_g_gene_add"], dtype=np.float32).reshape(1, -1)
    counts = sparse.csr_matrix(adata.X)
    assert np.allclose(counts.data[:1000], np.round(counts.data[:1000]))
    expected = (w @ states.T) * m_g + s_g  # spots x genes, total expected expression

    present = [g for g in GENES if g in adata.var_names]
    columns = [adata.var_names.get_loc(g) for g in present]
    factor_index = {f: i for i, f in enumerate(factors)}
    frames = []
    for name, classes in CELL_GROUPS.items():
        indices = [factor_index[c] for c in classes if c in factor_index]
        if not indices:
            continue
        # fraction of the expected expression that comes from this group of classes
        share = ((w[:, indices] @ states[:, indices].T) * m_g) / expected
        attributed = counts.multiply(share).tocsr()
        frame = pd.DataFrame(attributed[:, columns].toarray(), columns=present,
                             index=adata.obs_names)
        frame.insert(0, "lib", np.asarray(attributed.sum(1)).ravel())
        frame.insert(0, "group", name)
        frame.insert(0, "barcode", adata.obs_names)
        frames.append(frame)
    # the undeconvolved spot counts serve as the reference compartment
    observed = pd.DataFrame(counts[:, columns].toarray(), columns=present, index=adata.obs_names)
    observed.insert(0, "lib", np.asarray(counts.sum(1)).ravel())
    observed.insert(0, "group", "all")
    observed.insert(0, "barcode", adata.obs_names)
    frames.append(observed)

    split = pd.concat(frames, ignore_index=True)
    split["Sample_ID"] = sid
    neuron_classes = [factor_index[c] for c in CELL_GROUPS["neurons"] if c in factor_index]
    neuron_share = w[:, neuron_classes].sum(1) / w.sum(1)
    info = dict(Sample_ID=sid, status="ok", n_spots=adata.n_obs, n_genes_model=adata.n_vars,
                n_panel_genes=len(present), median_neuron_share=float(np.median(neuron_share)),
                spots_neuron_lib_ge_min=int((split[split.group == "neurons"].lib >= LIB_MIN).sum()))
    return split, info


hallmark = read_gmt(data_path("msigdb", "h.all.2024.1.Hs.gmt"))
PANELS = {
    "injury": INJURY,
    "activity": PROGRAMMES["activity"],
    "lactate_transport": TRANSPORTERS,
    "lactate_metabolism": LACTATE_METABOLISM,
    "regeneration": PROGRAMMES["regeneration"],
    "neurotrophic": NEUROTROPHIC,
    "neuron_markers": NEURON_MARKERS,
    "oxphos_hallmark": hallmark["HALLMARK_OXIDATIVE_PHOSPHORYLATION"],
    "glycolysis_hallmark": hallmark["HALLMARK_GLYCOLYSIS"],
    "hypoxia_hallmark": hallmark["HALLMARK_HYPOXIA"],
}
GENES = sorted(set(sum(PANELS.values(), [])))

# --- split the counts of every section ------------------------------------------------
sec = pd.read_csv(results_path(OUT, "section_scores.csv"),
                  dtype={"patient": str})[["Sample_ID", "patient", "group", "PFS"]]
rows = []
for row in sec.itertuples():
    result = split_section(row.Sample_ID)
    if result is None:
        rows.append(dict(Sample_ID=row.Sample_ID, status="no saved model"))
        print(f"  {row.Sample_ID}: no saved model")
        continue
    split, info = result
    split.to_parquet(results_path(OUT, "celltype_expression", f"{row.Sample_ID}.parquet"),
                     index=False)
    rows.append(info)
    print(f"  {row.Sample_ID}: {info['n_spots']} spots, {info['n_panel_genes']} panel genes, "
          f"neuron lib >= {LIB_MIN}: {info['spots_neuron_lib_ge_min']}", flush=True)
pd.DataFrame(rows).to_csv(results_path(OUT, "ctexpr_sections.csv"), index=False)

# --- scores on the split counts ---------------------------------------------------
files = sorted(results_path(OUT, "celltype_expression").glob("*.parquet"))
split = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
split = split.rename(columns={"group": "compartment"})
genes = [c for c in split.columns if c not in ("barcode", "compartment", "lib", "Sample_ID")]
split = split[split.lib >= LIB_MIN].copy()
expression = np.log1p(split[genes].div(split.lib, axis=0) * 1e4)
panels = {k: [g for g in v if g in genes] for k, v in PANELS.items()}
singles = [g for g in SINGLE if g in genes]

spots = split[["Sample_ID", "barcode", "compartment", "lib"]].copy()
for name, panel in panels.items():
    spots[name] = expression[panel].mean(1) if panel else np.nan
for gene in singles:
    spots[gene] = expression[gene]
spots = spots.merge(sec, on="Sample_ID")
spots.to_parquet(results_path(OUT, "ctexpr_spots.parquet"), index=False)

# --- compartment-specific pseudobulk per section -----------------------------------
by_section = split.groupby(["Sample_ID", "compartment"], observed=True)
profiles = by_section[genes + ["lib"]].sum()
profiles["n_spots"] = by_section.size()
profiles = profiles[profiles.n_spots >= MIN_SPOTS]
profile_expression = np.log1p(profiles[genes].div(profiles.lib, axis=0) * 1e4)
sections = profiles[["n_spots", "lib"]].copy()
for name, panel in panels.items():
    sections[name] = profile_expression[panel].mean(1) if panel else np.nan
for gene in singles:
    sections[gene] = profile_expression[gene]
detected = (split[["Sample_ID", "compartment"]]
            .join((split[singles] >= DETECTION_CUTOFF).add_prefix("det_"))
            .groupby(["Sample_ID", "compartment"], observed=True).mean())
sections = sections.join(detected).reset_index().merge(sec, on="Sample_ID")
sections.to_csv(results_path(OUT, "ctexpr_section_scores.csv"), index=False)

# --- early and late against initial, per compartment ---------------------------------
SCORES = list(panels) + singles
rows = []
for compartment in EFFECT_COMPARTMENTS:
    frame = sections[sections.compartment == compartment]
    for score in SCORES:
        initial = frame[frame.group == INITIAL][score].dropna()
        early = frame[frame.group == EARLY][score].dropna()
        late = frame[frame.group == LATE][score].dropna()
        if len(initial) < 3 or len(early) < 2:
            continue
        rows.append(dict(
            compartment=compartment, score=score, median_initial=initial.median(),
            median_early=early.median(), median_late=late.median(), n_initial=len(initial),
            n_early=len(early), n_late=len(late),
            delta_early=cliffs_delta(early.values, initial.values),
            p_early=stats.mannwhitneyu(early, initial).pvalue,
            delta_late=cliffs_delta(late.values, initial.values) if len(late) else np.nan,
            p_late=stats.mannwhitneyu(late, initial).pvalue if len(late) else np.nan))
effects = pd.DataFrame(rows)
effects.to_csv(results_path(OUT, "ctexpr_effects.csv"), index=False)

# --- within-patient pairs on spots -------------------------------------------------
rows = []
for patient, frame in sec.groupby("patient"):
    initial_sections = frame[frame.group == INITIAL].Sample_ID.tolist()
    early_sections = frame[frame.group == EARLY].Sample_ID.tolist()
    if not initial_sections or not early_sections:
        continue
    reference = initial_sections[0]
    for compartment in ["neurons", "all"]:
        before = spots[(spots.Sample_ID == reference) & (spots.compartment == compartment)]
        for sid in early_sections:
            after = spots[(spots.Sample_ID == sid) & (spots.compartment == compartment)]
            if len(before) < MIN_SPOTS or len(after) < MIN_SPOTS:
                continue
            for score in [s for s in PAIR_SCORES if s in spots]:
                a, b = after[score].dropna(), before[score].dropna()
                rows.append(dict(patient=patient, compartment=compartment, initial=reference,
                                 recurrence=sid, score=score, n_initial=len(before),
                                 n_rec=len(after), median_initial=b.median(),
                                 median_rec=a.median(), delta=cliffs_delta(a.values, b.values),
                                 p=stats.mannwhitneyu(a, b).pvalue))
pd.DataFrame(rows).to_csv(results_path(OUT, "ctexpr_pairs.csv"), index=False)

missing = sorted(set(sum((v for k, v in PANELS.items() if not k.endswith("hallmark")), []))
                 - set(genes))
print(f"\nsections split: {sections.Sample_ID.nunique()}; panel genes in the model: "
      + "; ".join(f"{k} {len(v)}/{len(PANELS[k])}" for k, v in panels.items()))
print(f"missing from the model gene set: {', '.join(missing)}")
print(f"\nneuron-specific scores, {EARLY} and {LATE} vs {INITIAL}:")
for row in effects[effects.compartment == "neurons"].itertuples():
    print(f"- {row.score}: initial {row.median_initial:.3f} (n={row.n_initial}), "
          f"early {row.median_early:.3f} (n={row.n_early}), "
          f"late {row.median_late:.3f} (n={row.n_late}); "
          f"early d={row.delta_early:+.2f} p={row.p_early:.2g}")
print("\nlactate transporters by compartment (median of section values):")
print(sections.groupby("compartment")[["SLC16A7", "SLC16A1", "SLC16A3", "det_SLC16A7",
                                       "lactate_metabolism", "injury", "activity",
                                       "oxphos_hallmark"]].median().round(3).to_string())
