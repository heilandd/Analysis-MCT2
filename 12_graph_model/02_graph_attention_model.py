"""Trains the graph attention network with a regression and a status head on the spatial
subgraphs, evaluates it under patient-grouped cross-validation and compares it with the
sequencing-reference baseline.

The architecture carries an adversarial patient discriminator on the pooled subgraph
representation. The published cross-validation was run without it (USE_DISCRIMINATOR = False):
with one fold per patient the discriminator has no held-out patient to align to.

Inputs:
    visium_cohort         scVI latent of every spot (obsm/X_scVI)
    visium_assay_strata   assay and reference transcriptome per section (Sample_ID, assay,
        reference = number of genes of the reference used for that section)
    results/graph_model/subgraph_metadata.csv, subgraph_nodes.csv.gz, subgraph_edges.csv.gz
        written by 01_subgraph_construction.py
Outputs:
    results/graph_model/cv_subgraphs.csv        held-out prediction per subgraph and fold
    results/graph_model/cv_sections.csv         section-level medians of the held-out prediction
    results/graph_model/cv_summary.csv          held-out metrics of the cross-validation
    results/graph_model/baseline_comparison.csv model against the reference-only baselines
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool

HIDDEN = 50
HEADS = 5
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
N_FOLDS = 5
USE_DISCRIMINATOR = False
DISCRIMINATOR_HIDDEN = 32
DISCRIMINATOR_LR = 1e-3
# poly-A sections were quantified against the full reference; the number of genes of the
# reference is the stratum the baseline below uses
POLYA_REFERENCE_GENES = 36601
SEED = 0


class Encoder(nn.Module):
    """Two graph attention layers with layer norm, dropout and mean pooling per subgraph."""

    def __init__(self, n_features, hidden):
        super().__init__()
        per_head = hidden // HEADS
        self.conv1 = GATConv(n_features, per_head, heads=HEADS, edge_dim=1)
        self.conv2 = GATConv(per_head * HEADS, per_head, heads=HEADS, edge_dim=1)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(0.5)
        self.merge = nn.Linear(hidden, hidden)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.dropout(self.norm1(F.leaky_relu(self.conv1(x, edge_index, edge_attr))))
        x = self.dropout(self.norm2(F.leaky_relu(self.conv2(x, edge_index, edge_attr))))
        x = F.leaky_relu(self.merge(x))
        return global_mean_pool(x, batch)


class Net(nn.Module):
    """Encoder with a time-regression head and a recurrence-status head."""

    def __init__(self, n_features, hidden):
        super().__init__()
        self.encoder = Encoder(n_features, hidden)
        self.regression = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.4),
            nn.LayerNorm(hidden), nn.Linear(hidden, 1),
        )
        self.status = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.5), nn.Linear(hidden, 2),
        )

    def forward(self, data):
        h = self.encoder(data.x, data.edge_index, data.edge_attr, data.batch)
        return self.regression(h).squeeze(1), self.status(h), h


class Discriminator(nn.Module):
    """Predicts the patient of origin from the pooled subgraph representation."""

    def __init__(self, input_size, hidden_size, n_patients):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, n_patients)

    def forward(self, x):
        return F.log_softmax(self.fc2(F.relu(self.fc1(x))), dim=1)


def read_latent(path):
    """scVI latent of every spot."""
    with h5py.File(path) as f:
        return f["obsm"]["X_scVI"][:].astype(np.float32)


def read_section_latent(path):
    """Mean scVI latent per section, used by the logistic baseline."""
    with h5py.File(path) as f:
        latent = f["obsm"]["X_scVI"][:]
        batch = f["obs"]["batch_ID"]
        section = batch["categories"][:].astype(str)[batch["codes"][:]]
    return pd.DataFrame(latent).groupby(section).mean()


def build_graphs(latent, meta, nodes, edges):
    """One PyG graph per subgraph, in the order of the metadata table."""
    node_groups = {k: v for k, v in nodes.groupby("subgraph")}
    edge_groups = {k: v for k, v in edges.groupby("subgraph")}
    patients = {p: i for i, p in enumerate(sorted(meta.patient.unique()))}
    graphs = []
    for row in meta.itertuples():
        spots = node_groups[row.subgraph].sort_values("local_index").spot_index.values
        e = edge_groups[row.subgraph]
        edge_index = np.concatenate([
            np.stack([e.source.values, e.target.values]),
            np.stack([e.target.values, e.source.values]),
        ], axis=1)
        edge_attr = np.concatenate([e.distance.values, e.distance.values]).astype(np.float32)
        graphs.append(Data(
            x=torch.tensor(latent[spots]),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            edge_attr=torch.tensor(edge_attr[:, None]),
            y_time=torch.tensor([np.log1p(row.days)], dtype=torch.float),
            y_status=torch.tensor([row.status], dtype=torch.long),
            y_patient=torch.tensor([patients[row.patient]], dtype=torch.long),
        ))
        graphs[-1].subgraph_id = row.subgraph
    return graphs, len(patients)


def train_predict(graphs, train_idx, test_idx, n_patients, tag):
    """Train on the given subgraphs and predict every held-out subgraph."""
    model = Net(graphs[0].x.shape[1], HIDDEN)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                 weight_decay=WEIGHT_DECAY)
    discriminator = optimiser_d = None
    if USE_DISCRIMINATOR:
        discriminator = Discriminator(HIDDEN, DISCRIMINATOR_HIDDEN, n_patients)
        optimiser_d = torch.optim.Adam(discriminator.parameters(), lr=DISCRIMINATOR_LR)
    train_loader = DataLoader([graphs[i] for i in train_idx], batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader([graphs[i] for i in test_idx], batch_size=256)
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for data in train_loader:
            optimiser.zero_grad()
            time, status, _ = model(data)
            loss = (F.huber_loss(time, data.y_time, delta=1.0)
                    + F.cross_entropy(status, data.y_status))
            loss.backward()
            optimiser.step()
            total += loss.item()
            if USE_DISCRIMINATOR:
                optimiser_d.zero_grad()
                _, _, h = model(data)
                F.nll_loss(discriminator(h.detach()), data.y_patient).backward()
                optimiser_d.step()
                optimiser.zero_grad()
                _, _, h = model(data)
                (-F.nll_loss(discriminator(h), data.y_patient)).backward()
                optimiser.step()
        if epoch % 10 == 9:
            print(f"  {tag} epoch {epoch + 1} loss {total / len(train_loader):.3f}", flush=True)
    model.eval()
    predictions = []
    with torch.no_grad():
        for data in test_loader:
            time, status, _ = model(data)
            p = torch.softmax(status, 1)[:, 1]
            predictions += list(zip(data.subgraph_id, time.numpy(), p.numpy()))
    return pd.DataFrame(predictions, columns=["subgraph", "pred_logtime", "p_recurrent"])


def cross_validate(graphs, meta, n_patients):
    """Five patient-grouped folds plus leave-one-patient-out for the early re-resections."""
    folds = []
    splitter = GroupKFold(n_splits=N_FOLDS)
    for k, (train_idx, test_idx) in enumerate(splitter.split(meta, groups=meta.patient)):
        fold = train_predict(graphs, train_idx, test_idx, n_patients, f"fold{k}")
        fold["fold"] = f"cv{k}"
        folds.append(fold)
        held_out = sorted(meta.patient.iloc[test_idx].unique())
        print(f"fold {k} done, held-out patients: {held_out}", flush=True)
    early = sorted(meta.patient[meta.group.str.startswith("early")].unique())
    for patient in early:
        test_idx = np.where(meta.patient == patient)[0]
        train_idx = np.where(meta.patient != patient)[0]
        fold = train_predict(graphs, train_idx, test_idx, n_patients, f"lopo{patient}")
        fold["fold"] = f"lopo_{patient}"
        folds.append(fold)
        print(f"leave-one-patient-out {patient} done", flush=True)
    return pd.concat(folds).merge(meta, on="subgraph")


def section_table(predictions):
    """Median held-out prediction per section, from the grouped folds and from the LOPO folds."""
    grouped = predictions[predictions.fold.str.startswith("cv")]
    sections = grouped.groupby("Sample_ID").agg(
        patient=("patient", "first"), group=("group", "first"), days=("days", "first"),
        n=("subgraph", "size"), pred_logtime=("pred_logtime", "median"),
        pred_days=("pred_logtime", lambda x: np.expm1(np.median(x))),
        p_recurrent=("p_recurrent", "median"),
        frac_called_recurrent=("p_recurrent", lambda x: (x > 0.5).mean()),
    ).reset_index()
    lopo = predictions[predictions.fold.str.startswith("lopo")].groupby("Sample_ID").agg(
        lopo_pred_days=("pred_logtime", lambda x: np.expm1(np.median(x))),
        lopo_p_recurrent=("p_recurrent", "median"),
    ).reset_index()
    return sections.merge(lopo, on="Sample_ID", how="left")


def cv_metrics(sections):
    """Held-out discrimination, group medians and the rank correlation with real time."""
    y = (sections.days > 0).astype(int)
    called = (sections.p_recurrent > 0.5).astype(int)
    rows = [
        {"metric": "status_AUC_sections", "value": roc_auc_score(y, sections.p_recurrent)},
        {"metric": "status_accuracy_at_0.5", "value": (called == y).mean()},
        {"metric": "n_sections", "value": float(len(sections))},
    ]
    for group, x in sections.groupby("group"):
        rows += [
            {"metric": f"n_sections[{group}]", "value": float(len(x))},
            {"metric": f"median_pred_days[{group}]", "value": x.pred_days.median()},
            {"metric": f"median_p_recurrent[{group}]", "value": x.p_recurrent.median()},
        ]
    rho, p = stats.spearmanr(sections.pred_logtime, sections.days)
    rows += [{"metric": "spearman_rho_pred_vs_days", "value": rho},
             {"metric": "spearman_p_pred_vs_days", "value": p}]
    recurrent = sections[sections.days > 0]
    rho_r, p_r = stats.spearmanr(recurrent.pred_logtime, recurrent.days)
    rows += [{"metric": "spearman_rho_reresections", "value": rho_r},
             {"metric": "spearman_p_reresections", "value": p_r}]
    early = sections[sections.group.str.startswith("early")]
    initial = sections[sections.group == "initial"]
    late = sections[sections.group.str.startswith("late")]
    rows += [
        {"metric": "mwu_p_early_vs_initial",
         "value": stats.mannwhitneyu(early.pred_logtime, initial.pred_logtime).pvalue},
        {"metric": "mwu_p_early_vs_late",
         "value": stats.mannwhitneyu(early.pred_logtime, late.pred_logtime).pvalue},
        {"metric": "mwu_p_late_vs_initial",
         "value": stats.mannwhitneyu(late.pred_logtime, initial.pred_logtime).pvalue},
    ]
    return pd.DataFrame(rows)


def baseline_comparison(sections, section_latent):
    """The model against the sequencing reference alone and against the section-mean latent."""
    strata = pd.read_csv(data_path("visium_assay_strata"))
    merged = sections.merge(strata, on="Sample_ID")
    y_status = (merged.days > 0).astype(int)
    y_early = merged.group.str.startswith("early").astype(int)
    polya = (merged.reference == POLYA_REFERENCE_GENES).astype(int)
    rows = [
        {"target": "status", "predictor": "graph model P(recurrent)",
         "AUC": roc_auc_score(y_status, merged.p_recurrent)},
        {"target": "status", "predictor": "sequencing reference alone",
         "AUC": roc_auc_score(y_status, polya)},
        {"target": "early vs rest", "predictor": "graph model predicted log time",
         "AUC": roc_auc_score(y_early, merged.pred_logtime)},
        {"target": "early vs rest", "predictor": "sequencing reference alone",
         "AUC": roc_auc_score(y_early, polya)},
    ]
    section_latent = section_latent.loc[section_latent.index.isin(merged.Sample_ID)]
    aligned = merged.set_index("Sample_ID").loc[section_latent.index].reset_index()
    x = section_latent.values
    groups = aligned.patient.values
    for target, y in (("status", (aligned.days > 0).astype(int).values),
                      ("early vs rest", aligned.group.str.startswith("early").astype(int).values)):
        p = cross_val_predict(LogisticRegression(max_iter=2000, C=0.5), x, y, groups=groups,
                              cv=GroupKFold(N_FOLDS), method="predict_proba")[:, 1]
        rows.append({"target": target, "predictor": "logistic on section-mean latent",
                     "AUC": roc_auc_score(y, p)})
    initial = merged[merged.group == "initial"]
    a = initial[initial.reference == POLYA_REFERENCE_GENES].p_recurrent
    b = initial[initial.reference != POLYA_REFERENCE_GENES].p_recurrent
    rows.append({"target": "status", "predictor": "initial sections, P(recurrent) by reference",
                 "AUC": np.nan, "median_polya": a.median(), "median_other": b.median(),
                 "n_polya": len(a), "n_other": len(b),
                 "mwu_p": stats.mannwhitneyu(a, b).pvalue})
    return pd.DataFrame(rows)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    cohort = data_path("visium_cohort")
    meta = pd.read_csv(results_path("graph_model", "subgraph_metadata.csv"))
    nodes = pd.read_csv(results_path("graph_model", "subgraph_nodes.csv.gz"))
    edges = pd.read_csv(results_path("graph_model", "subgraph_edges.csv.gz"))
    graphs, n_patients = build_graphs(read_latent(cohort), meta, nodes, edges)
    print(f"{len(graphs)} subgraphs, {n_patients} patients, "
          f"{graphs[0].x.shape[1]} latent dimensions", flush=True)

    predictions = cross_validate(graphs, meta, n_patients)
    predictions.to_csv(results_path("graph_model", "cv_subgraphs.csv"), index=False)
    sections = section_table(predictions)
    sections.to_csv(results_path("graph_model", "cv_sections.csv"), index=False)

    metrics = cv_metrics(sections)
    metrics.to_csv(results_path("graph_model", "cv_summary.csv"), index=False)
    baselines = baseline_comparison(sections, read_section_latent(cohort))
    baselines.to_csv(results_path("graph_model", "baseline_comparison.csv"), index=False)

    print("\nheld-out cross-validation:")
    print(metrics.round(4).to_string(index=False))
    print("\nbaselines:")
    print(baselines.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
