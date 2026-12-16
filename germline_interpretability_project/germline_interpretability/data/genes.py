"""Recover gene carrier membership in the model's saved label-vector order."""

import numpy as np
import pandas as pd
from germline_ablation.config.constants import GENE_NAMES
from germline_ablation.data.labels import make_gene_label


def read_gene_membership(path, holdouts, genes, target_genes=None):
    """Rebuild saved binary labels from the model's effective target panel."""
    if list(genes) != list(GENE_NAMES):
        raise ValueError("Saved gene order differs from the training label parser.")
    target_genes = list(genes if target_genes is None else target_genes)
    if not target_genes:
        raise ValueError("The model target panel must contain at least one gene.")
    if len(target_genes) != len(set(target_genes)):
        raise ValueError("The model target panel contains duplicate genes.")
    unknown = set(target_genes) - set(genes)
    if unknown:
        raise ValueError(f"Model target genes are absent from the saved label vector: {sorted(unknown)}")
    target_indices = [genes.index(gene) for gene in target_genes]
    subjects = pd.concat(holdouts.values(), ignore_index=True)[["subject_id", "label"]]
    entries = pd.read_csv(path, usecols=["s", "gene_symbols", "label"])
    entries = entries[entries.s.isin(subjects.subject_id)].copy()
    if entries.s.duplicated().any():
        raise ValueError("Duplicate analyzed patient IDs in the entries table.")
    if set(entries.s.astype(int)) != set(subjects.subject_id.astype(int)):
        raise ValueError("Entries table is missing saved analysis patients.")
    empty = entries.gene_symbols.fillna("").astype(str).str.strip().isin(["", "[]"])
    entries.loc[empty, "label"] = None
    all_vectors = np.stack([make_gene_label(value) for value in entries.label])
    if not np.isin(all_vectors, [0, 1]).all():
        raise ValueError("Nonbinary gene carrier labels.")
    vectors = all_vectors[:, target_indices]
    frame = pd.DataFrame(vectors.astype(int), columns=target_genes)
    frame.insert(0, "subject_id", entries.s.astype(int).to_numpy())
    frame["label"] = vectors.any(axis=1).astype(int)
    checked = subjects.merge(frame, on="subject_id", suffixes=("_saved", "_entries"), validate="one_to_one")
    if not checked.label_saved.eq(checked.label_entries).all():
        raise ValueError(
            "Entries-table carrier labels disagree with the saved split labels for target panel: "
            + ", ".join(target_genes)
            + "."
        )
    return frame
