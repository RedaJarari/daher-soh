"""Build the frozen validation splits: splits.json at the repo root.

Run once: python src/make_splits.py
Deterministic: same train.parquet + same seed -> same splits.json.

Cells are grouped by operating condition, because replicate cells run under the same
condition are near-twins (~0.6 SoH pts apart vs ~6.9 for random pairs). A whole group
always stays on the same side of a split.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
SEED = 2026
N_FOLDS = 5
SEALED_FRACTION = 0.15
# Largest threshold at which no group exceeds 3 cells (the KIT design runs 3 cells per condition).
GROUP_THRESHOLD = 0.5
CONDITION_FEATURES = ["t_mean", "soc_mean", "soc_std", "i_rms", "duration_hours", "rest_fraction", "v_mean"]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def condition_groups(df):
    """Cluster cells by the median of their operating-condition features, within each domain."""
    cells = df.groupby("cell_id").agg(
        domain=("domain_id", "first"), **{f: (f, "median") for f in CONDITION_FEATURES}
    )
    z = (cells[CONDITION_FEATURES] - cells[CONDITION_FEATURES].mean()) / cells[CONDITION_FEATURES].std()
    group = pd.Series(index=cells.index, dtype=object)
    for domain, members in cells.groupby("domain"):
        labels = (
            fcluster(linkage(z.loc[members.index].values, "complete"), GROUP_THRESHOLD, "distance")
            if len(members) > 1 else [1]
        )
        group[members.index] = [f"{domain}/g{label:02d}" for label in labels]
    return cells["domain"], group


def main():
    data = ROOT / "train.parquet"
    df = pd.read_parquet(data)
    domain, group = condition_groups(df)
    rng = np.random.default_rng(SEED)

    # Sealed: ~15% of the condition groups of each domain (at least one), never used before a submission.
    sealed = []
    for d in sorted(domain.unique()):
        groups_d = sorted(group[domain == d].unique())
        n = max(1, round(SEALED_FRACTION * len(groups_d)))
        chosen = rng.choice(groups_d, size=n, replace=False)
        sealed += sorted(group.index[group.isin(chosen)])
    rest = group.index.difference(sealed).sort_values()

    # CV: 5 folds on the remaining cells, grouped by condition, balanced across domains.
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    cv = {
        f"fold_{k}": sorted(rest[val])
        for k, (_, val) in enumerate(splitter.split(rest, domain[rest], group[rest]))
    }

    # LODO: hold out each domain in turn (sealed cells excluded).
    lodo = {d: sorted(c for c in rest if domain[c] == d) for d in sorted(domain.unique())}

    splits = {
        "version": 1,
        "data_sha256": fingerprint(data),
        "seed": SEED,
        "grouping": "condition",
        "group_threshold": GROUP_THRESHOLD,
        "sealed": sealed,
        "cv": cv,
        "lodo": lodo,
        "groups": {c: group[c] for c in sorted(group.index)},
    }
    (ROOT / "splits.json").write_text(json.dumps(splits, indent=1) + "\n", encoding="utf-8")

    short = lambda d: d.split("_")[-1][:4]
    print(f"{len(group)} cells, {group.nunique()} condition groups -> splits.json")
    print(f"sealed: {len(sealed)} cells, {group[sealed].nunique()} groups, by domain "
          f"{domain[sealed].map(short).value_counts().to_dict()}")
    for name, cells in cv.items():
        print(f"{name}: {len(cells)} cells, by domain {domain[cells].map(short).value_counts().to_dict()}")
    for d, cells in lodo.items():
        print(f"lodo {short(d)}: {len(cells)} cells")


if __name__ == "__main__":
    main()
