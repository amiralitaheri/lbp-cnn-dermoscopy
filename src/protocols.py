"""Alternative fold tables for the follow-up experiments. Each table has one row per training/test
item with columns src (row in ham.csv), y, fold, inner_val_0..4, and is written once to data/prepared.

  rep1      second lesion-grouped 5-fold CV (different seed), for equivalence tests
  image     leaky: image-level stratified 5-fold split, so images of one lesion fall in train and test
  image_os  leaky: minority classes oversampled (copied) to the majority count BEFORE an image-level
            split, as in several hybrid papers, so copies of a training image appear in the test fold
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from common import PREP

SEED = 42   # as in prepare.py

_T: dict[str, pd.DataFrame] = {}


def _build(name: str) -> pd.DataFrame:
    ham = pd.read_csv(PREP / "ham.csv")
    if name == "rep1":
        df = pd.DataFrame({"src": np.arange(len(ham)), "y": ham.y.values, "g": ham.lesion_id.values})
        outer, seed = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 1), SEED + 1
        grouped = True
    elif name in ("image", "image_os"):
        src = np.arange(len(ham))
        if name == "image_os":
            rng = np.random.default_rng(SEED)
            counts = np.bincount(ham.y.values)
            extra = [rng.choice(np.where(ham.y.values == c)[0], counts.max() - counts[c], replace=True)
                     for c in range(len(counts))]
            src = np.concatenate([src, *extra])
        df = pd.DataFrame({"src": src, "y": ham.y.values[src]})
        df["g"] = np.arange(len(df))
        outer, seed, grouped = StratifiedKFold(5, shuffle=True, random_state=SEED), SEED, False
    else:
        raise ValueError(name)
    df["fold"] = -1
    for k, (_, te) in enumerate(outer.split(df, df.y, df.g)):
        df.loc[te, "fold"] = k
    for k in range(5):
        col = f"inner_val_{k}"
        df[col] = False
        tr = df.index[df.fold != k]
        inner = (StratifiedGroupKFold if grouped else StratifiedKFold)(10, shuffle=True, random_state=seed + k)
        _, va = next(inner.split(df.loc[tr], df.y[tr], df.g[tr]))
        df.loc[tr[va], col] = True
    if grouped:
        assert df.groupby("g").fold.nunique().max() == 1
    return df.drop(columns="g")


def fold_table(name: str) -> pd.DataFrame:
    if name not in _T:
        f = PREP / f"ham_folds_{name}.csv"
        if not f.exists():
            tmp = f.with_suffix(".tmp")
            _build(name).to_csv(tmp, index=False)
            tmp.replace(f)
        _T[name] = pd.read_csv(f)
    return _T[name]


if __name__ == "__main__":
    ham = pd.read_csv(PREP / "ham.csv")
    for n in ("rep1", "image", "image_os"):
        t = fold_table(n)
        te0 = t[t.fold == 0]
        tr0 = t[(t.fold != 0)]
        les_tr = set(ham.lesion_id.values[tr0.src])
        shared = np.isin(ham.lesion_id.values[te0.src], list(les_tr)).mean()
        same = np.isin(te0.src, tr0.src).mean()
        print(f"{n}: rows {len(t)}, fold0 test {len(te0)}, test items whose lesion is in train {shared:.1%}, "
              f"test items whose exact image is in train {same:.1%}")
