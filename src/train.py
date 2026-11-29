"""Train and compare rent models, then save the best one to models/model.joblib.

Run from the repo root:

    python src/train.py

Protocol (random_state=42 everywhere):

1. Clean data/rent.csv with the step 2 rules only (no outlier trim).
2. Hold out 20% as a test set. It is never trimmed and never used for choices.
3. On the other 80%, run 5-fold CV. In each fold the outlier trim is fitted
   and applied to the training part only; the validation part is scored as
   it is. Every model and trim setting uses the same folds.
4. Pick the (model, trim k) with the lowest mean median absolute % error.
5. Refit that choice on the full 80% and score it once on the holdout.
6. Refit on all rows and save.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"

SEED = 42
TEST_SIZE = 0.2
N_FOLDS = 5
TRIM_GRID: list[float | None] = [1.5, 2.0, 3.0, None]

CATEGORICAL = ["Property_Type", "Area"]
NUMERIC = ["No_of_Bedrooms"]
FLOOR_AREA = ["Floor_area_sqm"]

# Categories seen fewer than this many times in the training data are
# merged into one 'infrequent' column. Unseen areas map to it too.
MIN_FREQUENCY = 20


# ---------------------------------------------------------------- models

class MedianBaseline(BaseEstimator, RegressorMixin):
    """Median training price of the listing's Area x Property_Type group.
    Falls back to the type median, then the overall median."""

    def fit(self, X, y):
        d = X[CATEGORICAL].assign(y=np.asarray(y))
        self.group_ = d.groupby(CATEGORICAL)["y"].median()
        self.type_ = d.groupby("Property_Type")["y"].median()
        self.all_ = float(d["y"].median())
        return self

    def predict(self, X):
        keys = list(zip(X["Property_Type"], X["Area"]))
        g = self.group_.reindex(pd.MultiIndex.from_tuples(keys, names=CATEGORICAL)).to_numpy()
        t = self.type_.reindex(X["Property_Type"]).to_numpy()
        return np.where(np.isnan(g), np.where(np.isnan(t), self.all_, t), g)


class OldApproach(BaseEstimator, RegressorMixin):
    """The notebook's recipe: pd.get_dummies(drop_first=True) on type and
    area, bedrooms as is, a default RandomForestRegressor on raw price."""

    def fit(self, X, y):
        dummies = pd.get_dummies(X[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True)
        self.columns_ = dummies.columns
        self.model_ = RandomForestRegressor(random_state=SEED).fit(dummies, y)
        return self

    def predict(self, X):
        dummies = pd.get_dummies(X[NUMERIC + CATEGORICAL], columns=CATEGORICAL)
        return self.model_.predict(dummies.reindex(columns=self.columns_, fill_value=0))


def make_pipeline(model, floor_area: bool = False) -> TransformedTargetRegressor:
    """ColumnTransformer + model, trained on log1p(price).

    TransformedTargetRegressor applies log1p to the target when fitting and
    expm1 to predictions, so .predict() returns naira.
    """
    transformers = [
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=MIN_FREQUENCY, sparse_output=False), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ]
    if floor_area:
        # log1p(sqm), with 0 plus a missing flag where the listing has no size
        transformers.append(("floor", Pipeline([
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True,
                                     keep_empty_features=True)),
        ]), FLOOR_AREA))
    pipe = Pipeline([("prep", ColumnTransformer(transformers)), ("model", model)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def rf() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)


def lgbm() -> LGBMRegressor:
    return LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                         min_child_samples=20, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, random_state=SEED, verbose=-1)


def candidates() -> dict[str, BaseEstimator]:
    return {
        "baseline_median": MedianBaseline(),
        "old_rf": OldApproach(),
        "pipeline_rf": make_pipeline(rf()),
        "pipeline_lgbm": make_pipeline(lgbm()),
        "pipeline_rf_floor": make_pipeline(rf(), floor_area=True),
        "pipeline_lgbm_floor": make_pipeline(lgbm(), floor_area=True),
    }


def features_for(name: str) -> list[str]:
    return NUMERIC + CATEGORICAL + (FLOOR_AREA if name.endswith("_floor") else [])


# ---------------------------------------------------------------- scoring

def metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "r2": r2_score(y_true, y_pred),
        "r2_log": r2_score(np.log1p(y_true), np.log1p(np.clip(y_pred, 0, None))),
        "mae": mean_absolute_error(y_true, y_pred),
        "mdape": float(np.median(np.abs(y_pred - y_true) / y_true)) * 100,
    }


def segments(df: pd.DataFrame) -> dict[str, np.ndarray]:
    commercial = df["Property_Type"].isin(clean.COMMERCIAL_TYPES).to_numpy()
    return {"all": np.ones(len(df), bool), "homes": ~commercial, "commercial": commercial}


def trim_train(train: pd.DataFrame, k: float | None) -> pd.DataFrame:
    """The outlier trim, fitted on and applied to training rows only."""
    if k is None:
        return train
    kept, _ = clean.trim_outliers(train, k=k)
    return kept


def fit_and_score(est, name: str, train: pd.DataFrame, test: pd.DataFrame,
                  k: float | None) -> tuple[BaseEstimator, list[dict]]:
    train = trim_train(train, k)
    cols = features_for(name)
    model = clone(est).fit(train[cols], train["Price"])
    pred = model.predict(test[cols])
    rows = []
    for seg, mask in segments(test).items():
        if mask.sum() < 2:  # R2 needs at least 2 rows
            continue
        rows.append({"model": name, "trim_k": k, "segment": seg, "n_train": len(train),
                     "n_test": int(mask.sum()), **metrics(test["Price"][mask], pred[mask])})
    return model, rows


def cross_validate(dev: pd.DataFrame, models: dict, trim_grid=TRIM_GRID,
                   n_folds: int = N_FOLDS) -> pd.DataFrame:
    folds = list(KFold(n_folds, shuffle=True, random_state=SEED).split(dev))
    rows = []
    for k in trim_grid:
        for name, est in models.items():
            for i, (tr, va) in enumerate(folds):
                _, r = fit_and_score(est, name, dev.iloc[tr], dev.iloc[va], k)
                rows += [{**x, "fold": i} for x in r]
    return pd.DataFrame(rows)


def summarise(cv: pd.DataFrame) -> pd.DataFrame:
    """Mean and std across folds for each model, trim k and segment."""
    cv = cv.assign(trim_k=cv["trim_k"].map(lambda k: "none" if pd.isna(k) else f"{k:g}"))
    g = cv.groupby(["model", "trim_k", "segment"])[["r2", "r2_log", "mae", "mdape"]]
    out = g.agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()


def pick_best(summary: pd.DataFrame) -> tuple[str, float | None]:
    overall = summary[summary["segment"] == "all"].sort_values("mdape_mean")
    best = overall.iloc[0]
    k = None if best["trim_k"] == "none" else float(best["trim_k"])
    return best["model"], k


def fmt(summary: pd.DataFrame) -> pd.DataFrame:
    s = summary.copy()
    s["R2"] = s.apply(lambda r: f"{r.r2_mean:.3f} ± {r.r2_std:.3f}", axis=1)
    s["R2 (log)"] = s.apply(lambda r: f"{r.r2_log_mean:.3f} ± {r.r2_log_std:.3f}", axis=1)
    s["MAE (N)"] = s.apply(lambda r: f"{r.mae_mean:,.0f} ± {r.mae_std:,.0f}", axis=1)
    s["MdAPE %"] = s.apply(lambda r: f"{r.mdape_mean:.1f} ± {r.mdape_std:.1f}", axis=1)
    return s[["model", "trim_k", "segment", "R2", "R2 (log)", "MAE (N)", "MdAPE %"]]


# ---------------------------------------------------------------- main

def load_data(path: Path = clean.RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"{path} not found. See the Kaggle dataset in the README.")
    df, _ = clean.clean(pd.read_csv(path), trim_k=None)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    pd.set_option("display.width", 200)

    df = load_data()
    dev, holdout = train_test_split(df, test_size=TEST_SIZE, random_state=SEED)
    print(f"rows: {len(df):,} (step 2 cleaning, untrimmed)  dev: {len(dev):,}  holdout: {len(holdout):,}")

    models = candidates()
    summary = summarise(cross_validate(dev, models))

    # Each model at its own best trim k, so the comparison is fair to each
    overall = summary[summary["segment"] == "all"]
    best_k = overall.loc[overall.groupby("model")["mdape_mean"].idxmin(), ["model", "trim_k"]]
    per_model = summary.merge(best_k, on=["model", "trim_k"])
    order = {s: i for i, s in enumerate(["all", "homes", "commercial"])}
    per_model = per_model.sort_values(["segment", "mdape_mean"], key=lambda c: c.map(order) if c.name == "segment" else c)

    print(f"\n5-fold CV on dev, each model at its best trim k (mean ± std over folds)")
    print(fmt(per_model).to_string(index=False))

    print("\nMdAPE % by trim k (overall segment, mean over folds)")
    print(overall.pivot(index="model", columns="trim_k", values="mdape_mean").round(2).to_string())

    name, k = pick_best(summary)
    print(f"\nbest: {name}, trim k = {k}")

    # Holdout: every model at its best k, refit on all of dev
    holdout_rows = []
    for _, row in best_k.iterrows():
        kk = None if row.trim_k == "none" else float(row.trim_k)
        _, r = fit_and_score(models[row.model], row.model, dev, holdout, kk)
        holdout_rows += r
    hold = pd.DataFrame(holdout_rows)
    hold["trim_k"] = hold["trim_k"].map(lambda v: "none" if pd.isna(v) else f"{v:g}")
    hold_fmt = hold.assign(R2=hold.r2.round(3), R2_log=hold.r2_log.round(3),
                           MAE=hold.mae.map("{:,.0f}".format), MdAPE=hold.mdape.round(1))
    print(f"\nholdout ({len(holdout):,} rows, untrimmed), models refit on all dev rows")
    print(hold_fmt[["model", "trim_k", "segment", "n_test", "R2", "R2_log", "MAE", "MdAPE"]]
          .sort_values(["segment", "MdAPE"], key=lambda c: c.map(order) if c.name == "segment" else c)
          .to_string(index=False))

    # Final model on every row, trimmed with the chosen k
    full = trim_train(df, k)
    final = clone(models[name]).fit(full[features_for(name)], full["Price"])

    bundle = {
        "model": final,
        "model_name": name,
        "features": features_for(name),
        "trim_k": k,
        "min_frequency": MIN_FREQUENCY,
        "n_train_rows": len(full),
        "trained_on": date.today().isoformat(),
        "versions": {"sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "cv_summary": summary,
        "holdout": hold,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)
    size_mb = args.output.stat().st_size / 1e6
    print(f"\nsaved {name} (trim k={k}, {len(full):,} rows) to {args.output} ({size_mb:.1f} MB)")
    print(json.dumps(bundle["versions"]))


if __name__ == "__main__":
    main()
