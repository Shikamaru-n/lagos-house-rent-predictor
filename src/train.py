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
REPORTS_DIR = ROOT / "reports"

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

# The app's rough price range: these percentiles of out-of-fold errors.
RANGE_PERCENTILES = (10, 90)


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


def oof_log_errors(dev: pd.DataFrame, est, name: str, k: float | None,
                   n_folds: int = N_FOLDS) -> np.ndarray:
    """log(actual / predicted) for every dev row, each predicted by a model
    that didn't see it. Same folds and per-fold trim as cross_validate()."""
    cols = features_for(name)
    errors = np.empty(len(dev))
    for tr, va in KFold(n_folds, shuffle=True, random_state=SEED).split(dev):
        train = trim_train(dev.iloc[tr], k)
        model = clone(est).fit(train[cols], train["Price"])
        val = dev.iloc[va]
        errors[va] = np.log(val["Price"].to_numpy()) - np.log(model.predict(val[cols]))
    return errors


def error_range(dev: pd.DataFrame, errors: np.ndarray,
                percentiles=RANGE_PERCENTILES) -> dict[str, tuple[float, float]]:
    """Multipliers for a rough price range, per segment.

    The 10th and 90th percentile of out-of-fold log(actual / predicted),
    as ratios. A home estimate of N1m with ratios (0.6, 1.7) gives a range
    of N600k to N1.7m. Computed from dev rows only, never the holdout.
    """
    seg = segments(dev)
    return {s: tuple(float(v) for v in np.exp(np.percentile(errors[seg[s]], percentiles)))
            for s in ("homes", "commercial")}


def range_coverage(test: pd.DataFrame, pred: np.ndarray,
                   ranges: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Share of test rows whose actual price falls inside the range."""
    commercial = segments(test)["commercial"]
    lo = pred * np.where(commercial, ranges["commercial"][0], ranges["homes"][0])
    hi = pred * np.where(commercial, ranges["commercial"][1], ranges["homes"][1])
    y = test["Price"].to_numpy()
    inside = (y >= lo) & (y <= hi)
    rows = []
    for s, mask in segments(test).items():
        rows.append({"segment": s, "n_test": int(mask.sum()),
                     "coverage_pct": float(inside[mask].mean() * 100)})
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


def fmt(summary: pd.DataFrame, currency: str = "N") -> pd.DataFrame:
    """Mean ± std strings. currency is 'N' for the console, '₦' for markdown."""
    s = summary.copy()
    mae = f"MAE ({currency})"
    s["R2"] = s.apply(lambda r: f"{r.r2_mean:.3f} ± {r.r2_std:.3f}", axis=1)
    s["R2 (log)"] = s.apply(lambda r: f"{r.r2_log_mean:.3f} ± {r.r2_log_std:.3f}", axis=1)
    s[mae] = s.apply(lambda r: f"{r.mae_mean:,.0f} ± {r.mae_std:,.0f}", axis=1)
    s["MdAPE %"] = s.apply(lambda r: f"{r.mdape_mean:.1f} ± {r.mdape_std:.1f}", axis=1)
    return s[["model", "trim_k", "segment", "R2", "R2 (log)", mae, "MdAPE %"]]


# ---------------------------------------------------------------- main

def load_data(path: Path = clean.RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"{path} not found. See the Kaggle dataset in the README.")
    df, _ = clean.clean(pd.read_csv(path), trim_k=None)
    return df


def group_stats(train: pd.DataFrame) -> pd.DataFrame:
    """Median price and listing count per Area x Property_Type, from the rows
    the final model was trained on. The app shows these next to an estimate,
    since data/rent.csv is not in the repo."""
    g = train.groupby(CATEGORICAL)["Price"].agg(median="median", n="size")
    return g.reset_index()


def md_table(df: pd.DataFrame) -> str:
    """DataFrame -> GitHub markdown table, without the tabulate dependency."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def holdout_table(hold: pd.DataFrame, currency: str = "N") -> pd.DataFrame:
    # Fixed decimals as strings, so a column never mixes 0.18 and 0.184
    return pd.DataFrame({
        "model": hold["model"], "trim_k": hold["trim_k"], "segment": hold["segment"],
        "n_test": hold["n_test"].map("{:,}".format),
        "R2": hold["r2"].map("{:.3f}".format), "R2 (log)": hold["r2_log"].map("{:.3f}".format),
        f"MAE ({currency})": hold["mae"].map("{:,.0f}".format),
        "MdAPE %": hold["mdape"].map("{:.1f}".format),
    })


def trim_k_table(trim_table: pd.DataFrame) -> pd.DataFrame:
    t = trim_table.map("{:.2f}".format)
    t.columns = [f"k = {c}" if c != "none" else "no trim" for c in t.columns]
    return t.reset_index()


def range_table(ranges: dict, coverage: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in coverage.iterrows():
        lo, hi = ranges.get(r["segment"], (None, None))
        rows.append({
            "segment": r["segment"],
            "low x estimate": "per segment" if lo is None else f"{lo:.3f}",
            "high x estimate": "per segment" if hi is None else f"{hi:.3f}",
            "holdout rows": f"{r['n_test']:,}",
            "holdout rents inside range %": f"{r['coverage_pct']:.1f}",
        })
    return pd.DataFrame(rows)


def write_reports(out_dir: Path, *, n_rows: int, n_dev: int, n_holdout: int,
                  per_model: pd.DataFrame, trim_table: pd.DataFrame, hold: pd.DataFrame,
                  summary: pd.DataFrame, best: tuple[str, float | None],
                  ranges: dict, coverage: pd.DataFrame) -> None:
    """reports/results.md (tables for the README) and reports/results.csv (all numbers)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    name, k = best
    p_lo, p_hi = RANGE_PERCENTILES
    text = [
        "# Model results",
        "",
        "Written by `python src/train.py`. Don't edit by hand.",
        "",
        f"Rows after step 2 cleaning, untrimmed: {n_rows:,}.",
        f"Dev set: {n_dev:,}. Holdout: {n_holdout:,} (20%, random_state={SEED}).",
        "",
        f"Chosen model: `{name}`, trim k = {k}.",
        "It has the lowest mean CV median absolute % error over all listings.",
        "",
        "## 5-fold CV on the dev set",
        "",
        "Mean ± std over folds, each model at its own best trim k.",
        "The trim is applied to each fold's training part only.",
        "Scores are on the untrimmed validation part.",
        "",
        md_table(fmt(per_model, currency="₦")),
        "",
        "## Trim k selection",
        "",
        "Mean CV median absolute % error over all listings.",
        "",
        md_table(trim_k_table(trim_table)),
        "",
        "## Holdout",
        "",
        "Each model at its best k, refit on all dev rows, scored once on the untrimmed holdout.",
        "",
        md_table(holdout_table(hold, currency="₦")),
        "",
        "## Price range shown in the app",
        "",
        f"The app shows the estimate times the {p_lo}th and {p_hi}th percentile of",
        f"out-of-fold log(actual / predicted) for `{name}` on the dev set.",
        "Homes and commercial listings get separate multipliers.",
        "The multipliers come from dev rows only.",
        "Coverage is the share of untrimmed holdout rents inside the range,",
        "with the model refit on all dev rows.",
        f"The target is {p_hi - p_lo}%.",
        "",
        md_table(range_table(ranges, coverage)),
        "",
        "## Notes",
        "",
        "R2 is on naira. R2 (log) is on log1p(price).",
        "MdAPE is the median absolute percentage error.",
        "Commercial means office space, shop and commercial property. Homes are the other types.",
        "",
    ]
    (out_dir / "results.md").write_text("\n".join(text), encoding="utf-8")
    csv = pd.concat([summary.assign(split="cv"),
                     hold.drop(columns=["n_train"]).assign(split="holdout")], ignore_index=True)
    csv.to_csv(out_dir / "results.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--reports", type=Path, default=REPORTS_DIR)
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

    def by_segment(c: pd.Series) -> pd.Series:
        return c.map(order) if c.name == "segment" else c

    per_model = per_model.sort_values(["segment", "mdape_mean"], key=by_segment)
    trim_table = overall.pivot(index="model", columns="trim_k", values="mdape_mean").round(2)

    print("\n5-fold CV on dev, each model at its best trim k (mean ± std over folds)")
    print(fmt(per_model).to_string(index=False))

    print("\nMdAPE % by trim k (overall segment, mean over folds)")
    print(trim_table.to_string())

    name, k = pick_best(summary)
    print(f"\nbest: {name}, trim k = {k}")

    # Holdout: every model at its best k, refit on all of dev
    holdout_rows = []
    for _, row in best_k.iterrows():
        kk = None if row.trim_k == "none" else float(row.trim_k)
        fitted, r = fit_and_score(models[row.model], row.model, dev, holdout, kk)
        holdout_rows += r
        if row.model == name:
            holdout_pred = fitted.predict(holdout[features_for(name)])
    hold = pd.DataFrame(holdout_rows)
    hold["trim_k"] = hold["trim_k"].map(lambda v: "none" if pd.isna(v) else f"{v:g}")
    hold = hold.sort_values(["segment", "mdape"], key=by_segment).reset_index(drop=True)
    print(f"\nholdout ({len(holdout):,} rows, untrimmed), models refit on all dev rows")
    print(holdout_table(hold).to_string(index=False))

    # Rough price range for the app: out-of-fold errors on dev only
    ranges = error_range(dev, oof_log_errors(dev, models[name], name, k))
    coverage = range_coverage(holdout, holdout_pred, ranges)
    print(f"\nprice range multipliers ({RANGE_PERCENTILES[0]}th-{RANGE_PERCENTILES[1]}th pct, dev OOF)")
    print(range_table(ranges, coverage).to_string(index=False))

    write_reports(args.reports, n_rows=len(df), n_dev=len(dev), n_holdout=len(holdout),
                  per_model=per_model, trim_table=trim_table, hold=hold,
                  summary=summary, best=(name, k), ranges=ranges, coverage=coverage)
    print(f"\nwrote {args.reports / 'results.md'} and {args.reports / 'results.csv'}")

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
        "group_stats": group_stats(full),
        "error_range": ranges,
        "range_percentiles": RANGE_PERCENTILES,
        "range_coverage_holdout": dict(zip(coverage["segment"], coverage["coverage_pct"])),
        "cv_summary": summary,
        "holdout": hold,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output, compress=3)
    size_mb = args.output.stat().st_size / 1e6
    print(f"\nsaved {name} (trim k={k}, {len(full):,} rows) to {args.output} ({size_mb:.1f} MB)")
    print(json.dumps(bundle["versions"]))


if __name__ == "__main__":
    main()
