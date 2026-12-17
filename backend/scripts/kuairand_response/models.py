"""Two-stage response models and aggregate metrics; no per-record output."""

import warnings

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

NODES, WEIGHTS = hermgauss(40)
NODES = np.sqrt(2) * NODES
WEIGHTS = WEIGHTS / np.sqrt(np.pi)


def marginal(click_logit, engage_logit=None):
    pc = np.zeros_like(click_logit, dtype=float)
    pe = np.zeros_like(click_logit, dtype=float) if engage_logit is not None else None
    for node, weight in zip(NODES, WEIGHTS, strict=False):
        c = expit(click_logit + 0.7 * node)
        pc += weight * c
        if pe is not None:
            pe += weight * c * expit(engage_logit + 0.5 * node)
    return pc, pe


def loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def manual_fit_predict(base, click, joint, train, test, protocol, refit=False):
    cfg = protocol["models"]["M0"]
    cols = protocol["features"]
    zc = base[cols["click"]].to_numpy() @ np.array(cfg["click_slopes"])
    ze = base[cols["engage_conditional"]].to_numpy() @ np.array(cfg["engage_slopes"])
    bc, be = cfg["click_intercept"], cfg["engage_intercept"]
    fitted = {}
    if refit:
        c = minimize_scalar(
            lambda b: loss(click[train], marginal(zc[train] + b)[0]),
            bounds=(-30, 30),
            method="bounded",
            options={"xatol": 1e-8, "maxiter": 200},
        )
        assert c.success and -29.9 < c.x < 29.9
        bc = float(c.x)
        clicked_train = train[click[train] == 1]
        pc_train = marginal(zc[clicked_train] + bc)[0]
        e = minimize_scalar(
            lambda b: loss(
                joint[clicked_train],
                marginal(zc[clicked_train] + bc, ze[clicked_train] + b)[1] / pc_train,
            ),
            bounds=(-30, 30),
            method="bounded",
            options={"xatol": 1e-8, "maxiter": 200},
        )
        assert e.success and -29.9 < e.x < 29.9
        be = float(e.x)
        fitted = {
            "click_fit_loss": float(c.fun),
            "engage_conditional_fit_loss": float(e.fun),
            "click_evaluations": int(c.nfev),
            "engage_evaluations": int(e.nfev),
        }
    pc, pe = marginal(zc[test] + bc, ze[test] + be)
    return pc, pe, pe / pc, {"click_intercept": bc, "engage_intercept": be, **fitted}


def fitted_head(base, extra, columns, train, test, y, protocol, include_extra):
    numeric = base[columns].copy()
    if include_extra:
        for col in protocol["features"]["M2_numeric"]:
            numeric[col] = extra[col]
            numeric[col + "_missing"] = extra[col].isna().astype(float)
    medians = numeric.iloc[train].median()
    assert medians.notna().all()
    numeric = numeric.fillna(medians)
    values = numeric.to_numpy(dtype=float)
    mean = values[train].mean(axis=0)
    sd = values[train].std(axis=0)
    keep = sd > 1e-12
    xtrain = (values[train][:, keep] - mean[keep]) / sd[keep]
    xtest = (values[test][:, keep] - mean[keep]) / sd[keep]
    names = list(numeric.columns[keep])
    if include_extra:
        cats = protocol["features"]["M2_categorical"]
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        xtrain = np.column_stack([xtrain, enc.fit_transform(extra.iloc[train][cats])])
        xtest = np.column_stack([xtest, enc.transform(extra.iloc[test][cats])])
        names += list(enc.get_feature_names_out(cats))
    assert np.isfinite(xtrain).all() and np.isfinite(xtest).all()
    model = LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        tol=1e-8,
        class_weight=None,
        random_state=42,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(xtrain, y[train])
    prediction = model.predict_proba(xtest)[:, 1]
    coeff = {c: float(b) for c, b in zip(names, model.coef_[0], strict=False)}
    metadata = {
        "intercept_standardized": float(model.intercept_[0]),
        "iterations": int(model.n_iter_[0]),
        "warnings": [str(w.message) for w in caught],
        "converged": int(model.n_iter_[0]) < 1000
        and not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        "train_rows": len(train),
        "columns": names,
        "coefficients_standardized": coeff,
        "numeric_training_mean": dict(zip(numeric.columns, mean.tolist(), strict=False)),
        "numeric_training_sd": dict(zip(numeric.columns, sd.tolist(), strict=False)),
        "imputation_medians": medians.to_dict(),
    }
    return prediction, metadata


def fitted_predict(base, extra, click, joint, train, test, protocol, include_extra=False):
    pc, mc = fitted_head(
        base, extra, protocol["features"]["click"], train, test, click, protocol, include_extra
    )
    clicked_train = train[click[train] == 1]
    qe, me = fitted_head(
        base,
        extra,
        protocol["features"]["engage_conditional"],
        clicked_train,
        test,
        joint,
        protocol,
        include_extra,
    )
    return pc, pc * qe, qe, {"click": mc, "engage_conditional": me}


def metrics(y, p):
    assert len(y) == len(p) and len(y) > 0
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    b = np.minimum((p * 10).astype(int), 9)
    bins = []
    ece = 0.0
    for i in range(10):
        mask = b == i
        n = int(mask.sum())
        pm = float(p[mask].mean()) if n else None
        ym = float(y[mask].mean()) if n else None
        if n:
            ece += n / len(y) * abs(pm - ym)
        bins.append(
            {
                "bin": i,
                "lower": i / 10,
                "upper": (i + 1) / 10,
                "n": n,
                "prediction_mean": pm,
                "actual_mean": ym,
            }
        )
    pm, ym = float(p.mean()), float(y.mean())
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "log_loss": loss(y, p),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "ece_10": ece,
        "prediction_mean": pm,
        "actual_mean": ym,
        "prediction_over_actual": pm / ym if ym else None,
    }, bins


def coefficient_comparison(metadata, protocol):
    rows = []
    for head, weights in [("click", "click_slopes"), ("engage_conditional", "engage_slopes")]:
        m = metadata[head]
        for name, manual in zip(
            protocol["features"][head], protocol["models"]["M0"][weights], strict=False
        ):
            sd = m["numeric_training_sd"][name]
            estimated = m["coefficients_standardized"].get(name)
            rows.append(
                {
                    "head": head,
                    "feature": name,
                    "training_sd": sd,
                    "manual_raw": manual,
                    "manual_standardized": manual * sd if sd > 1e-12 else None,
                    "m1_standardized": estimated,
                    "m1_raw": estimated / sd if estimated is not None else None,
                    "identifiable": sd > 1e-12,
                    "sign_agrees": (
                        bool(np.sign(estimated) == np.sign(manual))
                        if estimated is not None
                        else None
                    ),
                }
            )
    df = pd.DataFrame(rows)
    for head in df["head"].unique():
        idx = (df["head"] == head) & df.identifiable
        for col in ["manual_raw", "manual_standardized", "m1_standardized"]:
            df.loc[idx, col + "_absolute_rank"] = (
                df.loc[idx, col].abs().rank(ascending=False, method="min")
            )
    return df.to_dict("records")
