"""Robustness and sensitivity analyses requested in peer review (paper P759).

Every analysis reuses the cleaning rules of ``main.py`` and writes one JSON file
(``outputs/robustness_<mode>.json``) plus small CSV tables in ``data/processed/``
that the paper and README cite.

Analyses (reviewer comment in brackets; R1 = Review 1, R2 = Review 2):

* ``paired_boot``   paired user-cluster bootstrap of the completion-rate
                    difference: users are resampled and keep both groups
                    [R1 M1, R2 M5]
* ``scenarios``     views and users per exposure group in each scenario
                    [R1 M2]
* ``scenario1``     adjusted model restricted to scenario 1, the region of
                    common support [R1 M2, R2 M2]
* ``thresholds``    adjusted OR for tau in {0.5, 0.7, 0.9, 1.0} and a fractional
                    logit for the capped watch ratio [R1 M5, R2 M9]
* ``duration``      duration deciles, B-spline, exposure x duration band and
                    overlap of the duration distributions [R2 M4]
* ``user_fe``       logistic regression with user fixed effects (within-user
                    comparison) [R2 M5]
* ``video``         same-video subset (videos of the random pool), video fixed
                    effects, prior video popularity / completion covariates
                    [R1 M3, R2 M3]
* ``ame``           average marginal effect in p.p. (delta method with the
                    cluster-robust covariance) and E-values [R2 M6]
* ``invalid``       reasons for removed rows, their composition and two
                    alternative cleaning rules [R1 M4, R2 M7]
* ``extras``        zero watch times, replays (W > D), activity-log content,
                    hour-of-day control [R1 m1, R2 m6, m10, Q1, Q5]

All logistic models are fitted with ``fit_logit`` below: Newton-Raphson with an
optional absorbed fixed effect and standard errors clustered by user (same
small-sample correction as statsmodels). Without a fixed effect it reproduces
``statsmodels.Logit(..., cov_type="cluster")`` (checked in ``--self-test``).

Usage:
    python src/robustness.py --config configs/config.yaml            # everything
    python src/robustness.py --config configs/config.yaml --only scenario1 ame
    python src/robustness.py --self-test                              # no data needed
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from scipy.special import expit
from scipy.stats import norm

log = logging.getLogger("robustness")

ALL_STEPS = ["paired_boot", "scenarios", "scenario1", "thresholds", "duration",
             "user_fe", "video", "ame", "invalid", "extras", "zero_play"]
DURATION_BANDS = [0, 15, 30, 60, 120, np.inf]  # seconds
Z95, Z95_ONE = norm.ppf(0.975), norm.ppf(0.95)


# --------------------------------------------------------------------------- #
# Logistic regression with optional absorbed fixed effect and clustered SE
# --------------------------------------------------------------------------- #
def _group_matrix(codes, n_groups):
    """Sparse n_groups x n indicator matrix (row g has ones for members of g)."""
    n = len(codes)
    return sp.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(n_groups, n))


def fit_logit(X, y, cluster, names, fe=None, max_iter=50, tol=1e-9):
    """Logistic (or fractional logistic, y in [0, 1]) regression.

    X        n x k design matrix (include an intercept column only if ``fe`` is None)
    y        outcome in [0, 1]
    cluster  integer user codes for cluster-robust standard errors
    fe       optional integer codes of a fixed effect that is absorbed (user or video).
             Groups whose outcome never varies carry no information and must be
             removed beforehand (see ``drop_constant_groups``).
    Returns a dict of coefficients, cluster-robust covariance and fit details.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    beta = np.zeros(k)
    if fe is not None:
        G = int(fe.max()) + 1
        M = _group_matrix(fe, G)
        ybar = np.clip(np.asarray(M @ y).ravel() / np.asarray(M.sum(axis=1)).ravel(),
                       1e-4, 1 - 1e-4)
        alpha = np.log(ybar / (1 - ybar))
    else:
        alpha = None

    def eta_of(b, a):
        e = X @ b
        return e + a[fe] if a is not None else e

    def loglik(e):
        return float(np.sum(y * e - np.logaddexp(0, e)))

    eta = eta_of(beta, alpha)
    ll = loglik(eta)
    converged = False
    for it in range(max_iter):
        p = expit(eta)
        w = p * (1 - p)
        r = y - p
        g_b = X.T @ r
        H_bb = X.T @ (X * w[:, None])
        if alpha is not None:
            g_a = np.asarray(M @ r).ravel()
            H_aa = np.asarray(M @ w).ravel()
            H_ab = np.asarray(M @ (X * w[:, None]))
            S = H_bb - H_ab.T @ (H_ab / H_aa[:, None])
            d_b = np.linalg.solve(S, g_b - H_ab.T @ (g_a / H_aa))
            d_a = (g_a - H_ab @ d_b) / H_aa
        else:
            d_b = np.linalg.solve(H_bb, g_b)
            d_a = None
        step = 1.0
        for _ in range(30):  # step halving keeps the log-likelihood increasing
            nb = beta + step * d_b
            na = alpha + step * d_a if alpha is not None else None
            ne = eta_of(nb, na)
            nll = loglik(ne)
            if nll >= ll - 1e-10 * abs(ll):
                break
            step /= 2
        beta, alpha, eta = nb, na, ne
        change = nll - ll
        ll = nll
        if abs(change) < tol * (abs(ll) + 1) and np.max(np.abs(step * d_b)) < 1e-7:
            converged = True
            break

    # Cluster-robust sandwich for beta (fixed effect concentrated out).
    p = expit(eta)
    w = p * (1 - p)
    r = y - p
    H_bb = X.T @ (X * w[:, None])
    if alpha is not None:
        H_aa = np.asarray(M @ w).ravel()
        H_ab = np.asarray(M @ (X * w[:, None]))
        S = H_bb - H_ab.T @ (H_ab / H_aa[:, None])
        Xt = X - (H_ab / H_aa[:, None])[fe]  # x minus its weighted group mean
    else:
        S, Xt = H_bb, X
    U = Xt * r[:, None]
    C = int(cluster.max()) + 1
    Mc = _group_matrix(cluster, C)
    scores = np.asarray(Mc @ U)
    scores = scores[np.asarray(Mc.sum(axis=1)).ravel() > 0]
    n_cl = scores.shape[0]
    meat = scores.T @ scores
    k_all = k + (len(alpha) if alpha is not None else 0)
    corr = n_cl / (n_cl - 1) * (n - 1) / max(n - k_all, 1)
    S_inv = np.linalg.inv(S)
    cov = corr * S_inv @ meat @ S_inv
    return {"params": pd.Series(beta, index=names), "cov": pd.DataFrame(cov, names, names),
            "n": int(n), "n_clusters": int(n_cl), "converged": bool(converged),
            "iterations": it + 1, "loglik": ll, "eta": eta,
            "n_fe": int(len(alpha)) if alpha is not None else 0}


def drop_fe_collinear(X, names, fe, keep_first=("exposure",)):
    """Drop columns that are constant within fixed-effect groups or collinear after
    removing group means (e.g. a scenario that occurs only for some videos)."""
    G = int(fe.max()) + 1
    M = _group_matrix(fe, G)
    cnt = np.asarray(M.sum(axis=1)).ravel()
    Xd = X - (np.asarray(M @ X) / cnt[:, None])[fe]
    gram = Xd.T @ Xd
    order = [i for i, n in enumerate(names) if n in keep_first] + \
            [i for i, n in enumerate(names) if n not in keep_first]
    kept = []
    scale = np.sqrt(np.maximum(np.diag(gram), 1e-300))
    for j in order:
        if gram[j, j] <= 1e-10 * len(X):
            continue
        trial = kept + [j]
        sub = gram[np.ix_(trial, trial)] / np.outer(scale[trial], scale[trial])
        if np.linalg.matrix_rank(sub, tol=1e-8) == len(trial):
            kept.append(j)
    kept.sort()
    dropped = [names[i] for i in range(len(names)) if i not in kept]
    return X[:, kept], [names[i] for i in kept], dropped


def drop_constant_groups(df, group_col, y_col):
    """Remove fixed-effect groups whose outcome never varies (no information)."""
    s = df.groupby(group_col)[y_col].agg(["min", "max"])
    keep = s.index[s["min"] < s["max"]]
    out = df[df[group_col].isin(keep)]
    return out, int(len(s) - len(keep)), int(len(df) - len(out))


def coef_summary(fit, term="exposure"):
    """Odds ratio, two-sided 95% CI, one-sided 95% lower bound, z and p."""
    b = float(fit["params"][term])
    se = float(np.sqrt(fit["cov"].loc[term, term]))
    z = b / se
    return {"beta": b, "se": se, "odds_ratio": float(np.exp(b)),
            "or_ci95": [float(np.exp(b - Z95 * se)), float(np.exp(b + Z95 * se))],
            "or_lower_one_sided95": float(np.exp(b - Z95_ONE * se)),
            "z": float(z), "p_one_sided": float(norm.sf(z)),
            "n": fit["n"], "n_users": fit["n_clusters"], "converged": fit["converged"]}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def read_log(path, wanted):
    """Read only the wanted columns that exist in the file."""
    cols = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, usecols=[c for c in wanted if c in cols])


def load_raw(cfg):
    """Raw personalized and random views (before cleaning) and the activity log."""
    d = cfg["data"]
    wanted = ["user_id", "video_id", "date", "hourmin", "play_time_ms", "duration_ms", "tab", "is_rand"]
    parts = []
    for is_rand, key in ((0, "personalized_log"), (1, "random_log")):
        x = read_log(d[key], wanted)
        x["is_rand_file"] = x["is_rand"] if "is_rand" in x else is_rand
        x["is_rand"] = is_rand  # group is set by the source file, as in main.py
        parts.append(x)
    raw = pd.concat(parts, ignore_index=True)
    act = read_log(d["activity_log"], ["user_id", "video_id", "play_time_ms", "duration_ms", "is_rand", "tab"])
    return raw, act


def clean(raw):
    """Cleaning rule of main.py: complete cases, duration > 0, play time >= 0."""
    ok = raw[["play_time_ms", "duration_ms", "tab"]].notna().all(axis=1)
    ok &= (raw["duration_ms"] > 0) & (raw["play_time_ms"] >= 0)
    return raw[ok].copy()


def add_model_vars(df, activity, video_prior):
    df = df.merge(activity, on="user_id", how="left")
    df["activity"] = df["activity"].fillna(0)
    df["exposure"] = 1 - df["is_rand"]
    df["tab"] = df["tab"].astype(int)
    df["duration_s"] = df["duration_ms"] / 1000
    df["watch_time_s"] = df["play_time_ms"] / 1000
    df["log_duration"] = np.log(df["duration_s"])
    df["log_activity"] = np.log1p(df["activity"])
    df["watch_ratio"] = np.minimum(df["play_time_ms"] / df["duration_ms"], 1.0)
    df = df.merge(video_prior, on="video_id", how="left")
    df["prior_views"] = df["prior_views"].fillna(0)
    df["log_prior_views"] = np.log1p(df["prior_views"])
    df["prior_unseen"] = (df["prior_views"] == 0).astype(float)
    # Videos unseen in the pre-period get the global rate; prior_unseen flags them.
    g = video_prior["prior_cr_global"].iloc[0] if len(video_prior) else 0.0
    df["prior_cr"] = df["prior_cr"].fillna(g)
    df = df.drop(columns=["prior_cr_global"])
    df["user_code"] = pd.factorize(df["user_id"])[0]
    return df.reset_index(drop=True)


def user_activity(act):
    return act.groupby("user_id").size().rename("activity").reset_index()


def video_prior_stats(act, thr):
    """Popularity and smoothed completion rate of each video in 08-21.04 (pre-period)."""
    a = act[(act["duration_ms"] > 0) & (act["play_time_ms"] >= 0)]
    comp = (a["play_time_ms"] >= thr * a["duration_ms"]).astype(float)
    g = comp.groupby(a["video_id"]).agg(["sum", "size"])
    m = float(comp.mean())
    k = 20.0  # shrinkage towards the global rate for rarely seen videos
    out = pd.DataFrame({"video_id": g.index, "prior_views": g["size"].to_numpy(),
                        "prior_cr": ((g["sum"] + k * m) / (g["size"] + k)).to_numpy()})
    out["prior_cr_global"] = m
    return out


# --------------------------------------------------------------------------- #
# Design matrices
# --------------------------------------------------------------------------- #
def design(df, duration="log", extra=(), intercept=True, tab=True, exposure_terms=None, tab_ref=0):
    """Build X and column names for the main specification and its variants.

    duration: "log" (paper), "decile" (10 dummies) or "spline" (B-spline, df = 6)
    exposure_terms: optional dict name -> column vector replacing the single
                    exposure column (used for exposure x duration band)
    """
    cols, names = [], []
    if intercept:
        cols.append(np.ones(len(df))); names.append("Intercept")
    if exposure_terms is None:
        cols.append(df["exposure"].to_numpy(float)); names.append("exposure")
    else:
        for nm, v in exposure_terms.items():
            cols.append(np.asarray(v, float)); names.append(nm)
    if duration == "log":
        cols.append(df["log_duration"].to_numpy(float)); names.append("log_duration")
    elif duration == "decile":
        q = pd.qcut(df["log_duration"], 10, labels=False, duplicates="drop").to_numpy()
        for j in range(1, int(q.max()) + 1):
            cols.append((q == j).astype(float)); names.append(f"dur_decile_{j}")
    elif duration == "spline":
        from patsy import dmatrix
        B = np.asarray(dmatrix("bs(x, df=6) - 1", {"x": df["log_duration"].to_numpy()}))
        for j in range(B.shape[1]):
            cols.append(B[:, j]); names.append(f"dur_bs_{j}")
    elif duration == "band":
        b = pd.cut(df["duration_s"], DURATION_BANDS, labels=False).to_numpy()
        for j in range(1, len(DURATION_BANDS) - 1):
            cols.append((b == j).astype(float)); names.append(f"dur_band_{j}")
    cols.append(df["log_activity"].to_numpy(float)); names.append("log_activity")
    if tab:
        t = df["tab"].to_numpy()
        for v in sorted(set(np.unique(t)) - {tab_ref}):
            cols.append((t == v).astype(float)); names.append(f"tab_{v}")
    for e in extra:
        cols.append(df[e].to_numpy(float)); names.append(e)
    X = np.column_stack(cols)
    keep = X[:, 1 if intercept else 0:].std(axis=0) > 0  # drop columns that never vary
    if intercept:
        keep = np.concatenate([[True], keep])
    return X[:, keep], [n for n, k in zip(names, keep) if k]


def completed(df, thr):
    return (df["play_time_ms"] >= thr * df["duration_ms"]).astype(float).to_numpy()


def run_model(df, thr=0.9, outcome=None, fe=None, **kw):
    y = completed(df, thr) if outcome is None else df[outcome].to_numpy(float)
    X, names = design(df, intercept=fe is None, **kw)
    fe_codes = pd.factorize(df[fe])[0] if fe else None
    return fit_logit(X, y, df["user_code"].to_numpy(), names, fe=fe_codes), X, names


# --------------------------------------------------------------------------- #
# Analyses
# --------------------------------------------------------------------------- #
def a_paired_boot(df, cfg, rng):
    thr = cfg["analysis"]["completion_threshold"]
    B = cfg.get("robustness", {}).get("n_boot", cfg["processing"]["n_boot"])
    d = df.assign(c=completed(df, thr))
    g = d.groupby(["user_id", "exposure"])["c"].agg(["sum", "size"]).unstack(fill_value=0)
    s1, n1 = g[("sum", 1)].to_numpy(float), g[("size", 1)].to_numpy(float)
    s0, n0 = g[("sum", 0)].to_numpy(float), g[("size", 0)].to_numpy(float)
    U = len(g)
    idx = rng.integers(0, U, size=(B, U))
    r1 = s1[idx].sum(1) / n1[idx].sum(1)
    r0 = s0[idx].sum(1) / n0[idx].sum(1)
    diff = 100 * (r1 - r0)
    # Old scheme for comparison: each group resampled independently.
    idx2 = rng.integers(0, U, size=(B, U))
    diff_ind = 100 * (r1 - s0[idx2].sum(1) / n0[idx2].sum(1))
    est = 100 * (s1.sum() / n1.sum() - s0.sum() / n0.sum())
    return {"delta_cr_pp": est, "n_users": U, "n_boot": B,
            "paired_ci95": np.percentile(diff, [2.5, 97.5]).tolist(),
            "paired_se": float(diff.std(ddof=1)),
            "independent_ci95": np.percentile(diff_ind, [2.5, 97.5]).tolist(),
            "independent_se": float(diff_ind.std(ddof=1)),
            "users_in_both_groups": int(((n1 > 0) & (n0 > 0)).sum())}


def a_scenarios(df, cfg, out_dir):
    thr = cfg["analysis"]["completion_threshold"]
    d = df.assign(c=completed(df, thr))
    t = d.groupby(["tab", "exposure"]).agg(n_views=("c", "size"), n_users=("user_id", "nunique"),
                                           completion_pct=("c", "mean")).unstack("exposure")
    t.columns = [f"{a}_{'pers' if b == 1 else 'rand'}" for a, b in t.columns]
    t = t.reset_index()
    t["completion_pct_pers"] *= 100
    t["completion_pct_rand"] *= 100
    t["share_of_random_views_pct"] = 100 * t["n_views_rand"].fillna(0) / t["n_views_rand"].sum()
    t.to_csv(out_dir / "scenario_overlap.csv", index=False)
    return t.round(4).to_dict(orient="records")


def a_scenario1(df, cfg):
    thr = cfg["analysis"]["completion_threshold"]
    s1 = df[df["tab"] == 1]
    fit, _, _ = run_model(s1, thr, tab=False)
    c = completed(s1, thr)
    e = s1["exposure"].to_numpy()
    r1, r0 = c[e == 1].mean(), c[e == 0].mean()
    res = coef_summary(fit)
    res.update(cr_pers_pct=100 * r1, cr_rand_pct=100 * r0,
               crude_or=float(r1 / (1 - r1) / (r0 / (1 - r0))),
               n_pers=int((e == 1).sum()), n_rand=int((e == 0).sum()),
               users_pers=int(s1.loc[e == 1, "user_id"].nunique()),
               users_rand=int(s1.loc[e == 0, "user_id"].nunique()))
    return res


def a_thresholds(df, cfg):
    out = []
    e = df["exposure"].to_numpy()
    for thr in cfg.get("robustness", {}).get("thresholds", [0.5, 0.7, 0.9, 1.0]):
        fit, _, _ = run_model(df, thr)
        c = completed(df, thr)
        r = coef_summary(fit)
        r.update(threshold=thr, cr_pers_pct=100 * c[e == 1].mean(), cr_rand_pct=100 * c[e == 0].mean())
        for k in ("eta",):
            r.pop(k, None)
        out.append(r)
    fit, _, _ = run_model(df, outcome="watch_ratio")
    r = coef_summary(fit)
    r.update(threshold="watch_ratio (fractional logit)",
             cr_pers_pct=100 * df.loc[e == 1, "watch_ratio"].mean(),
             cr_rand_pct=100 * df.loc[e == 0, "watch_ratio"].mean())
    out.append(r)
    return out


def a_duration(df, cfg, out_dir):
    thr = cfg["analysis"]["completion_threshold"]
    res = {}
    for spec in ("decile", "spline"):
        fit, _, _ = run_model(df, thr, duration=spec)
        res[f"duration_{spec}"] = coef_summary(fit)
    # Exposure x duration band: one exposure coefficient per band.
    band = pd.cut(df["duration_s"], DURATION_BANDS, labels=False).to_numpy()
    e = df["exposure"].to_numpy(float)
    terms = {f"exposure_band_{j}": e * (band == j) for j in range(len(DURATION_BANDS) - 1)}
    fit, _, _ = run_model(df, thr, duration="band", exposure_terms=terms)
    c = completed(df, thr)
    bands = []
    for j in range(len(DURATION_BANDS) - 1):
        nm = f"exposure_band_{j}"
        m = band == j
        row = {"band_s": f"{DURATION_BANDS[j]}-{DURATION_BANDS[j + 1]}",
               "n_pers": int((m & (e == 1)).sum()), "n_rand": int((m & (e == 0)).sum()),
               "cr_pers_pct": 100 * float(c[m & (e == 1)].mean()) if (m & (e == 1)).any() else None,
               "cr_rand_pct": 100 * float(c[m & (e == 0)].mean()) if (m & (e == 0)).any() else None}
        if nm in fit["params"].index:
            row.update({k: v for k, v in coef_summary(fit, nm).items() if k in ("odds_ratio", "or_ci95", "z")})
        bands.append(row)
    res["by_duration_band"] = bands
    # Wald test that all band ORs are equal.
    names = [f"exposure_band_{j}" for j in range(len(DURATION_BANDS) - 1) if f"exposure_band_{j}" in fit["params"].index]
    b = fit["params"][names].to_numpy()
    V = fit["cov"].loc[names, names].to_numpy()
    L = np.eye(len(b))[1:] - np.eye(len(b))[:-1]
    w = float((L @ b) @ np.linalg.solve(L @ V @ L.T, L @ b))
    from scipy.stats import chi2
    res["interaction_wald"] = {"chi2": w, "df": len(b) - 1, "p": float(chi2.sf(w, len(b) - 1))}
    # Overlap of the duration distributions.
    qs = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    dp = df.loc[e == 1, "duration_s"].to_numpy()
    dr = df.loc[e == 0, "duration_s"].to_numpy()
    lo, hi = np.percentile(dr, [1, 99])
    res["overlap"] = {"quantiles": qs,
                      "pers_s": np.percentile(dp, qs).round(2).tolist(),
                      "rand_s": np.percentile(dr, qs).round(2).tolist(),
                      "share_pers_within_rand_p1_p99_pct": 100 * float(((dp >= lo) & (dp <= hi)).mean())}
    edges = np.logspace(np.log10(max(min(dp.min(), dr.min()), 0.1)), np.log10(max(dp.max(), dr.max())), 41)
    hp, _ = np.histogram(dp, edges)
    hr, _ = np.histogram(dr, edges)
    pd.DataFrame({"edge_low_s": edges[:-1], "edge_high_s": edges[1:],
                  "share_pers": hp / hp.sum(), "share_rand": hr / hr.sum()}).to_csv(
        out_dir / "duration_overlap.csv", index=False)
    return res


def a_user_fe(df, cfg):
    thr = cfg["analysis"]["completion_threshold"]
    d = df.assign(c=completed(df, thr))
    d, n_g, n_rows = drop_constant_groups(d, "user_id", "c")
    # log_activity is constant within user and is absorbed by the user effect.
    X, names = design(d, intercept=False)
    fe = pd.factorize(d["user_id"])[0]
    X, names, dropped_cols = drop_fe_collinear(X, names, fe)  # removes log_activity
    fit = fit_logit(X, d["c"].to_numpy(), d["user_code"].to_numpy(), names, fe=fe)
    r = coef_summary(fit)
    r.update(dropped_users=n_g, dropped_rows=n_rows, absorbed_columns=dropped_cols)
    return r


def a_video(df, cfg):
    """Pool difference. Same-video models use scenario 1 only: the random views are
    there (99.1%), and rare scenarios with no completions cause quasi-separation."""
    thr = cfg["analysis"]["completion_threshold"]
    res = {}
    pool = set(df.loc[df["exposure"] == 0, "video_id"].unique())
    in_pool = df["video_id"].isin(pool)
    res["random_pool_videos"] = len(pool)
    res["pers_views_of_pool_videos"] = int((in_pool & (df["exposure"] == 1)).sum())
    res["pers_views_of_pool_videos_scenario1"] = int((in_pool & (df["exposure"] == 1) & (df["tab"] == 1)).sum())
    res["pers_views_total"] = int((df["exposure"] == 1).sum())
    both = df[in_pool].groupby("video_id")["exposure"].nunique()
    res["pool_videos_seen_in_both_groups"] = int((both == 2).sum())
    same = df[in_pool & (df["tab"] == 1)]
    try:
        fit, _, _ = run_model(same, thr, tab=False)
        r = coef_summary(fit)
        c = completed(same, thr)
        e = same["exposure"].to_numpy()
        r.update(cr_pers_pct=100 * float(c[e == 1].mean()), cr_rand_pct=100 * float(c[e == 0].mean()),
                 n_pers=int((e == 1).sum()), n_rand=int((e == 0).sum()),
                 duration_median_pers_s=float(same.loc[e == 1, "duration_s"].median()),
                 duration_median_rand_s=float(same.loc[e == 0, "duration_s"].median()))
        res["same_videos"] = r
    except Exception as ex:
        res["same_videos"] = {"error": repr(ex)}
    # Video fixed effects (within-video comparison), scenario 1.
    try:
        d = same.assign(c=completed(same, thr))
        d, n_g, n_rows = drop_constant_groups(d, "video_id", "c")
        d = d[d.groupby("video_id")["exposure"].transform("nunique") == 2]
        X, names = design(d, intercept=False, tab=False)
        fe = pd.factorize(d["video_id"])[0]
        X, names, dropped_cols = drop_fe_collinear(X, names, fe)  # duration is a video attribute
        fit = fit_logit(X, d["c"].to_numpy(), d["user_code"].to_numpy(), names, fe=fe)
        r = coef_summary(fit)
        r.update(n_videos=int(d["video_id"].nunique()), dropped_constant_videos=n_g,
                 absorbed_columns=dropped_cols,
                 n_pers=int((d["exposure"] == 1).sum()), n_rand=int((d["exposure"] == 0).sum()))
        res["same_videos_video_fe"] = r
    except Exception as ex:
        res["same_videos_video_fe"] = {"error": repr(ex)}
    # Full sample with pre-period video covariates (popularity and completion rate).
    try:
        fit, _, _ = run_model(df, thr, extra=("log_prior_views", "prior_unseen", "prior_cr"))
        r = coef_summary(fit)
        r["coef_log_prior_views"] = float(fit["params"]["log_prior_views"])
        r["coef_prior_cr"] = float(fit["params"]["prior_cr"])
        r["share_views_unseen_in_prior_period_pct"] = {
            "pers": 100 * float(df.loc[df["exposure"] == 1, "prior_unseen"].mean()),
            "rand": 100 * float(df.loc[df["exposure"] == 0, "prior_unseen"].mean())}
        res["video_covariates"] = r
    except Exception as ex:
        res["video_covariates"] = {"error": repr(ex)}
    return res


def ame_delta(fit, X, names, population_mask=None):
    """Average marginal effect of exposure (p.p.) with delta-method 95% CI."""
    b = fit["params"].to_numpy()
    j = names.index("exposure")
    Xp = X if population_mask is None else X[population_mask]
    X1, X0 = Xp.copy(), Xp.copy()
    X1[:, j], X0[:, j] = 1.0, 0.0
    p1, p0 = expit(X1 @ b), expit(X0 @ b)
    ame = float((p1 - p0).mean())
    grad = (X1 * (p1 * (1 - p1))[:, None]).mean(0) - (X0 * (p0 * (1 - p0))[:, None]).mean(0)
    se = float(np.sqrt(grad @ fit["cov"].to_numpy() @ grad))
    rr = float(p1.mean() / p0.mean())
    return {"ame_pp": 100 * ame, "ci95_pp": [100 * (ame - Z95 * se), 100 * (ame + Z95 * se)],
            "se_pp": 100 * se, "mean_p_if_pers_pct": 100 * float(p1.mean()),
            "mean_p_if_rand_pct": 100 * float(p0.mean()), "adjusted_rr": rr}


def e_value_rr(rr):
    rr = max(rr, 1 / rr)
    return float(rr + np.sqrt(rr * (rr - 1))) if rr > 1 else 1.0


def a_ame(df, cfg):
    thr = cfg["analysis"]["completion_threshold"]
    res = {}
    fit, X, names = run_model(df, thr)
    cs = coef_summary(fit)
    res["pooled_model"] = cs
    res["ame_all_views"] = ame_delta(fit, X, names)
    res["ame_random_views"] = ame_delta(fit, X, names, df["exposure"].to_numpy() == 0)
    s1 = df[df["tab"] == 1]
    fit1, X1, n1 = run_model(s1, thr, tab=False)
    res["ame_scenario1"] = ame_delta(fit1, X1, n1)
    # E-values (VanderWeele & Ding 2017). Completion is common (>15%), so the
    # odds ratio is converted with RR ~ sqrt(OR); the AME-based adjusted RR is also given.
    res["e_value"] = {
        "from_or_sqrt": e_value_rr(np.sqrt(cs["odds_ratio"])),
        "from_or_sqrt_lower_ci": e_value_rr(np.sqrt(cs["or_ci95"][0])),
        "from_adjusted_rr": e_value_rr(res["ame_all_views"]["adjusted_rr"]),
    }
    return res


def a_invalid(raw, act_counts, video_prior, cfg):
    thr = cfg["analysis"]["completion_threshold"]
    r = raw.copy()
    r["missing"] = r[["play_time_ms", "duration_ms", "tab"]].isna().any(axis=1)
    r["dur_nonpos"] = ~r["missing"] & (r["duration_ms"] <= 0)
    r["play_neg"] = ~r["missing"] & (r["play_time_ms"] < 0)
    r["invalid"] = r["missing"] | r["dur_nonpos"] | r["play_neg"]
    res = {"by_reason": []}
    for e, g in r.groupby("is_rand"):
        name = "random" if e == 1 else "personalized"
        inv = g[g["invalid"]]
        ok = g[~g["invalid"]]
        top = inv.groupby("user_id").size().sort_values(ascending=False)
        res["by_reason"].append({
            "group": name, "n_raw": len(g), "n_invalid": int(g["invalid"].sum()),
            "invalid_pct": 100 * float(g["invalid"].mean()),
            "missing": int(g["missing"].sum()), "duration_nonpositive": int(g["dur_nonpos"].sum()),
            "duration_zero": int((~g["missing"] & (g["duration_ms"] == 0)).sum()),
            "play_negative": int(g["play_neg"].sum()),
            "both_dur_and_play": int((g["dur_nonpos"] & g["play_neg"]).sum()),
            "users_with_invalid": int(inv["user_id"].nunique()),
            "share_invalid_from_top10pct_users": float(top.head(max(1, len(top) // 10)).sum() / max(len(inv), 1)),
            "videos_with_invalid": int(inv["video_id"].nunique()) if "video_id" in inv else None,
            "scenario1_share_invalid_pct": 100 * float((inv["tab"] == 1).mean()) if len(inv) else None,
            "scenario1_share_retained_pct": 100 * float((ok["tab"] == 1).mean()),
            "invalid_rows_with_valid_duration_elsewhere_pct": None,
            "play_time_median_s_invalid": float(inv["play_time_ms"].median() / 1000) if len(inv) else None,
            "play_time_median_s_retained": float(ok["play_time_ms"].median() / 1000),
            "zero_play_share_invalid_pct": 100 * float((inv["play_time_ms"] == 0).mean()) if len(inv) else None,
            "zero_play_share_retained_pct": 100 * float((ok["play_time_ms"] == 0).mean()),
        })
    if "video_id" in r:
        bad_v = r.loc[r["invalid"], "video_id"].unique()
        any_valid = r.loc[~r["invalid"] & r["video_id"].isin(bad_v), "video_id"].nunique()
        res["videos_with_invalid_rows"] = int(len(bad_v))
        res["of_which_have_any_valid_row"] = int(any_valid)
    # Alternative cleaning 1: impute non-positive duration with the median valid
    # duration of the same video (from any log); rows that cannot be imputed are dropped.
    valid = r[~r["invalid"]]
    med = valid.groupby("video_id")["duration_ms"].median()
    imp = r.copy()
    need = imp["dur_nonpos"] & ~imp["play_neg"]
    imp.loc[need, "duration_ms"] = imp.loc[need, "video_id"].map(med)
    for rec in res["by_reason"]:
        e = 1 if rec["group"] == "random" else 0
        m = need & (imp["is_rand"] == e)
        rec["invalid_rows_with_valid_duration_elsewhere_pct"] = (
            100 * float(imp.loc[m, "duration_ms"].notna().mean()) if m.any() else None)
    imp_clean = add_model_vars(clean(imp), act_counts, video_prior)
    fit, _, _ = run_model(imp_clean, thr)
    res["alt_imputed_duration"] = coef_summary(fit)
    res["alt_imputed_duration"]["rows_recovered"] = int(len(imp_clean) - len(valid))
    # Alternative cleaning 2: drop every view of a video that ever has an invalid row.
    bad = set(r.loc[r["invalid"], "video_id"].dropna().unique())
    strict = add_model_vars(clean(r[~r["video_id"].isin(bad)]), act_counts, video_prior)
    fit, _, _ = run_model(strict, thr)
    res["alt_drop_affected_videos"] = coef_summary(fit)
    res["alt_drop_affected_videos"]["videos_dropped"] = len(bad)
    return res


def a_extras(df, raw, act, cfg):
    thr = cfg["analysis"]["completion_threshold"]
    res = {}
    for e, g in df.groupby("exposure"):
        name = "personalized" if e == 1 else "random"
        res[f"zero_watch_{name}_pct"] = 100 * float((g["play_time_ms"] == 0).mean())
        res[f"watch_below_0.1s_{name}_pct"] = 100 * float((g["watch_time_s"] < 0.1).mean())
        res[f"replay_W_gt_D_{name}_pct"] = 100 * float((g["play_time_ms"] > g["duration_ms"]).mean())
    if "is_rand" in act:
        res["activity_log_is_rand_counts"] = {str(k): int(v) for k, v in act["is_rand"].value_counts().items()}
    if "is_rand_file" in raw:
        res["is_rand_in_files"] = {f"file_group_{k}": {str(a): int(b) for a, b in g["is_rand_file"].value_counts().items()}
                                   for k, g in raw.groupby("is_rand")}
    if "hourmin" in df:
        d = df.assign(hour=(df["hourmin"] // 100).clip(0, 23))
        for h in range(1, 24):
            d[f"hour_{h}"] = (d["hour"] == h).astype(float)
        fit, _, _ = run_model(d, thr, extra=[f"hour_{h}" for h in range(1, 24) if d[f"hour_{h}"].any()])
        res["hour_of_day_control"] = coef_summary(fit)
    return res


def a_zero_play(df, cfg, out_dir):
    """Views with zero play time: where they occur and whether they drive the estimate."""
    thr = cfg["analysis"]["completion_threshold"]
    z = df["play_time_ms"] == 0
    t = (df.assign(z=z).groupby(["tab", "exposure"])["z"].agg(["mean", "size"])
         .unstack("exposure"))
    t.columns = [f"{a}_{'pers' if b == 1 else 'rand'}" for a, b in t.columns]
    t = t.reset_index().rename(columns={"mean_pers": "zero_share_pers", "mean_rand": "zero_share_rand",
                                        "size_pers": "n_pers", "size_rand": "n_rand"})
    t.to_csv(out_dir / "zero_play_by_scenario.csv", index=False)
    res = {"zero_share_pers_pct": 100 * float(z[df["exposure"] == 1].mean()),
           "zero_share_rand_pct": 100 * float(z[df["exposure"] == 0].mean())}
    s1 = df["tab"] == 1
    res["scenario1_zero_share_pers_pct"] = 100 * float(z[s1 & (df["exposure"] == 1)].mean())
    res["scenario1_zero_share_rand_pct"] = 100 * float(z[s1 & (df["exposure"] == 0)].mean())
    nz = df[~z]
    fit, _, _ = run_model(nz, thr)
    r = coef_summary(fit)
    c = completed(nz, thr)
    e = nz["exposure"].to_numpy()
    r.update(cr_pers_pct=100 * float(c[e == 1].mean()), cr_rand_pct=100 * float(c[e == 0].mean()))
    res["exclude_zero_play"] = r
    nz1 = nz[nz["tab"] == 1]
    fit, _, _ = run_model(nz1, thr, tab=False)
    res["exclude_zero_play_scenario1"] = coef_summary(fit)
    return res


# --------------------------------------------------------------------------- #
def robustness_table(results):
    """One compact table for the paper: specification, n, OR [95% CI]."""
    rows = []

    def add(label, r, n_key="n"):
        if r and "odds_ratio" in r:
            rows.append({"specification": label, "n_views": r.get(n_key), "n_users": r.get("n_users"),
                         "odds_ratio": r["odds_ratio"], "ci_low": r["or_ci95"][0], "ci_high": r["or_ci95"][1]})

    ame = results.get("ame", {})
    add("Main model (paper), tau = 0.9", ame.get("pooled_model"))
    add("Scenario 1 only (common support)", results.get("scenario1"))
    for t in results.get("thresholds", []):
        if t["threshold"] != 0.9:
            add(f"Threshold tau = {t['threshold']}" if not isinstance(t["threshold"], str)
                else "Watch ratio, fractional logit", t)
    du = results.get("duration", {})
    add("Duration deciles", du.get("duration_decile"))
    add("Duration B-spline (df = 6)", du.get("duration_spline"))
    add("User fixed effects", results.get("user_fe"))
    v = results.get("video", {})
    add("Same videos, scenario 1", v.get("same_videos"))
    add("Same videos + video FE, scenario 1", v.get("same_videos_video_fe"))
    add("Pre-period video covariates", v.get("video_covariates"))
    zp = results.get("zero_play", {})
    add("Exclude zero play time", zp.get("exclude_zero_play"))
    add("Hour-of-day control", results.get("extras", {}).get("hour_of_day_control"))
    return pd.DataFrame(rows)


def _clean_json(o):
    if isinstance(o, dict):
        return {str(k): _clean_json(v) for k, v in o.items() if k not in ("eta", "cov", "params")}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def run(cfg, steps):
    rcfg = cfg.get("robustness", {})
    out_dir = Path(cfg["processing"]["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(cfg["output"]["dir"]); res_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["processing"]["seed"])
    thr = cfg["analysis"]["completion_threshold"]

    t0 = time.time()
    raw, act = load_raw(cfg)
    act_counts = user_activity(act)
    video_prior = video_prior_stats(act, thr)
    df = add_model_vars(clean(raw), act_counts, video_prior)
    log.info("Loaded %d raw rows, %d clean rows in %.1f s", len(raw), len(df), time.time() - t0)

    out_json = res_dir / f"robustness_{cfg['project']['mode']}.json"
    results = {}
    if out_json.exists() and set(steps) != set(ALL_STEPS):  # partial rerun: keep other steps
        results = json.loads(out_json.read_text(encoding="utf-8"))
    results.update({"mode": cfg["project"]["mode"], "n_clean": len(df)})
    for step in steps:
        t = time.time()
        log.info("Running %s ...", step)
        try:
            if step == "paired_boot": r = a_paired_boot(df, cfg, rng)
            elif step == "scenarios": r = a_scenarios(df, cfg, out_dir)
            elif step == "scenario1": r = a_scenario1(df, cfg)
            elif step == "thresholds": r = a_thresholds(df, cfg)
            elif step == "duration": r = a_duration(df, cfg, out_dir)
            elif step == "user_fe": r = a_user_fe(df, cfg)
            elif step == "video": r = a_video(df, cfg)
            elif step == "ame": r = a_ame(df, cfg)
            elif step == "invalid": r = a_invalid(raw, act_counts, video_prior, cfg)
            elif step == "extras": r = a_extras(df, raw, act, cfg)
            elif step == "zero_play": r = a_zero_play(df, cfg, out_dir)
        except Exception as e:  # keep going; report the failure in the JSON
            log.exception("Step %s failed", step)
            r = {"error": repr(e)}
        results[step] = _clean_json(r)
        log.info("%s done in %.1f s", step, time.time() - t)

    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    table = robustness_table(results)
    table.to_csv(out_dir / "robustness_table.csv", index=False)
    log.info("Robustness table:\n%s", table.round(3).to_string(index=False))
    log.info("Saved %s and %s (total %.1f s)", out_json, out_dir / "robustness_table.csv", time.time() - t0)
    return results


# --------------------------------------------------------------------------- #
def self_test():
    """Check fit_logit against statsmodels on simulated data (no real data needed)."""
    import statsmodels.formula.api as smf
    rng = np.random.default_rng(0)
    n, U = 20000, 60
    u = rng.integers(0, U, n)
    a = rng.normal(0, 0.7, U)[u]
    x1 = rng.binomial(1, 0.7, n)
    x2 = rng.normal(0, 1, n)
    tab = rng.integers(0, 3, n)
    eta = -1 + 1.2 * x1 - 0.5 * x2 + 0.3 * (tab == 1) + a
    y = rng.binomial(1, expit(eta))
    d = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "tab": tab, "u": u})
    sm = smf.logit("y ~ x1 + x2 + C(tab)", d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": u})
    X = np.column_stack([np.ones(n), x1, x2, tab == 1, tab == 2]).astype(float)
    f = fit_logit(X, y, u, ["Intercept", "x1", "x2", "t1", "t2"])
    order = ["Intercept", "x1", "x2", "C(tab)[T.1]", "C(tab)[T.2]"]
    assert np.allclose(f["params"].to_numpy(), sm.params[order].to_numpy(), atol=1e-6), (f["params"], sm.params)
    assert np.allclose(np.sqrt(np.diag(f["cov"])), sm.bse[order].to_numpy(), rtol=1e-4), (np.sqrt(np.diag(f["cov"])), sm.bse)
    # Fixed effect: compare with explicit user dummies.
    smfe = smf.logit("y ~ x1 + x2 + C(tab) + C(u)", d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": u}, maxiter=200)
    ffe = fit_logit(X[:, 1:], y, u, ["x1", "x2", "t1", "t2"], fe=u)
    assert np.allclose(ffe["params"].to_numpy(), smfe.params[["x1", "x2", "C(tab)[T.1]", "C(tab)[T.2]"]].to_numpy(), atol=1e-5)
    se_sm = smfe.bse[["x1", "x2"]].to_numpy()
    se_me = np.sqrt(np.diag(ffe["cov"]))[:2]
    print("no FE  params/SE match statsmodels: OK")
    print("user FE params match dummies: OK; SE ours", se_me.round(5), "statsmodels", se_sm.round(5))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--only", nargs="+", choices=ALL_STEPS, help="run only these analyses")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test(); return
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    log_file = Path(cfg["output"]["dir"]) / f"robustness_{cfg['project']['mode']}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.FileHandler(log_file, mode="w", encoding="utf-8"), logging.StreamHandler()])
    run(cfg, args.only or ALL_STEPS)


if __name__ == "__main__":
    main()
