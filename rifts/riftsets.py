"""Rift-level attributes and plate-boundary settings.

Functions here turn the point samples of ``scripts/08_rift_boundaries.py`` into one row per
rift, add the rift's geometry, duration and phase history from the outlines, and classify
its plate-boundary setting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SETTINGS = ["upper plate near trench", "lower plate near trench", "near divergent boundary",
            "near transform", "plate interior"]

NUMERIC = ["sz_dist_km", "conv_dist_km", "div_dist_km", "divcont_dist_km", "mor_dist_km", "trf_dist_km",
           "sz_conv_orth", "sz_bnd_orth", "conv_conv_orth", "div_conv_orth", "div_obliq",
           "plate_speed_cm_yr", "paleolat", "sz_len_1000km", "div_len_1000km", "div_cont_km"]


def phases(outl, min_overlap=0.5, min_gap_myr=5.0):
    """Rift phases: outlines that overlap by at least ``min_overlap`` of the smaller one and
    differ in onset age by at least ``min_gap_myr`` belong to one multi-phase rift.

    Returns outline_id, phase_group, n_phases, phase_index (1 = oldest), prev_end_gap_myr
    (onset of this phase minus end of the preceding one; negative if they overlap in time).
    """
    import geopandas as gpd
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = outl[["outline_id", "onset_ma", "end_ma", "geometry"]].reset_index(drop=True).to_crs("EPSG:6933")
    g["area"] = g.area
    pairs = gpd.sjoin(g[["geometry"]], g[["geometry"]], predicate="intersects", how="inner")
    pairs = pairs[pairs.index < pairs["index_right"]]
    i = pairs.index.to_numpy()
    j = pairs["index_right"].to_numpy()
    inter = np.array([g.geometry[a].intersection(g.geometry[b]).area for a, b in zip(i, j)])
    frac = inter / np.minimum(g["area"].to_numpy()[i], g["area"].to_numpy()[j])
    dt = np.abs(g["onset_ma"].to_numpy()[i] - g["onset_ma"].to_numpy()[j])
    keep = (frac >= min_overlap) & (dt >= min_gap_myr)
    n = len(g)
    m = coo_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(n, n))
    _, lab = connected_components(m, directed=False)
    g["phase_group"] = lab
    g["n_phases"] = g.groupby("phase_group")["outline_id"].transform("size")
    g = g.sort_values(["phase_group", "onset_ma"], ascending=[True, False])
    g["phase_index"] = g.groupby("phase_group").cumcount() + 1
    prev_end = g.groupby("phase_group")["end_ma"].shift(1)
    g["prev_end_gap_myr"] = prev_end - g["onset_ma"]
    return pd.DataFrame(g[["outline_id", "phase_group", "n_phases", "phase_index", "prev_end_gap_myr"]])


def _wmedian(x, w):
    """Weighted median of the finite values of ``x``."""
    ok = np.isfinite(x)
    if not ok.any():
        return np.nan
    x, w = x[ok], w[ok]
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return x[o][np.searchsorted(c, 0.5)]


def per_rift(samples: pd.DataFrame, stage="onset", lag=0, in_model_only=True):
    """Weighted median over each rift's points of the numeric predictors; modal trench side."""
    s = samples[(samples["stage"] == stage) & (samples["lag_myr"] == lag)]
    if in_model_only:
        s = s[s["in_model"]]
    s = s.assign(abs_paleolat=s["paleolat"].abs())
    cols = [c for c in NUMERIC + ["abs_paleolat"] if c in s]
    rows = []
    for oid, g in s.groupby("outline_id"):
        w = g["w_point"].to_numpy()
        r = {"outline_id": oid, "n_points": len(g), "time_ma": g["time_ma"].iat[0]}
        for c in cols:
            r[c] = _wmedian(g[c].to_numpy(float), w)
        side = g.groupby("sz_side")["w_point"].sum()
        r["sz_side"] = side.idxmax() if len(side) else "unknown"
        r["nearest_type"] = g["any_ftype"].mode().iat[0] if len(g) else ""
        rows.append(r)
    return pd.DataFrame(rows)


def classify(df, trench_km=1000.0, div_km=500.0, trf_km=300.0):
    """One plate-boundary setting per rift, in priority order of SETTINGS."""
    lab = np.full(len(df), "plate interior", object)
    trf = df["trf_dist_km"] <= trf_km
    div = df["div_dist_km"] <= div_km
    near_sz = df["sz_dist_km"] <= trench_km
    lab[trf] = "near transform"
    lab[div] = "near divergent boundary"
    lab[near_sz & (df["sz_side"] == "lower")] = "lower plate near trench"
    lab[near_sz & (df["sz_side"] == "upper")] = "upper plate near trench"
    return lab


ERAS = [(0, 250, "0-250 Ma"), (250, 540, "250-540 Ma"), (540, 1000, "540-1000 Ma"), (1000, 1800, "1000-1800 Ma")]


def era(age):
    out = np.full(len(age), "", object)
    for lo, hi, name in ERAS:
        out[(age >= lo) & (age < hi)] = name
    return out


MARGIN_TYPES = {"PassiveMargin", "InvertedPassiveMargin"}
MARGIN_FEATURES = {"ContinentalRiftBoundary", "PassiveContinentalBoundary"}


def fate(df):
    """Fate from the rift database: margin (rifting led to breakup), active, or failed rift."""
    margin = df["rift_subtype"].isin(MARGIN_TYPES) | df["feature_type"].isin(MARGIN_FEATURES)
    return np.where(margin, "margin", np.where(df["is_active"].astype(bool), "active", "failed rift"))


def outline_fates(outlines):
    """Released rift outlines in the column layout of ``rifts.context.read_outlines`` with ``fate``,
    ``feature_type``, ``rift_subtype`` and ``outline_id`` taken from each outline's own attributes.

    Every dated outline receives a fate, whether or not scripts/09 places it in the plate model.
    Joining the fate from rift_settings_<tag>.csv instead left the outlines that scripts/09 cannot
    place without a fate, and they dropped out of every margin and failed-rift comparison
    (70 outlines with the September settings, 62 with those of December 2026)."""
    out = outlines.copy()
    df = out.rename(columns={"GPGIM_SUBT": "rift_subtype", "GPGIM_TYPE": "feature_type"})
    out["fate"] = fate(df)
    out["feature_type"] = df["feature_type"].to_numpy()
    out["rift_subtype"] = df["rift_subtype"].to_numpy()
    out["outline_id"] = out["RIFTID"].to_numpy()
    return out


def classes(df):
    """Rate and obliquity classes of the boundaries nearest to each rift (full rates, cm/yr)."""
    out = pd.DataFrame(index=df.index)
    sz = df["sz_conv_orth"]
    out["sz_rate_class"] = pd.cut(sz, [-np.inf, 3, 6, np.inf], labels=["slow (<3)", "moderate (3-6)", "fast (>6)"])
    dv = df["div_conv_orth"].abs()
    out["div_rate_class"] = pd.cut(dv, [-np.inf, 1, 3, 6, np.inf],
                                   labels=["very slow (<1)", "slow (1-3)", "intermediate (3-6)", "fast (>6)"])
    out["div_obliq_class"] = pd.cut(df["div_obliq"], [-np.inf, 20, 45, np.inf],
                                    labels=["orthogonal (<20)", "oblique (20-45)", "highly oblique (>45)"])
    out["plate_speed_class"] = pd.cut(df["plate_speed_cm_yr"], [-np.inf, 2, 5, np.inf],
                                      labels=["slow plate (<2)", "moderate (2-5)", "fast plate (>5)"])
    return out


# Major settings for mapping and counting rifts. The plate-boundary setting comes from the
# reconstruction at rift onset (``classify``); the craton edge from the present-day distance
# between a point inside the rift outline and the nearest craton outline, which moves with the
# rift. An overriding-plate rift near a trench keeps that class wherever it lies; otherwise a
# rift within ``edge_km`` of a craton edge is a craton-edge rift, and the remaining rifts keep
# their plate-boundary setting.
MAJOR_SETTINGS = ["overriding plate near trench", "craton edge", "near divergent boundary",
                  "other plate boundary", "plate interior away from craton edges",
                  "setting not resolved"]


def major_setting(setting, craton_km, edge_km=200.0):
    """One major setting per rift from its onset setting and its signed craton-edge distance."""
    setting = pd.Series(setting).reset_index(drop=True)
    d = pd.Series(np.asarray(craton_km, float))
    out = np.full(len(setting), "setting not resolved", object)
    known = setting.notna().to_numpy()
    out[known & (setting == "plate interior").to_numpy()] = "plate interior away from craton edges"
    out[known & setting.isin(["lower plate near trench", "near transform"]).to_numpy()] = "other plate boundary"
    out[known & (setting == "near divergent boundary").to_numpy()] = "near divergent boundary"
    out[known & (d.abs() <= edge_km).to_numpy()] = "craton edge"
    out[known & (setting == "upper plate near trench").to_numpy()] = "overriding plate near trench"
    return out
