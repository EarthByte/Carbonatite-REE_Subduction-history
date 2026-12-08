#!/usr/bin/env python
"""Rift outlines from GloRiDa structures, for display and release in place of the structures.

Writes ONE GeoPackage, data/derived/rift_outlines.gpkg, with two layers:
  outlines       concave (alpha-shape) outline of every rift, with public attributes
  convex_hulls   convex hull of every rift, for comparison
and the table data/derived/rift_outline_metrics.csv. The link from outline_id to the GloRiDa
rift UUID goes to private/rift_outline_ids.csv.

  python scripts/06_rift_outlines.py --sweep     # compare max-edge lengths first
  python scripts/06_rift_outlines.py             # write the outlines
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rifts.common import ROOT, load_config  # noqa: E402
from rifts.context import RIFT_TYPES, read_glorida  # noqa: E402
from rifts.outlines import rift_outline  # noqa: E402

PUBLIC = {"RIFTNAME": "rift_name", "RIFTSYSTEM": "rift_system", "GEOREGION": "region",
          "GPGIM_TYPE": "feature_type", "GPGIM_SUBT": "rift_subtype", "DATAQUALIT": "data_quality",
          "SYNRIFTVOL": "synrift_volcanics", "onset_ma": "onset_ma", "onset_unc_ma": "onset_unc_ma",
          "end_ma": "end_ma"}


def run(g, o):
    """Build the outline of every GloRiDa polygon in ``g`` with the options ``o`` (config rift_outlines).
    Returns a table of per-polygon metadata, with the error message where the build failed (recorded,
    never dropped), and the lists of concave and convex outlines."""
    rows, conc, conv = [], [], []
    for i, geom in enumerate(g.geometry):
        try:
            c, v, m = rift_outline(geom, o["spacing_km"], o["max_edge_km"], o["pad_km"],
                                   o["smooth_km"], o["simplify_km"])
        except Exception as e:                     # recorded, never silently dropped
            c = v = None
            m = {"error": str(e)[:200]}
        rows.append(m)
        conc.append(c)
        conv.append(v)
        if i % 250 == 0:
            print(f"  {i}/{len(g)}", flush=True)
    return pd.DataFrame(rows), conc, conv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--sweep", action="store_true", help="summarise outlines for several max-edge lengths")
    args = ap.parse_args()
    cfg = load_config(args.config)
    o = cfg["outlines"]
    g = read_glorida(cfg["paths"]["rift_db_file"])
    g = g[g["GPGIM_TYPE"].isin(RIFT_TYPES)].reset_index(drop=True)
    print(f"{len(g)} rift features")
    der = cfg["paths"]["derived"]

    if args.sweep:
        out = []
        for L in o["sweep_max_edge_km"]:
            m, _, _ = run(g, dict(o, max_edge_km=L))
            out.append(dict(max_edge_km=L,
                            median_empty_concave=m["empty_frac_concave"].median(),
                            p90_empty_concave=m["empty_frac_concave"].quantile(0.9),
                            median_empty_convex=m["empty_frac_convex"].median(),
                            p90_empty_convex=m["empty_frac_convex"].quantile(0.9),
                            multi_part_share=(m["n_parts"] > 1).mean(),
                            total_area_ratio=m["area_concave_km2"].sum() / m["area_convex_km2"].sum()))
            print(out[-1], flush=True)
        path = der / "rift_outline_sweep.csv"
        pd.DataFrame(out).to_csv(path, index=False)
        print(f"wrote {path}")
        return

    import geopandas as gpd
    m, conc, conv = run(g, o)
    ids = [f"GRO{i + 1:05d}" for i in range(len(g))]
    attrs = g[list(PUBLIC)].rename(columns=PUBLIC).reset_index(drop=True)
    attrs.insert(0, "outline_id", ids)
    attrs["is_active"] = g["ISACTIVE"].astype(str).str.lower().isin(["1", "true", "1.0"]).to_numpy()
    for k in ("area_concave_km2", "width_eq_km", "width_rect_km", "length_rect_km", "n_parts"):
        attrs[k] = m[k].to_numpy() if k in m else np.nan
    attrs = attrs.rename(columns={"area_concave_km2": "area_km2"})
    ok = np.array([c is not None and not c.is_empty for c in conc])
    outl = gpd.GeoDataFrame(attrs[ok], geometry=[c for c in np.array(conc, object)[ok]], crs="EPSG:4326")
    hull = gpd.GeoDataFrame(attrs[ok][["outline_id"]], geometry=[c for c in np.array(conv, object)[ok]],
                            crs="EPSG:4326")
    final = der / "rift_outlines.gpkg"
    tmp = final.with_name("rift_outlines.partial.gpkg")
    der.mkdir(parents=True, exist_ok=True)
    outl.to_file(tmp, layer="outlines", driver="GPKG")
    hull.to_file(tmp, layer="convex_hulls", driver="GPKG")
    tmp.replace(final)
    from rifts.common import write_provenance
    write_provenance(final)
    m.insert(0, "outline_id", ids)
    m.to_csv(der / "rift_outline_metrics.csv", index=False)
    priv = ROOT / "private"
    priv.mkdir(exist_ok=True)
    pd.DataFrame({"outline_id": ids, "riftid": g["RIFTID"].to_numpy(),
                  "age_ok": g["age_ok"].to_numpy()}).to_csv(priv / "rift_outline_ids.csv", index=False)
    print(f"wrote {final} ({ok.sum()} outlines, {(~ok).sum()} failed)")
    print(m[["empty_frac_concave", "empty_frac_convex", "width_eq_km", "width_rect_km"]].describe().round(2))


if __name__ == "__main__":
    main()
