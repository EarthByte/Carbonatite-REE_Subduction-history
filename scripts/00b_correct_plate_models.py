#!/usr/bin/env python
"""Correct the appearance ages of static polygons that host dated deposits or rifts older than the
polygon, where the rotation file itself holds the polygon's plate fixed to its parent.

A site is reconstructed only while the static polygon beneath it exists. In the plate models used
here some polygons appear later than the deposits or rifts they host although the rotation file keeps
their plate fixed to its parent plate well before that age (the Lufilian Belt, plate 77012, appears at
750 Ma but is held fixed to the Congo Craton back to 1010 Ma, so the Central African Copperbelt, with
host ages of 850-900 Ma, was dropped). For every such polygon this script moves its appearance age back
to the age of the oldest dated site it hosts, provided the rotation file holds its plate fixed to the
same parent back to that age (relative rotation constant within 1 degree, the parent having a rotation
at that age). Where a dated site is
older than the plate's last rotation and the plate's last offset from its parent is at most 5 degrees,
a rotation that keeps the plate at that offset is added back to the age of the oldest such site, and
the polygon's appearance age is moved to that age. Polygons whose plate moves relative to its parent,
or changes parent, before the polygon appears are terranes the model places nowhere before accretion,
and are left unchanged. Evidence is the dated deposits of every compilation (data/derived/deposits*.parquet)
and the onset ages of the rift outlines.

The corrected static polygons and rotation files are written to
data/plate_models_corrected/<model>/ (StaticPolygons/, Rotations/ with the original files and
corrections.rot), with corrections.csv listing every changed polygon, its plate, parent, old and new
appearance age, the rule applied and the evidence. rifts/models.py reads these layers in place of the
originals when they exist; topologies are always read from the original model.

    python scripts/00b_correct_plate_models.py --propose   # candidates, for review
    python scripts/00b_correct_plate_models.py             # apply config/static_polygon_corrections.csv

The corrections applied are those marked "apply" in config/static_polygon_corrections.csv, which records for
each candidate polygon the decision and its geological reason. Candidates are not applied automatically,
because a rotation that holds a plate fixed to its parent can be a placeholder for a terrane whose motion
before accretion the model does not describe (island arcs, exotic and peri-Gondwanan terranes).
"""
import argparse
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pygplates
import yaml

ROOT = Path(__file__).resolve().parents[1]
FIXED_DEG = 1.0        # relative rotation counted as constant ("fixed to the parent") within this
FROZEN_MAX_DEG = 5.0   # largest last offset from the parent for which a plate is carried beyond its rotation sequence
STEP = 5.0             # Myr, sampling of the relative rotation


def rotation_sequences(files):
    """Moving plate -> sorted list of (time, fixed plate) of every total-rotation pole."""
    seq = defaultdict(list)
    for fn in files:
        for line in open(fn, errors="ignore"):
            p = line.split()
            if len(p) >= 6 and p[0].lstrip("-").isdigit():
                try:
                    seq[int(p[0])].append((float(p[1]), int(p[5])))
                except ValueError:
                    pass
    return {k: sorted(v) for k, v in seq.items()}


def fixed_plate_at(seq, pid, t):
    fx = None
    for tt, f in seq.get(pid, []):
        fx = f
        if tt >= t:
            break
    return fx


def attached_extent(rot, seq, pid, begin):
    """Oldest age T >= begin back to which ``pid`` keeps the fixed plate it has at ``begin`` with a
    relative rotation constant within FIXED_DEG, and that parent has a rotation; with the parent,
    the relative rotation at T and whether T is the end of the plate's rotation sequence."""
    s = seq.get(pid)
    if not s or pid <= 0:
        return None
    tend = s[-1][0]
    par = fixed_plate_at(seq, pid, begin)
    r0 = rot.get_rotation(float(begin), pid, 0.0, par, use_identity_for_missing_plate_ids=False)
    if r0 is None:
        return None
    T = begin
    for t in np.arange(begin + STEP, tend + 1e-6, STEP).tolist() + [tend]:
        if t <= T:
            continue
        if fixed_plate_at(seq, pid, t) != par:
            break
        r = rot.get_rotation(float(t), pid, 0.0, par, use_identity_for_missing_plate_ids=False)
        rp = rot.get_rotation(float(t), par, use_identity_for_missing_plate_ids=False)
        if r is None or rp is None:
            break
        if abs((r0.get_inverse() * r).get_lat_lon_euler_pole_and_angle_degrees()[2]) > FIXED_DEG:
            break
        T = t
    rel = rot.get_rotation(float(T), pid, 0.0, par, use_identity_for_missing_plate_ids=False)
    return dict(par=par, T=float(T), rel=rel, at_end=abs(T - tend) < 1e-6)


def parent_has_rotation(rot, par, t):
    return rot.get_rotation(float(t), par, use_identity_for_missing_plate_ids=False) is not None


def evidence(cfg_root):
    d = []
    for f in sorted((cfg_root / "data" / "derived").glob("deposits*.parquet")):
        t = pd.read_parquet(f, columns=["dep_id", "name", "dclass", "lon", "lat", "age_ma"])
        t["kind"] = "deposit"
        d.append(t.rename(columns={"dep_id": "site_id"}))
    ev = pd.concat(d, ignore_index=True).drop_duplicates(["site_id"])
    try:
        import geopandas as gpd
        g = gpd.read_file(cfg_root / "data" / "derived" / "rift_outlines.gpkg", layer="outlines")
        rp = g.geometry.representative_point()
        ev = pd.concat([ev, pd.DataFrame({"site_id": g["outline_id"], "name": g["rift_name"], "dclass": "rift",
                                          "lon": rp.x, "lat": rp.y, "age_ma": g["onset_ma"], "kind": "rift onset"})],
                       ignore_index=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  rift outlines not read ({exc}); deposits only")
    return ev[np.isfinite(ev["age_ma"].astype(float))].reset_index(drop=True)


def correct(name, src, dst, ev, decisions=None):
    rot_files = sorted(str(p) for p in (src / "Rotations").glob("*.rot"))
    sp_files = sorted(str(p) for p in (src / "StaticPolygons").glob("*.gpml*"))
    rot = pygplates.RotationModel(rot_files)
    seq = rotation_sequences(rot_files)
    fcs = [pygplates.FeatureCollection(f) for f in sp_files]
    feats = [f for fc in fcs for f in fc]
    # the polygon each site falls in, as rifts/models.py assigns it (the partitioner over the present-day
    # polygons); feature IDs are not unique in these files, so the feature is identified by its index,
    # among those with the partitioner's plate ID, name and valid time whose geometry holds the point
    partitioner = pygplates.PlatePartitioner(feats, rot)
    key = defaultdict(list)
    for i, f in enumerate(feats):
        key[(f.get_reconstruction_plate_id(), f.get_name(), tuple(float(x) for x in f.get_valid_time()))].append(i)
    owner = []
    for lo, la in zip(ev["lon"].astype(float), ev["lat"].astype(float)):
        pt = pygplates.PointOnSphere(float(la), float(lo))
        poly = partitioner.partition_point(pt)
        if poly is None:
            owner.append(None)
            continue
        f = poly.get_feature()
        cand = key[(f.get_reconstruction_plate_id(), f.get_name(), tuple(float(x) for x in f.get_valid_time()))]
        hit = [i for i in cand if any(g.is_point_in_polygon(pt) for g in feats[i].get_geometries()
                                      if isinstance(g, pygplates.PolygonOnSphere))]
        owner.append(hit[0] if hit else cand[0])
    ev = ev.assign(feature_id=owner)
    by_id = dict(enumerate(feats))
    log, frozen = [], []
    for fid, g in ev.dropna(subset=["feature_id"]).groupby("feature_id"):
        f = by_id[int(fid)]
        fid = f.get_feature_id().get_string()
        b, e = f.get_valid_time()
        begin = float(b) if np.isfinite(float(b)) else 4600.0
        old = g[g["age_ma"].astype(float) > begin + 1e-6]
        if not len(old):
            continue
        pid = f.get_reconstruction_plate_id()
        ext = attached_extent(rot, seq, pid, begin)
        if ext is None or ext["T"] <= begin:
            log.append(dict(feature_id=fid, polygon=f.get_name(), plate=pid, parent=None if ext is None else ext["par"],
                            old_begin_ma=begin, proposed_begin_ma=begin, applied=False, decision="no candidate", rule="unchanged: plate moves relative to its parent, "
                            "changes parent or has no rotation before the polygon appears",
                            n_sites=len(old), oldest_site_ma=float(old["age_ma"].max()),
                            sites="; ".join(f"{r.name} ({r.dclass}, {r.age_ma:.0f} Ma)" for r in old.head(8).itertuples())))
            continue
        within = old[old["age_ma"].astype(float) <= ext["T"] + 1e-6]
        new = min(ext["T"], float(np.ceil(within["age_ma"].astype(float).max()))) if len(within) else begin
        rule = "fixed to parent %d back to %.0f Ma; extended to the oldest site it hosts" % (ext["par"], ext["T"])
        beyond = old[old["age_ma"].astype(float) > ext["T"] + 1e-6]
        if len(beyond) and ext["at_end"]:
            ang = abs(ext["rel"].get_lat_lon_euler_pole_and_angle_degrees()[2])
            E = float(np.ceil(beyond["age_ma"].astype(float).max()))
            if ang <= FROZEN_MAX_DEG and parent_has_rotation(rot, ext["par"], E):
                la, lo, an = ext["rel"].get_lat_lon_euler_pole_and_angle_degrees()
                frozen.append((pid, ext["T"], E, la, lo, an, ext["par"], f.get_name()))
                new = E
                rule += "; carried at its last offset (%.1f deg) from parent %d to %.0f Ma" % (ang, ext["par"], E)
        kept_out = old[old["age_ma"].astype(float) > new + 1e-6]
        k = (int(pid), str(f.get_name()), float(begin))
        decision, reason = "candidate", ""
        if decisions is not None:
            dec = decisions.get(k)
            decision = "not listed" if dec is None else dec["decision"]
            reason = "" if dec is None else dec.get("reason", "")
            if dec is not None and np.isfinite(float(dec.get("new_begin_ma", np.nan))):
                new = float(dec["new_begin_ma"])
        applied = decisions is not None and decision == "apply"
        if applied:
            f.set_valid_time(new, e)
        elif frozen and frozen[-1][0] == pid and frozen[-1][7] == f.get_name():
            frozen.pop()                      # no rotation extension for a polygon that is not corrected
        log.append(dict(feature_id=fid, polygon=f.get_name(), plate=pid, parent=ext["par"], old_begin_ma=begin,
                        proposed_begin_ma=new, applied=applied, decision=decision, reason=reason, rule=rule,
                        n_sites=len(old), oldest_site_ma=float(old["age_ma"].max()), n_sites_still_older=len(kept_out),
                        sites="; ".join(f"{r.name} ({r.dclass}, {r.age_ma:.0f} Ma)" for r in old.head(8).itertuples())))
    lg = pd.DataFrame(log).sort_values(["proposed_begin_ma"], ascending=False)
    dst.mkdir(parents=True, exist_ok=True)
    if decisions is None:
        lg.to_csv(dst / "candidates.csv", index=False)
        n = int((lg["proposed_begin_ma"] > lg["old_begin_ma"]).sum())
        print(f"{name}: {n} candidate corrections written to {dst / 'candidates.csv'}")
        return lg
    (dst / "StaticPolygons").mkdir(parents=True, exist_ok=True)
    (dst / "Rotations").mkdir(parents=True, exist_ok=True)
    for fc, fn in zip(fcs, sp_files):
        out = dst / "StaticPolygons" / Path(fn).name
        part = out.with_name(out.name + ".partial" + out.suffix)
        fc.write(str(part))
        part.replace(out)
    for fn in rot_files:
        shutil.copy2(fn, dst / "Rotations" / Path(fn).name)
    # one extension per plate: the oldest age needed
    ext_by = {}
    for r in frozen:
        if r[0] not in ext_by or r[2] > ext_by[r[0]][2]:
            ext_by[r[0]] = r
    lines = ["! Rotations added by scripts/00b_correct_plate_models.py: each plate is carried at its last offset",
             "! from its parent beyond the end of its rotation sequence, back to the oldest dated site it hosts."]
    for pid, T, E, la, lo, an, par, nm in ext_by.values():
        lines += [f"{pid} {T:.4f} {la:.4f} {lo:.4f} {an:.4f} {par} ! {nm} (extension start)",
                  f"{pid} {E:.4f} {la:.4f} {lo:.4f} {an:.4f} {par} ! {nm} (extension end)"]
    (dst / "Rotations" / "corrections.rot").write_text("\n".join(lines) + "\n")
    lg.to_csv(dst / "corrections.csv", index=False)
    print(f"{name}: {int(lg['applied'].sum())} polygons corrected, {len(ext_by)} rotation sequences extended; "
          f"log in {dst / 'corrections.csv'}")
    missing = set(decisions) - set(zip(lg["plate"].astype(int), lg["polygon"].astype(str), lg["old_begin_ma"].astype(float)))
    if missing:
        print(f"  {len(missing)} listed corrections match no polygon with older sites in {name}: {sorted(missing)[:5]}")
    return lg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--propose", action="store_true",
                    help="only write the candidate corrections (data/plate_models_corrected/<model>/candidates.csv)")
    a = ap.parse_args()
    root = Path(a.root)
    cfg = yaml.safe_load(open(root / "config" / "config.yaml"))
    src_dir = root / cfg["paths"]["pmm_data_dir"]
    dst_dir = root / cfg["paths"].get("pmm_corrected_dir", "data/plate_models_corrected")
    ev = evidence(root)
    print(f"{len(ev)} dated sites ({(ev['kind'] == 'deposit').sum()} deposits, {(ev['kind'] != 'deposit').sum()} rift onsets)")
    decisions = None
    if not a.propose:
        t = pd.read_csv(root / "config" / "static_polygon_corrections.csv")
        decisions = {(int(r.plate), str(r.polygon), float(r.old_begin_ma)): r._asdict() for r in t.itertuples(index=False)}
        print(f"{(t['decision'] == 'apply').sum()} corrections to apply from config/static_polygon_corrections.csv")
    for key in ("mantle", "paleomag"):
        name = cfg["models"][key]["name"]
        correct(name, src_dir / name, dst_dir / name, ev, decisions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
