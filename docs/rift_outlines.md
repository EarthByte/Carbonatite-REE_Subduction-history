# Rift outlines

The rift outlines are the released representation of the GloRiDa rift database (v1.0a,
21 July 2025; 1,548 rifts built from 18,086 mapped structures). They show where each rift
is, how large it is and when it was active. The mapped structures cannot be recovered from
them. Every analysis in this project that uses rifts reads the outlines, so the published
results can be reproduced from the published outlines alone.

## Method

`rifts/outlines.py`, run by `scripts/06_rift_outlines.py`, builds one outline per rift
feature (1,499 features of type continental rift, rift boundary, fault or passive continental
boundary). There are five steps.

1. **Densify and project.** The structures of a rift are densified to 5 km vertex spacing.
   They are then projected to a Lambert azimuthal equal-area projection centred on the
   rift's mean position on the sphere. Areas are exact in this projection, distances are
   accurate across a rift, and the antimeridian plays no role.
2. **Alpha shape.** The densified vertices are triangulated (Delaunay). Only triangles
   whose longest edge is shorter than 100 km are kept, and their union forms the core of
   the outline. Gaps and embayments wider than 100 km stay open, so a bent, branched or
   segmented rift is not filled across the empty ground between its arms. Sub-basins
   separated by more than 100 km remain separate polygons of the same outline.
3. **Coverage.** The core is widened by 10 km, because basin fill extends beyond the
   bounding faults. Vertices still outside it (short, isolated or perfectly straight
   structures that cannot be triangulated) are covered by the 10 km-padded convex hull of
   their cluster. Every structure lies inside its outline; this is tested.
4. **Smoothing.** A 5 km closing and opening removes slivers and pinholes. The outline is
   then simplified to a 2 km vertex tolerance.
5. **Output.** The outline is projected back to geographic coordinates. An outline that
   crosses the antimeridian is split into pieces on either side of it.

The convex hull of every rift, padded by the same 10 km, is computed alongside for
comparison.

The 100 km edge limit is chosen by measurement. Table 1 compares edge limits from 25 to
250 km on two properties. The first is the *empty fraction*: the share of an outline's
area lying more than 25 km from any mapped structure, which measures how much ground the
outline claims that the database does not support. The second is the share of rifts
whose outline breaks into several parts. Short limits give outlines with no empty ground,
but they fragment (46 % multi-part at 25 km) and follow individual structures closely,
which defeats the purpose of an outline. Long limits approach the convex hull. At 100 km,
about the median width of a GloRiDa rift, the median empty fraction is 1.6 % and 90 % of
outlines have less than 18 % empty area. One rift in ten has more than one part. The convex
hulls, by comparison, have a median empty fraction of 7.8 %, and one in ten is more than
56 % empty. Convex hulls are unsuitable for curved and branched rifts: the Mid-Continent
Rift, Benue Trough and Western Trans-Baikalian rift have convex hulls that are 46–73 %
empty against 3–7 % for their outlines. Summed over the database, the outlines cover 32 %
of the convex-hull area.

**Table 1.** Outline properties against the alpha-shape edge limit (1,499 rifts).

| Edge limit (km) | Median empty fraction | 90th percentile | Multi-part share | Area / convex-hull area |
|---|---|---|---|---|
| 25 | 0.000 | 0.000 | 0.46 | 0.19 |
| 50 | 0.000 | 0.001 | 0.28 | 0.23 |
| 75 | 0.005 | 0.076 | 0.17 | 0.28 |
| **100** | **0.016** | **0.175** | **0.10** | **0.32** |
| 150 | 0.037 | 0.309 | 0.06 | 0.39 |
| 250 | 0.063 | 0.421 | 0.03 | 0.48 |
| convex hull | 0.078 | 0.565 | – | 1.00 |

## Rift widths

Each outline carries two width measures.

- `width_rect_km` and `length_rect_km` are the short and long sides of the minimum-area
  rotated rectangle around the structures. This is the definition used by the GloRiDa
  width workflow (`GloRiDa/scripts/rift_width_workflow.py`), and the two agree on rifts
  common to v0.9 and v1.0a (r = 0.82; median ratio 1.00). Because the rectangle has to
  enclose every structure, curved or arcuate rifts get widths near their full extent.
- `width_eq_km` is the footprint width 2A/P − 2 × 10 km. Here A and P are the area and
  perimeter of the outline, and the 10 km padding is removed from each side. For an
  elongate shape 2A/P is its width, whether the shape is straight or curved. This measure
  follows a bent rift, and it is zero for a rift mapped as a single structure.

The median rectangle width is 82 km and the median footprint width 25 km. The two differ
most for strongly curved rifts, where the rectangle reports the size of the bend rather
than the width of the basin.

## Released attributes

`data/derived/rift_outlines.gpkg` has two layers. The `outlines` layer carries these
attributes: `outline_id`, `rift_name`, `rift_system`, `region`, `feature_type`,
`rift_subtype`, `data_quality`, `synrift_volcanics`, `onset_ma`, `onset_unc_ma`, `end_ma`,
`is_active`, `area_km2`, `width_eq_km`, `width_rect_km`, `length_rect_km` and `n_parts`.
The `convex_hulls` layer holds the comparison hulls. Onset is the database's mean syn-rift
onset age. End is the mean syn-rift end age, set to 0 for active rifts and left empty where
the end of rifting is not known. Three rifts whose end age exceeds their onset age carry no
ages.

## Analyses on outlines

Host-rift context (`scripts/01b_geological_context.py`, `context.rift_source: outlines`)
measures a point's distance to a rift as 0 inside the outline and as the distance to the
outline boundary outside it. Compared with the same join on the raw structures, the two
agree closely:

- distances to the age-compatible rift correlate at r = 0.992;
- rift-stage labels agree for 98.8 % of 24,896 points;
- district-weighted syn-rift shares agree to within 0.01 for every deposit class and its
  null set.
