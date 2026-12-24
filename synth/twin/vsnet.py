"""The physiological anatomy of the earlier still-image generator (vesselscene.anatomy) as a twin network.

vesselscene grows the conjunctival and episcleral vessels by anatomical rules (episcleral trunks and a deep plexus, a
web of long arterioles and venules joined by forks and arcades, collecting veins, arteriole-venule pairs and bundles,
twigs, a capillary mesh with thoroughfare channels, Murray calibres, branch angles from the flow split, tortuosity by
class, calibre and depth as profiles along each vessel) in units of capillary diameters. Here that graph becomes what
hsnet.generate returns, so that everything downstream of the network is the twin's, unchanged: the flow solve with
the in vivo viscosity law and phase separation, the red cells, the camera, the eye's motion, the raw bursts and the
truth files.

    scene, net, E, info = vsnet.generate(seed, width_px, height_px, margin_um, params=vsnet.V1)

Units: one capillary diameter is P["dc_um"] µm in the tissue plane and for calibres; depths are P["z_um_per_dc"] µm
per capillary diameter plus P["z_offset_um"]. The anatomy is grown over the field plus the margin (vesselscene's
"frame"), with vesselscene's own padded domain beyond, so vessels enter and leave as in a recording and the eye's
motion never shows the end of the tissue.

Flow: the boundary nodes are vesselscene's inlets and outlets, with its boundary pressures (0..1) mapped to mmHg and
scaled so that the median red-cell speed of the vessels 10-40 µm wide is P["speed_mm_s"] (the flow is linear in the
pressure scale); the flow itself is the twin's solve.

Named vessels (the truth's `vessel`): edges joined through a junction when one continues the other (the straightest
pair at each node, turning less than 35 degrees, calibres within a factor of 2).
"""
from __future__ import annotations
import dataclasses, math
import numpy as np
from ..anatomy import Scene
from .. import network as snet
from . import hsnet

KIND = {"capillary": "capillary", "arteriole": "arteriole", "venule": "venule", "episcleral_artery": "episcleral artery",
        "episcleral_vein": "episcleral vein"}

# the earlier generator's calibrated optics and blood (its last parameter set): the base the V sets start from
G9_OPTICS = dict(psf_sigma_px=0.9, glints=1, mu_scale=1.0, motion_bound_px=6.0, saccade_rate_hz=0.0, focus_depth_um=170.0, defocus_um_per_um=0.14)
G9_PHYSIOLOGY = dict(inflow_discharge_haematocrit=0.4, clump_amplitude=0.5, clump_length_um=35.0)

# V0: vesselscene's healthy preset as it is (calibrated on dense stills), at the recordings' scale
V0 = dict(dc_um=6.5, z_um_per_dc=6.0, z_offset_um=0.0, speed_mm_s=0.6, anatomy={}, optics=dict(G9_OPTICS),
          physiology=dict(G9_PHYSIOLOGY), tree=None, render=dict(slabs="fine", sag_levels=2, settle_cells=True, lanes=True, carry_through=True))


# V1: calibrated on four reference recordings through a realism scorecard (shape and contrast statistics).
#   scale: one capillary diameter is 13 µm at the recordings' 3.26 µm/px (their median vessel is 32 µm wide);
#   depth: the anatomy's depths (in capillary diameters) are laid 2.5 µm apart from 70 µm down; the focal plane is at
#          140 µm, in the web of small arterioles and venules: the capillary mesh above it and the collecting veins
#          and episcleral vessels below it are softer, as the recordings' thinnest lines and widest veins are;
#   direction: the web runs along the strip (the recordings' skeleton direction is within 10 degrees of it);
#   optics: a point spread of 1.5 px (the thinnest lines of single recorded frames are 6 px wide with edges of
#          1.6-1.7 px); blood 0.92 times synth's absorption and light that never reaches a vessel's depth (veil) with a
#          1/e depth of 400 µm: with the recordings' gamma of 1.0 this gives their contrast against width up to 45 µm
#          of lumen without flattening the floors of wide veins;
#   light: the lamp's fall-off over the sensor is stronger than in the earlier burst (the strips' background runs from
#          0.49 to 0.74 of its brightest part; 0.52 over the full sensor gives 0.6-0.65 in a strip);
#   veins: lumens flatter than wide from 60 µm of width (depth / width down to 0.35-0.45 at 180 µm): the recordings'
#          darkness stops growing there while the floors of wide veins stay rounded;
#   anatomy: a sparser web than the dense stills the earlier generator was set on, wider collecting veins, courses
#          that meander, more arteriole-venule pairs, tributaries that run beside their vein before joining.
V1 = dict(dc_um=13.0, z_um_per_dc=2.5, z_offset_um=70.0, speed_mm_s=0.37, speed_exponent=0.1, speed_range=(0.15, 1.2),
          # the speed fit: no direction constraints (on the recordings' scale and density the constrained problem is
          # rarely feasible and its fallback left a tenth of the wide vessels nearly still); slow wide vessels weigh more
          speed_fit_directions=False, speed_slow_weight=5.0, speed_fit_reweights=12,
          optics=dict(psf_sigma_px=1.5, glints=1, mu_scale=0.92, scatter_veil_length_um=400.0, motion_bound_px=6.0, saccade_rate_hz=0.0,
                      focus_depth_um=140.0, defocus_um_per_um=0.14, illumination_p5_p95=0.52),
          physiology=dict(G9_PHYSIOLOGY, clump_amplitude=0.7), tree=None, orientation_deg=(0.0, 12.0),
          render=dict(slabs="fine", sag_levels=2, settle_cells=True, lanes=True, carry_through=True, retrim=True,
                      preview_slabs=(0.0, 85.0, 115.0, 145.0, 175.0, 205.0, 250.0, 320.0, 460.0, 1100.0)),     # a coarse preview: nine slabs, fine in the web
          alongside=dict(frac=0.25),
          anatomy=dict(web_ven_spacing=28.0, web_art_spacing=100.0, web_r_V=(1.0, 3.2), web_r_A=(1.0, 1.9), collect_r=(3.2, 6.0), collect_diam_max=14.0, p_collect_companion=0.6,
                       density_cv=0.2, channel_share=0.2, channel_diam=(1.25, 1.8), cap_diam=1.2, cap_diam_range=(1.0, 1.6), mesh_density=2.4e-4, twig_spacing=55.0, orient_field_sd_deg=18.0, web_angle_sd_deg=15.0, web_iso_frac=0.08, collect_depth_u=(0.75, 1.0),
                       twig_tip_r_A=(0.6, 0.9), web_arcade_r=(0.5, 0.8), web_p_pair_A2=0.4, bundle_rate=2.0, bundle_r=(0.7, 1.2), web_pair_gap=(0.25, 0.9), plexus_spacing=140.0,
                       n_deep_veins=1.5, n_deep_arteries=1.0,
                       web_fork_spacing=(90.0, 260.0), web_arcade_spacing=85.0, twig_len=(30.0, 80.0), twig_rmax=3.5, collect_rate=0.8,
                       vein_diam=(10.0, 22.0), web_p_pair_V=0.9, twig_pair_frac=0.3, tortuosity_gain=1.6, p_tortuous=0.2, web_tort_gain=0.9,
                       vein_aspect=(0.35, 0.45), vein_flat_r=(2.2, 7.0), web_heading_sd_deg=22.0, web_persistence=(30.0, 90.0)))


# V2: V1 with the two things the recordings show and V1 did not:
#   wide vessels wind (meander): of the vessels 40-80 µm wide and of those from 80 µm, a tenth of the length is at
#          least 10 % longer than its chord over six widths, with bends of about one width of radius; V1's wide veins
#          were long gentle arcs (2 % and 4 %);
#   red cells show: in single recorded frames the moving structure is as short along the vessel as one cell seen
#          through the point spread in the thinnest vessels (the autocorrelation halves in 3 px) and grows with the
#          lumen (4 to 5 px at 20-39 µm, 6 px above); its amplitude falls with the vessel's width as counting noise
#          does (22 % of the vessel's contrast under 20 µm, 11 % at 20-39 µm, 5 % at 39-78 µm, 3 % above); it spans
#          the lumen only up to about 30 µm of width, and there patches and gaps alternate like a string of beads.
#          V1 spaced the cells evenly (gamma gaps with a CV of 0.42) under a long, strong axial field (35 µm, 0.7)
#          that the parabolic-like profile then drew out: faint streaks 30 to 150 µm long, and no cell to be seen.
#          Here the cells of a segment start at random along it, in patches whose length follows the lumen
#          (twin.plug_cells: 0.4 of the width, 6 to 14 µm, amplitude 0.19, slow part removed), carried in lanes 26 µm
#          wide and stacked through the depth, and the profile is nearly a plug (axis 1.1 times the mean, as
#          aggregating blood at the venules' low shear), so a patch stays a patch while it travels.
V2 = dict(V1, name="V2", meander=dict(p_mid=0.5, p_wide=0.55, omega_deg=55.0, p_lead=0.8, lead_omega_deg=(60.0, 95.0)),
          # per patient (family.py): how strongly and how often its wide vessels wind; the recordings differ widely
          vary_meander=dict(gain=(0.75, 1.3, "log"), p_mid=(0.35, 0.65), p_wide=(0.4, 0.7)),
          physiology=dict(V1["physiology"], clump_length_um=12.0, clump_amplitude=0.19, aggregation_cv=0.9, profile_bluntness=20.0),
          render=dict(V1["render"], plugs=dict(amplitude=0.19, length_per_width=0.4, length_um=(6.0, 14.0), band=2.5), lanes=dict(lane_um=26.0, depth=True)))


# V3: V2 with the recordings' variation along a vessel, acquired as the reference recordings were.
#   acquisition "measured": the eye's motion and the focal plane as measured on the recordings (acq.py), on a patient
#             with enough tissue around the field for a recording that roams as they do (patient_margin_um);
#   level_dn  the recorder sets its exposure on the scene: a recording's mean is half the scale whatever its gain;
#   undulate  a vessel's calibre varies along it between its junctions (V2: FWHM CV along a vessel 0.09, contrast 0.16;
#             recordings 0.12-0.15 and 0.23-0.25), less for wide vessels, whose width V2 already varied enough;
#   mottle    the sclera's blotches of 20-100 µm are each patient's own, 0.9-1.2 of V2's (vary_mottle, family.py): the
#             three strips have what V2 has (band RMS of a raw frame's background at 16 and 32 px: 0.006-0.009 and
#             0.007-0.010 Np; V2 0.005-0.007 and 0.005-0.011);
#   smear, cell_step_frames  how a frame is integrated: three to six sub-exposures, each drawn through a line kernel
#             along its stretch of the eye's path, the cells stepped 0.4 frame at most (the measured motion is ten times
#             V2's: 24 point samples of a gaze shift of 100 px would show as copies, and cost eight frames' time);
#   texture_defocus  the sclera's texture blurs with the vessels when the focal plane leaves (SmearRenderer);
#   coarse_blur_from  on the graphics card a blur of 6 px or more is made on a coarser grid (gpucam.gaussian): frames
#             far from focus, which V2 never had, took four times a sharp frame's time.
# The optics of a single frame are V2's. Tried on the recordings' stabilised means and dropped on their single raw frames
# (the energy of the 1.5-3 px band over that of the 6-12 px band at each block's sharpest frames is
# 0.077-0.100 in the recordings, 0.073 in V2, 0.081 in V3):
#   a scattering halo (render["halo"]: share, sigma µm; with it "mu_gain", family.py) and soft red-cell column edges
#             (render["soft_edge"], twin.soften_lumen). They bring V2's thin-vessel contrast and edge widths in the
#             stabilised mean to the recordings' (0.084 -> 0.06, 3.0 -> 3.6 px), but halve the fine detail of a frame
#             (0.048): the recordings' mean is soft because the eye moves and the focus drifts, not because a frame is;
#   more deep trunks (anatomy deep_count_gain 1.4): the vessels over 80 µm came out fainter than any recording's;
#   a web that rises and dips half as much again along a vessel (anatomy web_depth_undulation 6, tissue_depth_sd 2.25):
#             it raised the contrast's variation along a vessel on stills, but put the median vessel of 40-80 µm 75 µm
#             from the nominal focal plane (V2: 26 µm), and the stabilised mean's mid-size contrast fell under the
#             recordings' (sharp3_c_mid 0.16 against 0.21-0.29);
#   a mottle up to 2.4 times V2's, after a full-frame recording's band power at 16-32 px (0.021, 0.025):
#             that power is the shadow of defocused vessels under the web, its sclera is as smooth as the strips'.
V3a = dict(V2, name="V3a", acquisition="measured", level_dn=2050.0, patient_margin_um=1200.0, vary_mottle=(0.9, 1.2),
           undulate=dict(amp=0.10, corr_um=(50.0, 140.0), d_full_um=35.0, d_none_um=75.0),
           render=dict(V2["render"], smear=dict(step_px=1.5, max_sub=6, line=True), cell_step_frames=0.4, coarse_blur_from=6.0, texture_defocus=True))
# V3 = V3a (above: the first sample) with four changes after that sample's review, judged on single raw
# frames of the reference recordings (one held out):
#   junctions  the lumens merge at a junction by position (junctions.py): a narrower vessel's cells are hidden only
#             inside a wider one's column, and every column ends in a cap at its node; V3a hid a stretch of the
#             narrower vessel measured along its own axis, which left a light gap on one side of the join and a
#             wedge open outside every bend, so a branch read as separate segments put end to end;
#   vein_aspect  wide vein lumens 0.7-0.9 as deep as wide (V1-V3a: 0.35-0.45, set on the stabilised means before the
#             acquisition was modelled; vesselscene v2's calibrated range is 0.7-0.9). The darkest 0.5 % of each
#             width class of dark structure on single frames: recordings 0.43-0.52 at 24-48 px and 0.41-0.49 at 48 px
#             and wider (darkest pixel 0.34-0.41); V3a 0.51-0.57 and 0.49-0.58 (0.44-0.55); V3 patient 401 0.42 and
#             0.36 (0.35), thin and mid classes unchanged. The widest vessels no longer level off at half contrast;
#   scatter   light from below the web is blurred by the tissue above it as 600 µm x (depth / 500 µm)^6 (synth: 16 µm
#             x (depth / 500)^1.5): unchanged down to 230 µm, 18-50 µm at the episcleral trunks' 280-330 µm, which the
#             recordings show as broad soft shadows; a crossing of two wide vessels at different depths loses its sharp
#             parallelogram;
#   lanes reach  each lane of a wide lumen shows the cells' axial pattern from anywhere along its segment: on short
#             segments the lanes fell into step (V2-V3a reach 120 µm, at most half the segment) and showed rungs
#             across the vessel, where the recordings show grain.
#   crossings two vessels from 30 µm that cross pass one under the other, their lumens clear in depth (_clear_crossings):
#             the anatomy's depths are laid a fifth as far apart as its widths, so 27-40 % of such crossings had lumens
#             through each other (in patient 402's field all three crossings of two vessels from 60 µm), two wide
#             vessels in one focal plane drawn as a sharp dark diamond. The deeper one now dips under the other, so it
#             is further from the focal plane and deeper in the tissue there, and its shadow is blurred; never below
#             335 µm (a trunk sent to 490 µm vanished into the blur as if cut off), the upper one rising at most 40 µm,
#             and crossings of two vessels below the web (230 µm) left alone (clearing them lifted deep vessels into focus).
#             A segment stays level for 0.75 of the widest lumen at each of its nodes before a dip eases in (a trunk that
#             dipped within 100 µm of its branch point drew the junction as a crisp block beside a faint trunk), and
#             two dips on one vessel closer than twice its width are joined (rising in between drew a dark block).
#   slabs     15 µm slabs from 250 to 340 µm (V3a: 250 / 280 / 320 / 380): a slab is blurred as at its middle depth, and
#             under the steep scatter law the coarse slabs jumped from 28 to 71 µm at 320 µm, where dipped vessels lie.
#             A coarse preview gets 280 / 310 / 340 for the same reason.
V3_SLABS = (0.0, 70.0, 85.0, 100.0, 115.0, 130.0, 145.0, 160.0, 175.0, 190.0, 205.0, 225.0, 250.0, 265.0, 280.0, 295.0, 310.0,
            325.0, 340.0, 380.0, 460.0, 600.0, 1100.0)
V3b = dict(V3a, name="V3b", anatomy=dict(V3a["anatomy"], vein_aspect=(0.7, 0.9)), crossing_clearance=dict(dmin_um=30.0, margin_um=8.0, slope=0.5, z_max_um=335.0, web_um=230.0, rise_max_um=40.0, node_clear=0.75, gap_um=200.0),
           render=dict(V3a["render"], junctions=True, scatter=dict(um_at_500=600.0, power=6.0), lanes=dict(V3a["render"]["lanes"], reach_um=1e9),
                       slabs=V3_SLABS, preview_slabs=(0.0, 85.0, 115.0, 145.0, 175.0, 205.0, 250.0, 280.0, 310.0, 340.0, 460.0, 1100.0)))
# V3 = V3b (above: the second sample) with five changes after that sample's review, each found on single raw
# frames of the twin against the reference recordings (one held out): steps in darkness along the truth's vessels,
# named by what lies there; a recording's frames carried to one frame by the truth's exact registration (what stands
# still while the cells flow); the texture and grain of vessels
# (edges, edge raggedness and grain of dark vessels, the same code on recordings and twin):
#   lanes by_volume  a lane's offset is taken along the blood's volume (twin.VolumeTable): V3b's half-segment reach drew a
#             tapering segment at its mean density everywhere, so the darkness stepped at a junction whose calibre is
#             blended (a 224 µm trunk crowded into its 182 µm end beside a 163 µm branch spread over the same 182 µm: a
#             darker block with a straight edge across the vessel, standing still in the tissue). The darkness change
#             across the nodes of vessels from 16 px: median 0.17 of their darkness, 90th percentile 0.50; now 0.09 and
#             0.25, as their calibre changes (0.10);
#   soft_slabs  each cell shared between the two slabs whose middles bracket its depth: blur and veil change with depth
#             continuously, where V3b stepped at every slab edge a vessel passes (a line across it each time);
#   crossings  a dip's (and a rise's) ramps at least 2.5 of the vessel's own widths (ramp_widths): over half a trunk's
#             width the change in blur and veil read as a step at each end of the dip;
#   soft_edge  wide red-cell columns with soft edges (twin.soften_lumen, q 0.3 from 40 to 120 µm; thin vessels as
#             before): the darkest vessels' edges were sharper and smoother than the recordings' (edge sigma 4.3-4.9 px
#             against 4.8-7.4, held out 5.1; edge wander 0.7 px against 1.0-1.7), and are 5.6-6.3 px and 0.8-1.2 px
#             in the third sample. q 0.6 overshot: wide vessels' edges went past the recordings' (5.6-7.3 px against
#             4.7-6.1) and single frames' fine band below them (0.94-1.11 against 1.15-1.58);
#   lanes nz_max 2  a wide lumen is divided through its depth in two lanes, not four: V3b's round veins averaged four
#             layers of patches into a grain weaker than the recordings' (0.038-0.045 of the contrast against
#             0.054-0.064 in the darkest vessels; 0.039-0.049 now, still short).
# Not taken: a blur growing from the optical centre. The recordings show none: the edges of mid-size vessels change by
# -0.32 to +0.12 px per 500 px from the centre of the strips, and the full-frame recordings are flat or
# soft both at the centre and in the corners.
V3 = dict(V3b, name="V3", crossing_clearance=dict(V3b["crossing_clearance"], ramp_widths=2.5),
          render=dict(V3b["render"], soft_slabs=True, soft_edge=dict(q=0.3, d_from_um=40.0, d_full_um=120.0),
                      lanes=dict(V3b["render"]["lanes"], by_volume=True, nz_max=2)))


def _undulate(samples, rng, dc, amp=0.10, corr_um=(50.0, 140.0), d_full_um=35.0, d_none_um=75.0, taper_um=25.0):
    """A vessel's calibre varies along it: each edge's radius profile is multiplied by exp(amp g(s)), g a smooth
    unit-SD random function of the arc length with a correlation length drawn from corr_um, faded to nothing within
    taper_um of the edge's ends (the junctions keep their calibres). The full amplitude up to d_full_um of diameter,
    none from d_none_um."""
    for vid in sorted(samples):
        sm = samples[vid]
        s_um, L = sm["s"] * dc, float(sm["L"]) * dc
        d_um = 2.0 * float(np.median(sm["r"])) * dc
        wgt = float(np.clip((d_none_um - d_um) / max(d_none_um - d_full_um, 1e-9), 0.0, 1.0))
        g = hsnet.Features(rng, float(rng.uniform(*corr_um)))(s_um)          # drawn for every edge: one stream whatever the calibres
        if wgt <= 0.0 or L < taper_um:
            continue
        end = np.clip(np.minimum(s_um, L - s_um) / taper_um, 0.0, 1.0)
        end = end * end * (3.0 - 2.0 * end)
        sm["r"] = sm["r"] * np.exp(amp * wgt * end * g)


def _kind(e):
    if e.cls in KIND:
        return KIND[e.cls]
    arterial = e.info.get("order", 0) < 0
    if e.cls == "perforator":
        return "communicating artery" if arterial else "communicating vein"
    if "ava" in e.info.get("roles", ()):
        return "arteriovenous anastomosis"
    return "arteriole" if e.side == "A" else "venule" if e.side in ("V", "D") else "capillary"


def _named_vessels(g, samples):
    """Union of edges that continue each other through a node."""
    ids = list(g.vessels)
    idx = {k: i for i, k in enumerate(ids)}
    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    at, pairs = {}, []
    for k, e in g.vessels.items():
        s = samples[k]
        n = min(len(s["xy"]) - 1, 12)
        at.setdefault(e.u, []).append((k, s["xy"][n] - s["xy"][0], float(s["r"][0]), 0))    # leaving the node
        at.setdefault(e.v, []).append((k, s["xy"][-1 - n] - s["xy"][-1], float(s["r"][-1]), 1))
    for arms in at.values():
        if len(arms) < 2:
            continue
        cand = []
        for a in range(len(arms)):
            for b in range(a + 1, len(arms)):
                da, db = arms[a][1], arms[b][1]
                c = float(da @ db / max(np.linalg.norm(da) * np.linalg.norm(db), 1e-9))
                turn = 180.0 - math.degrees(math.acos(np.clip(c, -1, 1)))
                ratio = max(arms[a][2], arms[b][2]) / max(min(arms[a][2], arms[b][2]), 1e-6)
                if turn < 35.0 and ratio < 2.0:
                    cand.append((turn, a, b))
        used = set()
        for _, a, b in sorted(cand):
            if a in used or b in used:
                continue
            used.update((a, b))
            parent[find(idx[arms[a][0]])] = find(idx[arms[b][0]])
            pairs.append((arms[a][0], arms[a][3], arms[b][0], arms[b][3]))
    roots = {}
    return {k: roots.setdefault(find(idx[k]), len(roots)) for k in ids}, pairs


def _blend_calibres(samples, pairs, reach=6.0, share=0.45):
    """A vessel that continues through a junction keeps one calibre there: the anatomy gives each edge its own
    Murray radius, so a vein steps wider where a tributary joins. Both ends are brought to their mean and the
    change is spread over `reach` radii (at most `share` of the edge) along each edge: the lumen tapers."""
    for ka, ea, kb, eb in pairs:
        ra = float(samples[ka]["r"][0 if ea == 0 else -1]); rb = float(samples[kb]["r"][0 if eb == 0 else -1])
        target = 0.5 * (ra + rb)
        for k, end, r_end in ((ka, ea, ra), (kb, eb, rb)):
            sm = samples[k]
            dist = sm["s"] if end == 0 else sm["L"] - sm["s"]
            w = np.clip(1.0 - dist / max(min(reach * target, share * sm["L"]), 1e-6), 0.0, 1.0)
            w = w * w * (3 - 2 * w)
            sm["r"] = sm["r"] * (1.0 + w * (target / max(r_end, 1e-6) - 1.0))


def _even_short(samples, pairs, dc, rise=1.10, widths=1.5, d_min_um=39.0):
    """A stretch between two close side branches, shorter than `widths` of its calibre, that continues a vessel at both
    ends: _blend_calibres brings its ends to its neighbours' calibres but leaves its middle at its own, and there is no
    room to taper, so a trunk wore a collar with a dark line across it (V4 seeds 530 and 518). Where the middle stands more than
    `rise` above both ends, the calibre runs straight from end to end. Returns the edges changed."""
    ends = {}
    for ka, ea, kb, eb in pairs:
        ends.setdefault(ka, set()).add(0 if ea == 0 else 1); ends.setdefault(kb, set()).add(0 if eb == 0 else 1)
    out = []
    for k in sorted(samples):
        sm = samples[k]; r = sm["r"]; L = float(sm["L"])
        if len(ends.get(k, ())) == 2 and 2.0 * float(r.max()) * dc >= d_min_um and L < widths * 2.0 * float(np.median(r)) and r.max() > rise * max(r[0], r[-1]):
            sm["r"] = r[0] + (r[-1] - r[0]) * np.asarray(sm["s"]) / max(L, 1e-9); out.append(k)
    return out


def target_speed(d_um, P):
    """The red-cell speed (mm/s) aimed at for a vessel of lumen diameter d: P["speed_mm_s"] at 15 µm, rising as
    d^P["speed_exponent"], within P["speed_range"]. The recordings' speeds are near 0.5 mm/s at every calibre."""
    lo, hi = P.get("speed_range", (0.2, 2.0))
    return np.clip(float(P["speed_mm_s"]) * (np.asarray(d_um, float) / 15.0) ** float(P.get("speed_exponent", 0.25)), lo, hi)


def fit_boundary_pressures(net, flow, physiology, P, d_eff, p_start=None):
    """Boundary pressures (mmHg) for which the Poiseuille flow of the network comes closest, in relative terms, to
    the target red-cell speed of every vessel, each flowing in the direction of the anatomy's own flow solution.

    With the viscosities of `flow` held, every edge's flow is linear in the boundary pressures, so this is a linear
    least-squares problem (one unknown per boundary node; a weak pull to the pressures' mean fixes the gauge and
    damps poorly determined nodes). The field holds only a stretch of each long vessel, whose pressure drop across
    the field is what sets its speed: the generator's unit inlet and outlet pressures put the whole arteriovenous
    drop across every through-going vessel."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    from ..haemodynamics import MMHG
    E = net.edges
    n = len(net.nodes)
    u = np.array([e.u for e in E]); v = np.array([e.v for e in E])
    length = np.array([getattr(e, "length_override", None) or e.length for e in E]); d = np.array([e.diameter for e in E])
    mu = physiology.plasma_viscosity_mpas * 1e-3 * np.asarray(flow.viscosity)
    g = np.pi * d ** 4 / (128.0 * mu * length)                              # µm^3 / (Pa s)
    L = coo_matrix((np.r_[g, g, -g, -g], (np.r_[u, v, u, v], np.r_[u, v, v, u])), shape=(n, n)).tocsr()
    bn = np.array(sorted(net.boundary))
    fixed = np.zeros(n, bool); fixed[bn] = True
    free = ~fixed
    lu = splu(L[free][:, free].tocsc())
    Pn = np.zeros((n, len(bn)))                                             # node pressures per unit pressure at each boundary node
    Pn[bn, np.arange(len(bn))] = 1.0
    rhs = -(L[free][:, fixed]).toarray()                                    # fixed nodes in index order = bn (sorted)
    Pn[free] = lu.solve(rhs)
    Rq = g[:, None] * (Pn[u] - Pn[v])                                       # µm^3/s per Pa
    area = np.pi * d ** 2 / 4
    ht, hd = np.asarray(flow.ht), np.asarray(flow.hd)
    to_rbc = np.where(ht > 1e-6, hd / np.maximum(ht, 1e-6), 1.0) / area * 1e-3      # flow -> red-cell speed, mm/s
    Rv = Rq * to_rbc[:, None]
    tgt = target_speed(d_eff, P)                                            # along u -> v: the anatomy's flow direction
    w = np.sqrt(np.minimum(length, 400.0)) / tgt
    # pressures within a physiological span (arteriolar to venular); thin vessels that would need more run slower
    from scipy.optimize import lsq_linear
    span = float(P.get("p_span_mmhg", 28.0)) * MMHG
    lam = float(P.get("speed_fit_ridge", 1e-3))
    scale = np.median(np.abs(Rv * w[:, None]).max(1))
    A = np.vstack([Rv * w[:, None], lam * np.sqrt(len(E)) * scale * (np.eye(len(bn)) - 1.0 / len(bn))])
    b = np.r_[tgt * w, np.zeros(len(bn))]
    p = lsq_linear(A, b, bounds=(0.0, span), lsmr_tol="auto", max_iter=200).x          # Pa
    # least absolute relative deviation by reweighting: plain least squares lets the few vessels that overshoot hold
    # the bulk at a third of the target; this centres the median speed on it
    # ... and a vessel from `speed_slow_d` µm that runs under half its target counts `speed_slow_weight` times: a
    # wide vessel standing nearly still shows its red-cell aggregates as fixed blotches, which no recording has
    wide_ = np.asarray(d_eff, float) >= float(P.get("speed_slow_d", 30.0))
    k_slow = float(P.get("speed_slow_weight", 1.0))
    for _ in range(int(P.get("speed_fit_reweights", 8))):
        rs = Rv @ p / tgt
        wi = w * np.where(wide_ & (rs < 0.5), k_slow, 1.0) / np.sqrt(np.maximum(np.abs(rs - 1.0), 0.05))
        A[:len(E)] = Rv * wi[:, None]; b[:len(E)] = tgt * wi
        p = lsq_linear(A, b, bounds=(0.0, span), lsmr_tol="auto", max_iter=200).x
    # ... and every vessel flowing the way the anatomy has it (its calibres and junction angles were made for that
    # direction; left free, about a tenth of the vessels come out reversed), between `speed_floor` and `speed_cap` times its
    # target: the same objective under linear constraints. For networks up to `speed_fit_max_boundary` boundary
    # nodes (a strip or a full frame: about a minute); larger ones keep the unconstrained fit.
    constrained = False
    if P.get("speed_fit_directions", True) and len(bn) <= int(P.get("speed_fit_max_boundary", 450)):
        from scipy.optimize import minimize, LinearConstraint, Bounds
        # start from the anatomy's own boundary pressures (every vessel flows forward with them), scaled to the target
        p01 = np.array([float(p_start[int(k_)]) for k_ in bn]) if p_start is not None else None
        if p01 is not None:
            r0 = Rv @ p01 / tgt
            p01 = p01 * min(1.0 / max(float(np.median(r0)), 1e-12), span / max(float(p01.max()), 1e-12))
        # the bounds are tried from the wanted ones down: a network may not allow every vessel between a tenth and
        # four times its target (the solver then returns a point that is neither feasible nor good, with most of
        # the network standing still); a result is taken only if it keeps its bounds and the bulk of the speeds.
        # The last try asks for the directions alone, which the anatomy's pressures satisfy.
        for floor, cap in ((float(P.get("speed_floor", 0.1)), float(P.get("speed_cap", 4.0))), (0.02, 8.0), (1e-3, np.inf)):
            lc = LinearConstraint(Rv, lb=floor * tgt, ub=cap * tgt)
            Aw, bw = Rv * w[:, None], tgt * w
            q = (p if p01 is None else p01).copy()
            for _ in range(int(P.get("speed_fit_constrained_rounds", 2))):
                res = minimize(lambda x: 0.5 * float(np.sum((Aw @ x - bw) ** 2)), q, jac=lambda x: Aw.T @ (Aw @ x - bw), hess=lambda x: Aw.T @ Aw,
                               method="trust-constr", constraints=[lc], bounds=Bounds(0.0, span), options=dict(maxiter=300, gtol=1e-10, xtol=1e-12))
                q = res.x
                wi = w / np.sqrt(np.maximum(np.abs(Rv @ q / tgt - 1.0), 0.05))
                Aw, bw = Rv * wi[:, None], tgt * wi
            r = Rv @ q / tgt
            if float(np.min(r)) > 0.5 * floor and float(np.median(r)) > 0.25:
                p, constrained = q, floor
                break
    vfit = Rv @ p
    p_mm = p / MMHG
    p_mm = p_mm - p_mm.min() + float(P.get("p_venous_mmhg", 12.0))
    return dict(pressure={int(k_): float(x) for k_, x in zip(bn, p_mm)}, directions_constrained=constrained, span_mmhg=float(p_mm.max() - p_mm.min()),
                reversed_share=float((vfit < 0).mean()), reversed_flow_share=float((np.abs(Rq @ p) * length)[vfit < 0].sum() / max((np.abs(Rq @ p) * length).sum(), 1e-30)), ratio_p10_p50_p90=[float(x) for x in np.percentile(np.abs(vfit) / tgt, [10, 50, 90])])


def wide_speed(d_um, venous, P):
    """The red-cell speed (mm/s) aimed at once P["wide_speed"] is set: target_speed, times (d / from_um) ^ venules or ^ arterioles between from_um and to_um."""
    r = P["wide_speed"]; d = np.asarray(d_um, float); a, b = float(r["from_um"]), float(r["to_um"])
    lo, hi = P.get("speed_range", (0.2, 2.0)); e = np.where(venous, float(r["venules"]), float(r["arterioles"]))
    return np.clip(float(P["speed_mm_s"]) * (d / 15.0) ** float(P.get("speed_exponent", 0.25)) * (np.clip(d, a, b) / a) ** e, lo, hi)


def quicken_wide(net, flow, edges, physiology, P):
    """The same network with faster wide vessels: only the pressures at the boundary change, so widths, courses and junctions stay and every junction balances as
    before (the flow is solved again). Vessels from from_um that run under wide_speed are drawn up to it, faster ones are left. A wide venule carries what its
    branches bring, so a thinner arteriole or venule under target_speed may run up to that too, but no vessel is to run slower than it did (or turn round), and none
    other faster than `room` times its speed or than `most_mm_s`; outside those limits the error counts squared, `hold` times the weight (a wide vessel three times that). Wide vessels count by absolute error, those
    still under half their goal twice, and may pass their goal by `over` where a wider vessel downstream needs the blood. Returns net and flow."""
    from . import murray
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    from scipy.optimize import lsq_linear
    from .. import haemodynamics
    from ..haemodynamics import MMHG
    r = P["wide_speed"]; d = np.array([ed["d_eff"] for ed in edges], float); L = np.array([ed["s"][-1] for ed in edges], float)
    T = [murray.vessel_type(ed["kind"], ed["meta"].get("anastomosis", False)) for ed in edges]; av = np.array([t in ("A", "V") for t in T])
    wide = (d >= float(r["from_um"])) & av; v0 = np.asarray(flow.rbc_velocity, float).copy(); way = np.where(v0 < 0, -1.0, 1.0); v0 = np.abs(v0)
    most = np.maximum(float(r.get("most_mm_s", 1.5)), v0)       # published speeds end here; a vessel that was faster already is not quickened further
    goal = np.where(wide, np.maximum(v0, wide_speed(d, np.array([t == "V" for t in T]), P)), v0)
    low = v0; high = np.minimum(np.maximum(float(r.get("room", 1.15)) * v0, np.where(av & ~wide, target_speed(d, P), 0.0)), most)
    most = np.where(wide, np.maximum(v0, np.minimum(most, 1.5 * goal)), most)
    over = float(r.get("over", 1.3)); w = np.sqrt(np.minimum(L, 400.0) / 400.0) / np.maximum(goal, 0.1)
    n = len(net.nodes); u = np.array([e.u for e in net.edges]); v = np.array([e.v for e in net.edges]); length = np.asarray(flow.length, float); dia = np.asarray(flow.diameter, float)
    bn = np.array(sorted(net.boundary)); fixed = np.zeros(n, bool); fixed[bn] = True; free = ~fixed
    p = np.array([net.boundary_pressure[int(k)] for k in bn], float); lo = float(p.min()); p = p - lo; span = max(float(P.get("p_span_mmhg", 28.0)), float(p.max()))
    for _ in range(int(r.get("rounds", 4))):                  # the viscosities follow the flow
        g = np.pi * dia ** 4 / (128.0 * physiology.plasma_viscosity_mpas * 1e-3 * np.asarray(flow.viscosity) * length)
        M = coo_matrix((np.r_[g, g, -g, -g], (np.r_[u, v, u, v], np.r_[u, v, v, u])), shape=(n, n)).tocsr()
        Pn = np.zeros((n, len(bn))); Pn[bn, np.arange(len(bn))] = 1.0
        Pn[free] = splu(M[free][:, free].tocsc()).solve(-(M[free][:, fixed]).toarray())
        ht, hd = np.asarray(flow.ht), np.asarray(flow.hd)
        R = way[:, None] * (g[:, None] * (Pn[u] - Pn[v])) * (np.where(ht > 1e-6, hd / np.maximum(ht, 1e-6), 1.0) / (np.pi * dia ** 2 / 4) * 1e-3)[:, None] * MMHG     # mm/s per mmHg, along the old way
        lam = 1e-3 * np.sqrt(len(u)) * float(np.median(np.abs(R * w[:, None]).max(1)))
        for _ in range(int(r.get("steps", 40))):
            now = R @ p; drawn = wide & (now >= low) & (now <= most)
            aim = np.where(drawn, np.clip(now, goal, np.minimum(np.maximum(goal, over * goal), most)), np.where(wide, np.clip(now, low, most), np.clip(now, low, high)))
            wi = w * np.where(drawn, float(r.get("pull", 3.0)) / np.sqrt(np.maximum(np.abs(now - aim) * w, 0.05)) * np.where(now < 0.5 * goal, 2.0, 1.0), np.where(wide, 3.0, 1.0) * float(r.get("hold", 30.0)))
            wi = np.where(aim == now, 0.3 * np.where(wide, w, wi), wi)                # inside its limits a vessel is only kept from jumping about
            p = lsq_linear(np.vstack([R * wi[:, None], lam * (np.eye(len(bn)) - 1.0 / len(bn))]), np.r_[aim * wi, np.zeros(len(bn))], bounds=(0.0, span), max_iter=200).x
        net.boundary_pressure = {int(k): lo + float(x) for k, x in zip(bn, p)}
        flow = haemodynamics.solve(net, physiology)
    return net, flow


def _anatomy(AP, seed):
    """vesselscene.anatomy.generate: the anatomy of the patient (minutes)."""
    from .vesselscene import anatomy as VA
    return VA.generate(AP, seed)


def _alongside(g, samples, pairs, rng, frac=0.5, ratio_max=0.55, run=(3.0, 9.0), gap=(0.6, 1.6)):
    """Tributaries that run beside the vein before they join it.

    In the recordings a small vessel joining a wide vein often turns along it and runs beside it for several vein
    widths before the lumens merge; the anatomy brings every tributary in at its branch angle. For a share `frac` of
    the confluences where a vessel of at most `ratio_max` of the vein's radius joins a vessel that continues
    through the node, the tributary's last stretch is laid beside the vein's upstream stretch: `run` vein diameters
    long, the walls `gap` tributary radii apart, closing onto the vein over the last two vein radii. Lengths are in
    the anatomy's units. The node, the calibres and the depths at the ends are kept. Returns the number changed."""
    through = {}                                              # node -> (edge, end) pairs of the vessel that continues
    for ka, ea, kb, eb in pairs:
        na = g.vessels[ka].u if ea == 0 else g.vessels[ka].v
        through.setdefault(na, []).append(((ka, ea), (kb, eb)))
    done = 0
    for k, e in g.vessels.items():
        node = e.v                                            # the tributary flows into the node
        if node not in through or e.cls == "capillary":
            continue
        sm = samples[k]
        if any(k in (a[0], b[0]) for a, b in through[node]):
            continue
        (ka, ea), (kb, eb) = through[node][0]
        up = (ka, ea) if (g.vessels[ka].v == node and ea == 1) else (kb, eb) if (g.vessels[kb].v == node and eb == 1) else None
        if up is None:
            continue                                          # the vein must arrive at the node too (a confluence)
        sv = samples[up[0]]
        rv, rt = float(sv["r"][-1]), float(sm["r"][-1])
        if rt > ratio_max * rv or rng.uniform() > frac:
            continue
        L = float(rng.uniform(*run)) * 2.0 * rv
        L = min(L, 0.6 * sv["L"], 0.45 * sm["L"])
        if L < 4.0 * rv:
            continue
        # the vein's last stretch, walked back from the node
        j0 = int(np.searchsorted(sv["s"], sv["L"] - L))
        pv, tv = sv["xy"][j0:], sv["t"][j0:]
        dist = sv["L"] - sv["s"][j0:]                         # distance to the node along the vein
        nrm = np.column_stack([-tv[:, 1], tv[:, 0]])
        i0 = int(np.searchsorted(sm["s"], sm["L"] - L))       # where the tributary leaves its own course
        side = float(np.sign((sm["xy"][i0] - pv[0]) @ nrm[0])) or 1.0
        off = rv + rt * (1.0 + float(rng.uniform(*gap)))
        close = np.clip(dist / (5.0 * rv), 0.0, 1.0); close = close * close * (3 - 2 * close)    # merging at a shallow angle
        beside = pv + side * nrm * (off * close)[:, None]
        # from the tributary's own course onto the line beside the vein: a Hermite curve over the first half
        n = len(beside)
        m = max(3, n // 2)
        p0, t0 = sm["xy"][i0], sm["t"][i0]
        p1, t1 = beside[m], tv[m]
        d = float(np.linalg.norm(p1 - p0))
        if d < 1e-6 or d > 3.0 * L or float(t0 @ t1) < -0.2:           # no U-turns onto the vein
            continue
        u = np.linspace(0, 1, m + 1)[:, None]
        h = (2 * u ** 3 - 3 * u ** 2 + 1) * p0 + (u ** 3 - 2 * u ** 2 + u) * (t0 * d) + (-2 * u ** 3 + 3 * u ** 2) * p1 + (u ** 3 - u ** 2) * (t1 * d)
        new_xy = np.vstack([sm["xy"][:i0], h[:-1], beside[m:]])
        new_xy[-1] = sm["xy"][-1]
        j0_ = max(i0 - int(3.0 * rv / max(sm["s"][1] - sm["s"][0], 1e-6)), 0)       # round the corners left by the pieces
        if len(new_xy) - j0_ > 8:
            h_ = float(np.median(np.linalg.norm(np.diff(new_xy[j0_:], axis=0), axis=1)))
            new_xy = np.vstack([new_xy[:j0_], hsnet.smooth_pinned(new_xy[j0_:], 1.2 * rv, step=max(h_, 1e-3))])
        seg = np.linalg.norm(np.diff(new_xy, axis=0), axis=1)
        if seg.max() > 4.0 * max(np.median(seg), 1e-6) + 1.0:
            continue
        s_old = sm["s"]
        s_new = np.r_[0.0, np.cumsum(seg)]
        tau = s_new / s_new[-1]
        for key in ("r", "z", "h"):
            sm[key] = np.interp(tau, s_old / s_old[-1], sm[key])
        tt = np.gradient(new_xy, axis=0); tt /= np.maximum(np.linalg.norm(tt, axis=1, keepdims=True), 1e-9)
        sm.update(xy=new_xy, s=s_new, L=float(s_new[-1]), tau=tau, t=tt)
        done += 1
    return done


def _courses(g, pairs):
    """Chains of edges that continue each other through their nodes: lists of (vessel id, reversed)."""
    nxt = {}
    for ka, ea, kb, eb in pairs:
        nxt[(ka, ea)] = (kb, eb); nxt[(kb, eb)] = (ka, ea)
    seen, out = set(), []
    for k in g.vessels:
        if k in seen:
            continue
        seen.add(k)
        chain = [(k, False)]
        cur, end = k, 1
        while (cur, end) in nxt:
            k2, e2 = nxt[(cur, end)]
            if k2 in seen:
                break
            seen.add(k2); chain.append((k2, e2 == 1)); cur, end = k2, 1 - e2
        cur, end = k, 0
        while (cur, end) in nxt:
            k2, e2 = nxt[(cur, end)]
            if k2 in seen:
                break
            seen.add(k2); chain.insert(0, (k2, e2 == 0)); cur, end = k2, 1 - e2
        out.append(chain)
    return out


def _sstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _noise(n, corr, rng):
    """Unit-variance smooth noise of n samples, correlation length corr samples."""
    from scipy import ndimage as ndi
    x = ndi.gaussian_filter1d(rng.standard_normal(n + int(8 * corr) + 8), max(corr, 0.5), mode="wrap")[:n]
    return x / max(float(x.std()), 1e-9)


def _reset(sm, xy, by_tau=None):
    """New centreline for an edge's samples, evenly spaced again. The calibre, depth and haematocrit go with the
    points (a displaced edge: xy has the old points moved), or with by_tau by relative arclength (a centreline laid
    out anew)."""
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    L = float(s[-1])
    h0 = float(sm["s"][1] - sm["s"][0]) if len(sm["s"]) > 1 else L
    n = max(len(sm["xy"]), int(math.ceil(L / max(h0, 1e-9))) + 1, 2)
    su = np.linspace(0.0, L, n)
    tau = su / max(L, 1e-9)
    for key in ("r", "z", "h"):
        sm[key] = np.interp(tau, by_tau, sm[key]) if by_tau is not None else np.interp(su, s, sm[key])
    xy = np.column_stack([np.interp(su, s, xy[:, 0]), np.interp(su, s, xy[:, 1])])
    t = np.gradient(xy, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    sm.update(xy=xy, s=su, L=L, tau=tau, t=t)


def _meander(g, samples, pairs, rng, dc, d_min_um=36.0, wide_um=78.0, p_mid=0.4, p_wide=0.6, omega_deg=55.0, omega_sd=0.4, omega_max_deg=105.0,
             rho_D=(0.8, 2.6), rho_min_D=0.7, run_D=(0.5, 5.0), p_run=0.5, p_same=0.15, bout=0.45, bout_D=14.0, gain=1.0, apex=True, follow=True,
             lead=1, p_lead=0.85, lead_omega_deg=(65.0, 100.0), lead_bout=0.7, field=None, log=None):
    """Wide vessels that wind: S-bends, hairpins and coils along the whole course of a vessel.

    The anatomy bends every vessel by a Gaussian process whose amplitude falls with the calibre and limits the bends of
    wide vessels to several diameters of radius, so its wide veins are long gentle arcs. The recordings' wide veins
    (from 40 µm, and most of all from 80 µm) wind: over six widths of arc a tenth of their length is 10 % longer than
    its chord, some stretches by half, with bends of about one width of radius. Here a share of the courses (chains of
    edges continuing each other through their junctions) at least `d_min_um` wide (`p_mid`; `p_wide` from `wide_um`)
    are laid out again as a sequence of bends along the course: the heading swings from one side of the course's
    direction to the other, each swing to its own angle (around the course's omega, drawn log-normally about
    `omega_deg` with `omega_sd` and capped at `omega_max_deg`; two swings of 90 degrees make a hairpin), on its own
    radius (`rho_D` widths, never under `rho_min_D`), now and then turning the same way twice (`p_same`: a compound
    bend), with straight runs between (`p_run`, `run_D` widths). The swings rise and fall along the course in bouts
    (`bout`: the share of the amplitude that is always there; `bout_D`: their length in widths), so a vessel winds in
    places and runs straight in others. The curve is held at the course's two ends and never touches itself. The
    junctions on the way move with the vessel, preferably onto the outside of a bend on the tributary's side
    (`apex`); the other vessels at a moved junction follow with a fade, and partners running beside the vessel
    (`follow`) take its displacement where they are close. Calibres, depths and the graph are kept. Lengths in the
    anatomy's units (capillary diameters, `dc` µm).
    Most recorded fields hold one wide vein that winds markedly: with probability `p_lead` the `lead` widest courses
    that run through the field (`field`: x0, x1, y0, y1; at least ten of their widths inside it) always wind, with
    omega drawn from `lead_omega_deg` and at least `lead_bout` of it everywhere along them.
    Returns the number of courses changed."""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    cand = []
    for ch in _courses(g, pairs):
        r = np.concatenate([samples[k]["r"] for k, _ in ch])
        L = sum(samples[k]["L"] for k, _ in ch)
        D = 2.0 * float(np.median(r))
        if D * dc >= d_min_um and L >= 8.0 * D:
            cand.append((D, L, ch))
    cand.sort(key=lambda c: -c[0])
    leads = set()
    if field is not None and lead > 0 and rng.uniform() < p_lead:
        for i_, (D, L, ch) in enumerate(cand):
            if D * dc < wide_um or len(leads) >= lead:
                break
            xy = np.vstack([samples[k]["xy"] for k, _ in ch])
            inside = (xy[:, 0] > field[0]) & (xy[:, 0] < field[1]) & (xy[:, 1] > field[2]) & (xy[:, 1] < field[3])
            if inside.sum() * L / len(xy) >= 10.0 * D:
                leads.add(i_)
    lead_draw = rng.uniform(size=len(cand))
    at = {}
    for k, e in g.vessels.items():
        at.setdefault(e.u, []).append(k); at.setdefault(e.v, []).append(k)
    node_pos = {}
    wound = set()
    done = []

    def settle(nodes):
        """Every vessel at a moved junction ends on it: the move fades along the vessel."""
        for k in sorted({k for n in nodes for k in at.get(n, ())}):
            e, sm = g.vessels[k], samples[k]
            if e.u == e.v:
                continue
            xy = sm["xy"].copy()
            r = float(np.median(sm["r"]))
            vu = node_pos[e.u] - xy[0] if e.u in node_pos else np.zeros(2)
            vv = node_pos[e.v] - xy[-1] if e.v in node_pos else np.zeros(2)
            if max(float(np.hypot(*vu)), float(np.hypot(*vv))) < 1e-9:
                continue
            for v, dist in ((vu, sm["s"]), (vv, sm["L"] - sm["s"])):
                m = float(np.hypot(*v))
                if m < 1e-9:
                    continue
                lb = min(sm["L"], max(3.0 * m + 6.0 * r, 8.0 * r))
                xy = xy + (1.0 - _sstep(dist / max(lb, 1e-6)))[:, None] * v
            _reset(sm, xy)

    for i_c_, (D, L, ch) in enumerate(cand):
        u_ = rng.uniform(); om0 = math.radians(omega_deg) * gain * math.exp(omega_sd * rng.standard_normal())
        sub = np.random.default_rng(int(rng.integers(2 ** 31)))
        is_lead = i_c_ in leads
        bout_ = bout
        if is_lead:
            om0 = math.radians(lead_omega_deg[0] + (lead_omega_deg[1] - lead_omega_deg[0]) * lead_draw[i_c_]); bout_ = max(bout, lead_bout)
        elif u_ > (p_wide if D * dc >= wide_um else p_mid):
            continue
        if any(k in wound for k, _ in ch):
            continue
        # the course: points, the index of every node on it
        pts, idx = [], [0]
        for k, rev in ch:
            xy = samples[k]["xy"][::-1] if rev else samples[k]["xy"]
            pts.append(xy if not pts else xy[1:]); idx.append(idx[-1] + len(xy) - 1)
        C = np.vstack(pts)
        sC = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        L = float(sC[-1]); h = L / (len(C) - 1)
        Cs = ndi.gaussian_filter1d(C, 1.5 * D / h, axis=0, mode="nearest")
        tC = np.gradient(Cs, axis=0); tC /= np.maximum(np.linalg.norm(tC, axis=1, keepdims=True), 1e-9)
        nC = np.column_stack([-tC[:, 1], tC[:, 0]])
        hm = 0.2
        nmax = int(6 * L / hm)
        e_n = _noise(nmax, bout_D * D / hm / 2.5, sub)
        draws = sub.uniform(size=(4096, 6))
        om_cap = math.radians(omega_max_deg)
        M = None
        for attempt in range(7):
            om = min(om0 * 0.8 ** attempt, om_cap)
            x = y = phi = 0.0
            X, Y = [0.0], [0.0]
            sgn = 1.0 if draws[0, 5] < 0.5 else -1.0
            ok = False
            for ib in range(4096):
                d_ = draws[ib]
                i0 = len(X) - 1
                tap = float(_sstep(x / (2.5 * D)) * _sstep((L - x - 2.0 * D) / (2.5 * D)))
                env = min(max(bout_ + 0.9 * e_n[min(i0, nmax - 1)], 0.0), 1.0)
                if d_[0] < p_same:
                    sgn = -sgn                                   # turns the same way again
                target = -sgn * min(om * env * (0.5 + 0.8 * d_[1]), om_cap) * tap
                sgn = -sgn
                A = target - phi
                rho = max(rho_min_D, rho_D[0] + (rho_D[1] - rho_D[0]) * d_[2] ** 1.5) * D
                n_b = max(4, int(1.5 * abs(A) * rho / hm))       # the heading changes as a smooth step: peak curvature 1.5 A / length
                run = int(run_D[0] * D / hm + (run_D[1] - run_D[0]) * D / hm * d_[4]) if d_[3] < p_run else 0
                if tap < 0.02:
                    run = max(run, int(2.0 * D / hm))
                for j in range(n_b + run):
                    ph = phi + A * float(_sstep((j + 1) / n_b))
                    x += hm * math.cos(ph); y += hm * math.sin(ph)
                    X.append(x); Y.append(y)
                    if x >= L or len(X) > nmax:
                        break
                phi = phi + A
                if x >= L:
                    ok = True
                    break
                if len(X) > nmax:
                    break
            if not ok:
                continue
            X, Y = np.array(X), np.array(Y)
            Y = Y - ndi.gaussian_filter1d(Y, 7.0 * D / hm, mode="nearest")        # the curve stays about its course
            Y *= _sstep(X / (2.0 * D)) * _sstep((L - X) / (2.0 * D))
            Xc = np.clip(X, 0.0, L)
            Q = np.column_stack([np.interp(Xc, sC, C[:, 0]) + Y * np.interp(Xc, sC, nC[:, 0]), np.interp(Xc, sC, C[:, 1]) + Y * np.interp(Xc, sC, nC[:, 1])])
            Q[0], Q[-1] = C[0], C[-1]
            Q = ndi.gaussian_filter1d(Q, 0.15 * D / hm, axis=0, mode="nearest"); Q[0], Q[-1] = C[0], C[-1]
            sQ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
            # no part of the lumen may touch another part of itself
            st_ = max(1, int(0.2 * D / hm))
            qq, ss = Q[::st_], sQ[::st_]
            pr = cKDTree(qq).query_pairs(1.2 * D, output_type="ndarray")
            if len(pr) and np.any(np.abs(ss[pr[:, 0]] - ss[pr[:, 1]]) > math.pi * 0.6 * D):
                continue
            M = Q
            break
        if M is None or sQ[-1] < 1.02 * L:
            continue
        # where each node of the course goes: the first point of the curve that has advanced as far along the course
        t_ = np.gradient(M, axis=0); t_ /= np.maximum(np.linalg.norm(t_, axis=1, keepdims=True), 1e-9)
        th = np.unwrap(np.arctan2(t_[:, 1], t_[:, 0]))
        kap = ndi.gaussian_filter1d(np.gradient(th) / hm, 0.3 * D / hm, mode="nearest")
        Xm = np.maximum.accumulate(X)
        anchors = [0]
        on_course = {k for k, _ in ch}
        gap_ = max(2, int(0.5 * D / hm))
        for j, i_c in enumerate(idx[1:-1], start=1):
            i_m = int(np.searchsorted(Xm, sC[i_c]))
            if apex:
                ka, ra = ch[j - 1]
                node = g.vessels[ka].u if ra else g.vessels[ka].v
                sides = []
                for k2 in at.get(node, ()):
                    if k2 in on_course:
                        continue
                    e2 = g.vessels[k2]
                    xy2 = samples[k2]["xy"]
                    n2 = min(len(xy2) - 1, max(2, int(1.5 * D / max(samples[k2]["s"][1], 1e-6))))
                    away = (xy2[n2] - xy2[0]) if e2.u == node else (xy2[-1 - n2] - xy2[-1])
                    sides.append(float(np.sign(away @ nC[i_c])))
                if sides and abs(sum(sides)) == len(sides):
                    w_ = int(3.0 * D / hm)
                    lo, hi = max(i_m - w_, 1), min(i_m + w_, len(M) - 2)
                    seg = kap[lo:hi + 1] * (-sides[0])                 # positive where the bend's outside faces the tributary
                    if len(seg) > 3 and seg.max() > 0.25 / D:
                        pk = np.flatnonzero((seg >= np.r_[seg[1:], -np.inf]) & (seg >= np.r_[-np.inf, seg[:-1]]) & (seg > 0.5 * seg.max()))
                        if len(pk):
                            i_m = lo + int(pk[np.argmin(np.abs(pk + lo - i_m))])
            i_m = int(np.clip(i_m, anchors[-1] + gap_, len(M) - 1 - (len(idx) - 1 - j) * gap_))
            anchors.append(i_m)
        anchors.append(len(M) - 1)
        if any(b_ - a_ < 2 for a_, b_ in zip(anchors[:-1], anchors[1:])):
            continue
        # every point of the old course has a place on the curve (for the partners' displacement)
        s_new_of = np.interp(sC, sC[idx], sQ[anchors])
        disp_C = np.column_stack([np.interp(s_new_of, sQ, M[:, 0]), np.interp(s_new_of, sQ, M[:, 1])]) - C
        for j, (k, rev) in enumerate(ch):
            sm = samples[k]
            a_, b_ = anchors[j], anchors[j + 1]
            n_new = max(len(sm["xy"]), int(math.ceil((sQ[b_] - sQ[a_]) / max(sm["s"][1], 1e-6))) + 1)
            sv = np.linspace(sQ[a_], sQ[b_], n_new)
            xy = np.column_stack([np.interp(sv, sQ, M[:, 0]), np.interp(sv, sQ, M[:, 1])])
            _reset(sm, xy[::-1].copy() if rev else xy, by_tau=sm["tau"].copy())
            wound.add(k)
        changed = set()
        for j, i_c in enumerate(idx[1:-1], start=1):
            k, rev = ch[j - 1]
            node = g.vessels[k].u if rev else g.vessels[k].v
            node_pos[node] = M[anchors[j]].copy(); changed.add(node)
        if follow:
            ids = set()
            for k, _ in ch:
                ids.update(int(x) for x in (g.vessels[k].info.get("partners") or ()))
            kd = cKDTree(C)
            for k2 in sorted(ids - on_course - wound):
                if k2 not in samples:
                    continue
                sm = samples[k2]
                e2 = g.vessels[k2]
                dist, jn = kd.query(sm["xy"])
                d1 = 1.5 * D + 2.0 * float(np.median(sm["r"])); d2 = 2.0 * d1
                w = _sstep((d2 - dist) / (d2 - d1))
                if float(w.max()) < 0.05:
                    continue
                moved = sm["xy"] + w[:, None] * disp_C[jn]
                for n_, p_ in ((e2.u, 0), (e2.v, -1)):                # a node already placed stays where it is
                    if n_ in node_pos:
                        moved[p_] = node_pos[n_]
                ends = moved[0].copy(), moved[-1].copy()
                n_s = max(1.0, 0.5 * D / max(sm["s"][1], 1e-6))
                xy = None
                for _ in range(4):                                   # a follower may be drawn out, never folded back
                    q_ = ndi.gaussian_filter1d(moved, n_s, axis=0, mode="nearest"); q_[0], q_[-1] = ends
                    tq = np.gradient(q_, axis=0); tq /= np.maximum(np.linalg.norm(tq, axis=1, keepdims=True), 1e-9)
                    if float(np.min(np.sum(tq * sm["t"], axis=1))) > 0.0:
                        xy = q_
                        break
                    n_s *= 2.0
                if xy is None:
                    continue
                for n_, p_ in ((e2.u, ends[0]), (e2.v, ends[1])):
                    if n_ not in node_pos and float(np.hypot(*(p_ - sm["xy"][0 if n_ == e2.u else -1]))) > 1e-9:
                        node_pos[n_] = p_.copy(); changed.add(n_)
                _reset(sm, xy)
        settle(changed)
        done.append(dict(D_um=D * dc, L_um=L * dc, stretch=float(sQ[-1] / L), omega_deg=math.degrees(om), lead=bool(is_lead), edges=[int(k) for k, _ in ch]))
    if log is not None:
        log.extend(done)
    return len(done)


def _clear_crossings(edges, dmin_um=30.0, margin_um=8.0, slope=0.35, top_um=20.0, z_max_um=335.0, web_um=230.0, rise_max_um=40.0,
                     node_clear=0.75, gap_um=200.0, passes=3, ramp_widths=0.0):
    """Two vessels that cross in projection pass one under the other, their lumens clear of each other in depth.

    The anatomy clears a crossing by the vessels' radii in its own units, but its depths are laid z_um_per_dc apart
    (2.5 µm) while its widths are dc_um (13 µm) per unit: in µm a crossing keeps a fifth of the separation its lumens
    need, and a quarter to two fifths of the crossings of vessels from 30 µm had lumens through each other, two wide
    vessels side by side in one focal plane, drawn as a sharp dark diamond. Here, wherever two edges at least dmin_um
    wide (and not sharing a node) cross with less than half the sum of their lumens' depths (width x aspect) plus
    margin_um between their centrelines, the deeper one dips under the other: flat over the other's width (along
    its own course, at the crossing's angle) and its own, with cosine ramps of slope `slope`. Near its ends an edge
    stays level for node_clear times the widest lumen at that node, then eases in over a ramp's length (at least
    ramp_widths times the vessel's own width: a wide trunk that dips over half its width changes in blur and veil
    almost as a step, a line across it where the dip begins and ends): nodes stay
    where they are, and a junction is not drawn half at the node's depth and half dipped (a 300 µm trunk that
    dipped within 100 µm of its branch point showed a crisp dark block, the junction, then a faint trunk). Never
    below z_max_um (the episcleral trunks' depth: a trunk sent deeper vanishes in the tissue's
    blur). Two dips on one vessel closer than twice its width (or gap_um) are joined: rising in between and
    dipping again drew a short dark block with sharp ends under the steep scatter law. What the dip cannot reach,
    the other vessel rises by, at most rise_max_um and never above top_um plus
    half its lumen. Crossings with both vessels below web_um are left as they are: both are already blurred, and
    clearing them sent deep vessels running alongside a trunk up into the focal plane. A few passes, since a dip
    can meet another vessel. Changes ed["q"] in place; returns
    the indices changed and the crossings cleared (widths, depth deficit µm)."""
    from scipy.spatial import cKDTree
    big = [i for i, ed in enumerate(edges) if float(np.median(ed["d"])) >= dmin_um]
    changed, cleared = set(), []
    if len(big) < 2:
        return changed, cleared
    z0 = {i: edges[i]["q"][:, 2].copy() for i in big}

    node_w = {}                                          # the widest lumen at each node
    for ed in edges:
        for n, w in ((ed["u"], float(ed["d"][0])), (ed["v"], float(ed["d"][-1]))):
            node_w[n] = max(node_w.get(n, 0.0), w)

    def bump(ed, c, depth_um, flat_um, ramp_um):
        sarc = ed["s"]; L = float(sarc[-1]); s0 = float(sarc[c])
        x = np.abs(sarc - s0)
        prof = np.where(x <= flat_um, 1.0, np.where(x < flat_um + ramp_um, 0.5 * (1 + np.cos(np.pi * (x - flat_um) / max(ramp_um, 1e-9))), 0.0))
        cu, cv = node_clear * node_w[ed["u"]], node_clear * node_w[ed["v"]]
        end = np.clip(np.minimum(sarc - cu, L - sarc - cv) / max(ramp_um, 1e-9), 0.0, 1.0)
        end = end * end * (3 - 2 * end)
        return depth_um * prof * end

    for _ in range(passes):
        pts = np.vstack([edges[i]["q"][:, :2] for i in big])
        own = np.concatenate([np.full(len(edges[i]["q"]), i) for i in big])
        idx = np.concatenate([np.arange(len(edges[i]["q"])) for i in big])
        tree = cKDTree(pts)
        best = {}
        for i in big:
            ed = edges[i]
            for a, lst in enumerate(tree.query_ball_point(ed["q"][:, :2], r=3.0)):
                for m in lst:
                    j = int(own[m])
                    if j <= i or {ed["u"], ed["v"]} & {edges[j]["u"], edges[j]["v"]}:
                        continue
                    b = int(idx[m])
                    dd = float(np.linalg.norm(ed["q"][a, :2] - edges[j]["q"][b, :2]))
                    if (i, j) not in best or dd < best[(i, j)][0]:
                        best[(i, j)] = (dd, a, b)
        n_fix = 0
        for (i, j), (_, a, b) in sorted(best.items(), key=lambda kv: -max(edges[kv[0][0]]["d"][kv[1][1]], edges[kv[0][1]]["d"][kv[1][2]])):
            ei, ej = edges[i], edges[j]
            zi, zj = float(ei["q"][a, 2]), float(ej["q"][b, 2])
            hi = float(ei["d"][a]) * float(ei["meta"]["aspect"]); hj = float(ej["d"][b]) * float(ej["meta"]["aspect"])
            need = 0.5 * (hi + hj) + margin_um
            deficit = need - abs(zi - zj)
            if deficit <= 0.5 or min(zi, zj) > web_um:
                continue
            ti = np.gradient(ei["q"][:, :2], axis=0)[a]; tj = np.gradient(ej["q"][:, :2], axis=0)[b]
            sin = abs(float(ti[0] * tj[1] - ti[1] * tj[0])) / max(float(np.linalg.norm(ti) * np.linalg.norm(tj)), 1e-9)
            # the deeper one dives (the narrower one if level)
            lo, c_lo, hi_, c_hi = (i, a, j, b) if (zi > zj or (zi == zj and ei["d"][a] < ej["d"][b])) else (j, b, i, a)
            el, eh = edges[lo], edges[hi_]
            flat_l = 0.5 * float(eh["d"][c_hi]) / max(sin, 0.25) + 0.5 * float(el["d"][c_lo])
            dive = min(deficit, max(z_max_um - float(el["q"][c_lo, 2]), 0.0))
            ramp_l = max(max(dive, 1.0) / slope, ramp_widths * float(el["d"][c_lo]))     # at least ramp_widths of its own width
            dz = bump(el, c_lo, dive, flat_l, ramp_l) if dive > 0.5 else np.zeros(len(el["q"]))
            el["q"][:, 2] += dz
            if dive > 0.5:
                changed.add(lo)
            rest = deficit - float(dz[c_lo])
            if rest > 0.5:                               # near an end of the diving vessel: the other rises
                flat_h = 0.5 * float(el["d"][c_lo]) / max(sin, 0.25) + 0.5 * float(eh["d"][c_hi])
                room = float(eh["q"][c_hi, 2]) - (top_um + 0.5 * float(eh["d"][c_hi]) * float(eh["meta"]["aspect"]))
                rise = max(min(rest, room, rise_max_um), 0.0)
                up = bump(eh, c_hi, rise, flat_h, max(max(rise, 1.0) / slope, ramp_widths * float(eh["d"][c_hi])))
                eh["q"][:, 2] -= up; changed.add(hi_)
            cleared.append((float(ei["d"][a]), float(ej["d"][b]), float(deficit)))
            n_fix += 1
        if n_fix == 0:
            break
    from scipy.ndimage import grey_closing
    for i in changed:                                    # a vessel that dips for two crossings close together stays down
        q = edges[i]["q"]                                # between them (closing over twice its width, at least gap_um):
        ds = max(float(np.median(np.diff(edges[i]["s"]))), 1e-6)            # rising in between drew a dark block with
        win = int(round(max(2.0 * float(np.median(edges[i]["d"])), gap_um) / ds)) | 1   # sharp ends between faint stretches
        dz = q[:, 2] - z0[i]
        down = np.pad(np.maximum(dz, 0.0), win)          # zeros beyond the ends, padded here: grey_closing pads each of
        down = grey_closing(down, size=win, mode="constant", cval=0.0)[win:-win]   # its passes with cval, which cut the ends
        q[:, 2] = z0[i] + down - np.maximum(-dz, 0.0)
    for i in changed:                                    # dips and rises that add up along a vessel stay within bounds:
        q = edges[i]["q"]                                # no deeper than z_max_um, no more than rise_max_um shallower
        q[:, 2] = np.minimum(q[:, 2], np.maximum(z0[i], z_max_um))         # than it was, and not above top_um plus
        half = 0.5 * edges[i]["d"] * float(edges[i]["meta"]["aspect"])      # half its lumen
        q[:, 2] = np.maximum(q[:, 2], np.minimum(z0[i], np.maximum(top_um + half, z0[i] - rise_max_um)))
    return changed, cleared


def generate(seed, width_px=320, height_px=320, margin_um=480.0, scene=None, params=None, pressure_share=None, **over):
    """As hsnet.generate. params: a V* dict; over: individual entries overriding it (anatomy=dict(...) is merged
    into the parameter set's anatomy overrides). pressure_share is accepted and ignored (the speeds are set by
    P["speed_mm_s"])."""
    from .vesselscene import anatomy as VA
    from .. import haemodynamics
    P = dict(V0 if params is None else params)
    if "anatomy" in over:
        P["anatomy"] = dict(P.get("anatomy") or {}, **over.pop("anatomy"))
    P.update(over)
    scene = scene or Scene(seed=seed, width_px=width_px, height_px=height_px)
    if P.get("optics"):
        o = dict(P["optics"])
        mu_scale = o.pop("mu_scale", 1.0)
        if mu_scale != 1.0:
            o["spectrum"] = tuple((w, m * mu_scale) for w, m in scene.optics.spectrum)
        scene.optics = dataclasses.replace(scene.optics, **o)
    if P.get("physiology"):
        scene.physiology = dataclasses.replace(scene.physiology, **P["physiology"])
    um = scene.anatomy.um_per_px
    dc, zs, z0 = float(P["dc_um"]), float(P["z_um_per_dc"]), float(P.get("z_offset_um", 0.0))
    W, H = width_px * um, height_px * um
    mx, my = (float(margin_um[0]), float(margin_um[1])) if isinstance(margin_um, (tuple, list)) else (float(margin_um),) * 2   # (x, y) or one
    dom = (0.0, W + 2 * mx, 0.0, H + 2 * my)
    fov = (mx, mx + W, my, my + H)
    k = dc / um                                                    # px per capillary diameter at the reference level
    frame_px = (int(math.ceil(dom[1] / um)), int(math.ceil(dom[3] / um)))
    AP = dataclasses.replace(VA.preset(P.get("preset", "healthy"), rng=np.random.default_rng([seed, 91])), k=k, frame_px=frame_px)
    if P.get("orientation_deg") is not None:                       # the dominant direction of the web: (mean, sd) degrees from +x
        m_, sd_ = P["orientation_deg"]
        AP = dataclasses.replace(AP, orientation_deg=float(m_ + sd_ * np.random.default_rng([seed, 94]).standard_normal()))
    an = dict(P.get("anatomy") or {})
    draws = an.pop("draw", None)                                    # per-patient draws: {name: (lo, hi)} uniform, or (lo, hi, "log")
    if draws:
        drng = np.random.default_rng([seed, 92])
        for name in sorted(draws):
            lo, hi, *how = draws[name]
            u = drng.uniform()
            an[name] = float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))) if how else float(lo + u * (hi - lo))
    AP = dataclasses.replace(AP, **an)
    g = _anatomy(AP, seed)
    fx0, fy0 = g.meta["frame"][0], g.meta["frame"][1]
    node_ids = list(g.nodes)
    nidx = {n: i for i, n in enumerate(node_ids)}
    samples = {vid: e.sample(spacing=1.0 / dc) for vid, e in g.vessels.items()}          # about 1 µm apart
    vessel_of, pairs = _named_vessels(g, samples)
    # one edge keeps to its own calibre: the anatomy's profile along an edge can run from a third to three times its
    # median where two stretches of different calibre were merged into one vessel, which draws spindles; the
    # profile is held within `calibre_span` of the edge's median (softly)
    lo_, hi_ = P.get("calibre_span", (0.65, 1.55))
    for sm in samples.values():
        med = float(np.median(sm["r"]))
        x = sm["r"] / max(med, 1e-9)
        x = np.where(x > 1.0, 1.0 + (hi_ - 1.0) * np.tanh((x - 1.0) / (hi_ - 1.0)), 1.0 - (1.0 - lo_) * np.tanh((1.0 - x) / (1.0 - lo_)))
        sm["r"] = med * x
    meanders = []
    if P.get("meander") is not None:                               # before the tributaries are laid beside their (now winding) vein
        _meander(g, samples, pairs, np.random.default_rng([seed, 95]), dc, log=meanders,
                 field=(fx0 + mx / dc, fx0 + (mx + W) / dc, fy0 + my / dc, fy0 + (my + H) / dc), **P["meander"])
    law, turned = P.get("murray"), []
    if law:                                                       # V4.1: Murray's law and the flow split at the junctions (murray.py)
        from . import murray
        def as_edges():
            return [dict(u=e.u, v=e.v, s=samples[k_]["s"] * dc, d=2.0 * samples[k_]["r"] * dc, q=samples[k_]["xy"] * dc, kind=_kind(e),
                         meta=dict(anastomosis="ava" in e.info.get("roles", ()) or e.cls == "anastomosis")) for k_, e in g.vessels.items()]
        vids = list(g.vessels); vnum = {k_: i for i, k_ in enumerate(vids)}
        sides = dict(A=float(g.meta["gammas"]["A"]), V=float(g.meta["gammas"]["V"]))
        if law.get("exponents"):                                  # the rule's own exponents, not the ones the layout was grown with
            sides = dict(zip("AV", (float(x_) for x_ in np.random.default_rng([seed, 98]).uniform(*law["exponents"], 2))))
        first_flow = np.array([float(g.vessels[k_].flow) for k_ in vids])          # the anatomy's own solution, every vessel along u -> v
        if law.get("turn", True):
            es_ = as_edges()
            for _ in range(2):                                    # the second pass sees the first one's turns
                turned += murray.turn_branches(es_, first_flow, sides, **law.get("angles", {}))
            for i in sorted({t_[0] for t_ in turned}):
                _reset(samples[vids[i]], es_[i]["q"] / dc, by_tau=None)
    n_along = 0
    if P.get("alongside"):
        n_along = _alongside(g, samples, pairs, np.random.default_rng([seed, 93]), **P["alongside"])
    own_r = {k_: sm["r"].copy() for k_, sm in samples.items()} if law else None         # the widths before the tapers at the junctions

    joined = pairs                                                 # the ends that share one width at their node

    def lay():
        """The vessels' final geometry from their samples: tapers at the junctions, undulation, the map to the tissue, crossings cleared."""
        if P.get("blend_calibres", True):
            _blend_calibres(samples, joined)
            if P.get("even_short"):
                _even_short(samples, joined, dc, **(dict(rise=1.04) if law else {}))       # the law's widths leave more bulges just under a tenth
        if P.get("undulate"):
            _undulate(samples, np.random.default_rng([seed, 96]), dc, **P["undulate"])
        nodes = np.zeros((len(node_ids), 3))
        seen = np.zeros(len(node_ids), bool)
        edges = []
        for vid, e in g.vessels.items():
            s = samples[vid]
            q = np.column_stack([(s["xy"][:, 0] - fx0) * dc, (s["xy"][:, 1] - fy0) * dc, z0 + s["z"] * zs])
            d = 2.0 * s["r"] * dc
            sarc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            u, v = nidx[e.u], nidx[e.v]
            for n_, p in ((u, q[0]), (v, q[-1])):                      # one position per node: the first edge's end
                if not seen[n_]:
                    nodes[n_] = p; seen[n_] = True
            q = q.copy(); q[0], q[-1] = nodes[u], nodes[v]
            kind = _kind(e)
            zm = float(np.median(q[:, 2]))
            layer = -1 if kind.startswith("communicating") else int(hsnet.layer_of_depth(zm))
            info = e.info
            if not P.get("flat_veins", True):
                info = dict(info, aspect=1.0)
            meta = dict(anastomosis="ava" in info.get("roles", ()) or e.cls == "anastomosis", vs_id=int(vid), vs_class=e.cls, vs_side=e.side,
                        vs_roles=tuple(info.get("roles", ())), vs_web=info.get("web"), vs_tree=info.get("tree"), aspect=float(info.get("aspect", 1.0)),
                        vs_partners=tuple(info.get("partners", ()) or ()), vs_channel=bool(info.get("channel")), vs_twig=bool(info.get("twig")))
            ed = dict(u=u, v=v, path=q, d0=float(np.mean(d)), kind=kind, layer=layer, vessel=int(vessel_of[vid]), meta=meta, q=q, s=sarc, d=d, s_off=0.0)
            ed["spline"] = hsnet.fit_bspline(q, sarc, d)
            ed["geom"] = hsnet.geometry(ed["spline"])
            edges.append(ed)
        crossings_cleared = []
        if P.get("crossing_clearance"):                                # crossing vessels pass one under the other (_clear_crossings)
            zb = [ed["q"][:, 2].copy() for ed in edges]
            ch, crossings_cleared = _clear_crossings(edges, **(P["crossing_clearance"] if isinstance(P["crossing_clearance"], dict) else {}))
            for i in ch:
                ed = edges[i]
                q = ed["q"]
                ed["dip_um"] = q[:, 2] - zb[i]                         # the dip (or rise) per sample, for twin.dip_offsets
                ed["s"] = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
                ed["path"] = q
                ed["spline"] = hsnet.fit_bspline(q, ed["s"], ed["d"])
                ed["geom"] = hsnet.geometry(ed["spline"])
        return nodes, edges, crossings_cleared

    nodes, edges, crossings_cleared = lay()
    boundary, p01 = {}, {}
    inc = {}
    for i, ed in enumerate(edges):
        inc.setdefault(ed["u"], []).append(i); inc.setdefault(ed["v"], []).append(i)
    for n in node_ids:
        nd = g.nodes[n]
        if nd.kind in ("inlet", "outlet") and nidx[n] in inc:
            kinds = [edges[i]["kind"] for i in inc[nidx[n]]]
            arterial = nd.kind == "inlet" and any(("arter" in k_) for k_ in kinds)
            boundary[nidx[n]] = "arterial" if arterial else "venous"
            p01[nidx[n]] = float(nd.pressure)
    vessel_kind = {}
    for ed in edges:
        vessel_kind.setdefault(ed["vessel"], ed["kind"])

    def build(dp):
        sedges = []
        for ed in edges:
            gm = ed["geom"]
            d = 2 * gm["r"]
            ds = np.diff(gm["s"])
            mid = 0.5 * (d[1:] + d[:-1])
            d_res = float((gm["s"][-1] / np.sum(ds / mid ** 4)) ** 0.25)          # the calibre of the same resistance
            d_eff = float(np.sqrt(np.sum(ds * mid ** 2) / gm["s"][-1]))           # the calibre of the same blood volume
            # the edge's nominal diameter is the volume one, so that its red-cell count and mean speed are right; its
            # resistance is kept by the length the solver uses (synth's length_override)
            # a flattened lumen (meta "aspect" = depth / width, twin.lumen_stretch) flows as the round tube of its area
            ka = math.sqrt(ed["meta"]["aspect"])
            se = snet.Edge(ed["u"], ed["v"], gm["xyz"].copy(), d_eff * ka, ed["kind"], hsnet.LAYER_NAMES[ed["layer"]], ed["vessel"], width=d / d_eff)
            se.points[0], se.points[-1] = nodes[ed["u"]], nodes[ed["v"]]
            se.length_override = float(se.length * (d_eff / d_res) ** 4)
            ed["d_eff"] = d_eff * ka
            sedges.append(se)
        net = snet.Network(nodes, sedges, dict(boundary), dom, fov, dict(vessel_kind))
        net.boundary_pressure = {n: float(P.get("p_venous_mmhg", 12.0) + dp * p) for n, p in p01.items()}
        return net

    if P.get("geometry_only"):                                     # the layout alone (screening): no flow
        return scene, None, edges, dict(dom=dom, fov=fov, params=P, meanders=meanders, tributaries_alongside=n_along)

    def run(pressure=None):
        """The flow solution of the present geometry, its boundary pressures fitted to the speeds (or the given ones)."""
        net = build(20.0)
        if pressure is not None:
            net.boundary_pressure = dict(pressure); return net, haemodynamics.solve(net, scene.physiology), None
        flow = haemodynamics.solve(net, scene.physiology)
        fit = None
        rounds = int(P.get("speed_fit_rounds", 2))
        for i_ in range(rounds):                               # the slow constrained step only once the viscosities have settled
            fit = fit_boundary_pressures(net, flow, scene.physiology, dict(P, speed_fit_directions=P.get("speed_fit_directions", True) and i_ == rounds - 1),
                                         [ed["d_eff"] for ed in edges], p_start=p01)
            net.boundary_pressure = fit["pressure"]
            flow = haemodynamics.solve(net, scene.physiology)
        # the fit leaves the bulk somewhat under the target (the vessels are tied to each other by conservation): one
        # last scale of every pressure difference puts the length-weighted median speed of the vessels from 20 µm (those
        # whose speed a recording reports) on the target for 30 µm
        d_all = np.array([ed["d_eff"] for ed in edges]); l_all = np.array([ed["s"][-1] for ed in edges])
        sel = d_all >= 20.0
        if sel.sum() >= 5:
            v_ = np.abs(flow.rbc_velocity[sel]); o_ = np.argsort(v_); c_ = np.cumsum(l_all[sel][o_])
            med = float(v_[o_][np.searchsorted(c_, 0.5 * c_[-1])])
            k_ = float(np.clip(float(target_speed(30.0, P)) / max(med, 1e-9), 0.4, 2.5))
            p_lo = min(net.boundary_pressure.values())
            net.boundary_pressure = {n_: p_lo + k_ * (p_ - p_lo) for n_, p_ in net.boundary_pressure.items()}
        return net, flow, fit

    net, flow, fit = run()
    widths_changed, passes = None, []
    # widths by the law and the solved flow, the flow solved again, ...: first with the boundary pressures fitted anew to the speeds, then (settle)
    # with the pressures kept, for a new fit turns a nearly still arcade round and its junctions would need other widths again. The pass after
    # which the junctions lie closest to the law is the one kept.
    n_fit = int(law.get("rounds", 2)) if law else 0; best = None
    def blood():                                                   # what each vessel has of darkness: red cells' share x width
        d_ = np.array([ed["d_eff"] for ed in edges]); return d_ * haemodynamics.tube_haematocrit(d_, np.asarray(flow.hd, float))
    blood_0 = blood() if law else None
    for pass_ in range(n_fit + (int(law.get("settle", 0)) if law else 0)):
        for k_ in vids:
            samples[k_]["r"] = own_r[k_]
        es_, q_ = as_edges(), np.asarray(flow.flow, float); ends_ = [(vnum[a], 0 if b == 0 else 1, vnum[c], 0 if d_ == 0 else 1) for a, b, c, d_ in pairs]
        ends_ = murray.tapers(ends_, murray.junctions(es_, q_, sides), es_); joined = [(vids[a], b, vids[c], d_) for a, b, c, d_ in ends_]
        x_ = murray.fit_widths(es_, q_, sides, [seed, 97], pairs=ends_, **law.get("fit", {}))
        for k_, xe in zip(vids, x_):
            samples[k_]["r"] = murray.scale_profile(samples[k_]["s"], own_r[k_], xe)
        nodes, edges, crossings_cleared = lay()
        if pass_ < n_fit:
            net, flow, fit = run()
        else:
            net, flow, _ = run(net.boundary_pressure)
        off = float(np.std([math.log(r_["parent_over_law"]) for r_ in murray.junctions(edges, np.asarray(flow.flow, float), sides) if r_["rule"]] or [0.0]))
        passes.append(round(off, 4)); widths_changed = x_
        if pass_ >= n_fit - 1 and (best is None or off < best[0]):
            best = (off, nodes, edges, crossings_cleared, net, flow, fit, x_)
    if best is not None:
        _, nodes, edges, crossings_cleared, net, flow, fit, widths_changed = best
    before = None
    if P.get("wide_speed"):
        before, p_before = np.asarray(flow.rbc_velocity, float).copy(), {int(k): float(x) for k, x in net.boundary_pressure.items()}
        net, flow = quicken_wide(net, flow, edges, scene.physiology, P)
    dp = max(net.boundary_pressure.values()) - min(net.boundary_pressure.values())
    info = dict(eyelets=[], area_mm2=(dom[1] - dom[0]) * (dom[3] - dom[2]) * 1e-6, dom=dom, fov=fov, params=P, generator="vesselscene.anatomy",
                anatomy_params=dataclasses.asdict(AP), pressure_span_mmhg=dp,
                tributaries_alongside=n_along, meanders=meanders, crossings_cleared=crossings_cleared,
                speed_fit={k_: v_ for k_, v_ in (fit or {}).items() if k_ != "pressure"},
                vs_meta={k_: v_ for k_, v_ in g.meta.items() if k_ in ("domain", "frame", "tissue", "k", "orientation_deg", "limbus_sign", "gammas")},
                vs_counts=VA._counts(g))
    if before is not None:
        info["wide_speed"] = dict(rule=dict(P["wide_speed"]), speed_before_mm_s=[round(float(x), 5) for x in before], boundary_pressure_before_mmhg=p_before)
    if law:
        info["vs_meta"] = dict(info["vs_meta"], gammas=dict(info["vs_meta"]["gammas"], **sides), gammas_of_layout=dict(info["vs_meta"]["gammas"]))
        l_ = np.array([ed["s"][-1] for ed in edges])               # vessels with blood to see (red cells' share x width from 1 um) that lost half of it or more to the new widths and flows: share of the length
        info["murray"] = dict(rule=dict(law), faded_length=round(float(l_[(blood_0 >= 1.0) & (blood() < 0.5 * blood_0)].sum() / l_.sum()), 4), scatter_after_passes=passes, branches_turned=len({t_[:2] for t_ in turned}), width_log_change=[[round(float(v_), 4) for v_ in xe] for xe in widths_changed])
    return scene, net, edges, info


# V4: V3 with the changes found on the third sample.
#   od_blur     each depth slab's optical density is blurred and the densities summed (SmearRenderer.OD_BLUR), so where
#               vessels overlap their darkness adds (Beer-Lambert) instead of a blurred transmission lightening the
#               vessel behind; alone it changes little: the overlap's darkness is set by how far the back vessel lies
#               out of focus, which the next item fixes;
#   dip_optics  a crossing's dip is drawn at a fifth of its depth (twin.dip_offsets): the anatomy's depth axis is laid
#               2.5 µm per unit against 13 µm per unit for widths, so the dip of a lumen's full height is a clearance
#               in tissue units and five times too deep in the twin's optical depth (the back trunk blurred away under
#               the front one). On nine crossings of vessels from 80 µm (480 px stills) the overlap's optical density
#               rose from a median 0.63 to 0.75 and the back vessel's from 0.39 to 0.45; the truth keeps the geometric
#               depth (depth_um) and adds the drawn one (optical_depth_um);
#   mu_gain 0.84, veil_gain 1.7  darker widest vessels: the deep light that returns without passing a vessel (the veil)
#               decays over 1.7 x V3's length, so a trunk 150-300 µm deep has less light behind it, and a little less
#               absorption keeps the thin vessels where they were. The darkest 0.05 % of a still against a wide
#               background went from 0.342 / 0.363 / 0.470 (patients 401 / 402 / 406) to 0.266 for 401 on the screen;
#               on the V4 sample's darkest frames 0.253 / 0.324 / 0.376 (third pass 0.316 / 0.370 / 0.473) against
#               the recordings' 0.258-0.315; the widest class's contrast on the truth's
#               centrelines from 0.42 to 0.51 and vessels under 20 µm unchanged (0.083);
#   plugs.wide  the red-cell patches of vessels from 40 µm (full at 120 µm) are stronger (amplitude 0.27) and up to
#               26 µm long: the darkest vessels' grain went from 0.056 to about 0.07 of their contrast on 1 s bursts of
#               patient 401 (a first second runs above a whole recording); on the V4 sample's whole recordings from
#               0.039 / 0.044 / 0.049 to 0.044 / 0.049 / 0.050 (patients 401 / 402 / 406; recordings 0.054-0.064).
# V4a is that set as its sample was rendered (truth/sample_V4); V4 below is the training set's.
V4a = dict(V3, name="V4a", mu_gain=0.84, veil_gain=1.7,
           render=dict(V3["render"], od_blur=True, dip_optics=0.2,
                       plugs=dict(V3["render"]["plugs"], wide=dict(amplitude=0.27, length_um_max=26.0, d_from_um=40.0, d_full_um=120.0))))
# V4: V4a with two more changes, each chosen on full-width 6 s recordings of patients 402 and 406 against the recordings
# (one recording held out):
#   plugs.wide   amplitude 0.30, up to 28 µm (V4a 0.27, 26 µm): the darkest vessels' grain (20
#                frames; contrast from 0.4, from 16 px) went from 0.046 to 0.060 in patient 402 (87 mm of such vessel), against
#                the recordings' 0.054-0.064 (held out 0.059); 0.33 / 31 µm gave 0.065 and the strongest tested, 0.45 / 40 µm,
#                0.078. Patient 406 holds only 4-8 mm of such vessel and reads 0.069-0.078 for every setting from 0.30 to 0.45
#                (0.056 at 0.27), so it does not resolve them; its wide class (from 16 px) 0.063 -> 0.071, the recordings'
#                0.056-0.068;
#   sparse_flow  thin vessels' cells enter in trains (duty 0.5 up to 10 µm, trains of about 20 µm), their flow wanders around
#                0.1 Hz and vessels up to 16 µm stall at the published rate (sparse.py). The red-cell statistics of the
#                thinnest class (on 25 frames: moving amplitude, plasma gaps, dark runs, correlation 8 px along,
#                patch length) came to a mean log error of 0.18 against a 43 s recording (held out 0.17), against 0.52 (0.46)
#                without it and 0.32 (0.33) with lighter trains (duty 0.6, 30 µm). No static darkness: a vessel's darkness
#                is its cells (static_od stays off).
#                WRONG CHOICE, found on the finished set: those statistics count the camera's noise as gaps. With the
#                noise counted beside the vessel and taken out (four patients), the trains overshoot and
#                the flow without them (speed only) fits the recordings best. V4 stays as the sets were rendered; a new render
#                should pass --render '{"sparse_flow":{"speed":{}}}' .
V4 = dict(V4a, name="V4",
          even_short=True,                 # no collar on a wide vessel between two close side branches (_even_short)
          render=dict(V4a["render"], sparse_flow=dict(speed={}, trains={}),
                      plugs=dict(V4a["render"]["plugs"], wide=dict(amplitude=0.30, length_um_max=28.0, d_from_um=40.0, d_full_um=120.0))))
# V4S: V4 on a patient with tissue for large gaze shifts to other fields (acq.BIG_SHIFTS_DEFAULT; the session asks for
# them with motion={"big_shifts": {...}}): 4.0 mm of tissue beyond the field along the strip and 2.5 mm across it.
V4S = dict(V4, name="V4S", patient_margin_um=(4000.0, 2500.0))
# V4.1: V4 with
#   murray       widths at the junctions by Murray's law, exponents per patient from 2.6-3.4 for arteries and veins alike (our recordings: 3.1) within a natural
#                scatter, at bifurcations and merges, arcades included, consistent with the solved flow; branches turned towards the angle of
#                their flow split; the capillary mesh and arteriovenous anastomoses outside the rule (murray.py);
#   render       the look chosen on patient 565: trains of cells up to 18 um (none from 24 um), one heartbeat for all vessels, no dark line
#                where a trunk dips;
#   wide_speed   vessels from 30 um run faster the wider they are (V4's target speed grows as width^0.1 only: 0.37 mm/s at 15 um, 0.45 at 100 um): times
#                (width / 30 um)^0.45 in venules and ^0.25 in arterioles, up to 120 um; thinner vessels keep their speed or gain up to 15 % (more only where they ran under V4's target; quicken_wide). Our recordings read
#                0.59 mm/s at 80-120 um (0.67-0.83 by length) and 0.50 above, 10-20 % low in fast vessels; published: venules over 22 um 0.80 [Khansari2016],
#                venules 20-50 um 0.3-1.5 [Mayrovitz1981].
V41 = dict(V4, name="V41", wide_speed=dict(venules=0.45, arterioles=0.25, from_um=30.0, to_um=120.0, room=1.15, over=1.3, most_mm_s=1.5), murray=dict(rounds=2, settle=3, exponents=(2.6, 3.4), angles=dict(spread_deg=22.0, most_deg=90.0), fit=dict(sd_flow=2.0, scatter=0.10, least=1.2)),
           render=dict(V4["render"], sparse_flow=dict(speed={}, trains=dict(d_all_um=18.0, d_even_um=24.0)), one_pulse=dict(swing=0.4), drawn_sections=True))
V41S = dict(V41, name="V41S", patient_margin_um=(4000.0, 2500.0))
