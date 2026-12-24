"""Varied patients for a training set: each seed draws its own anatomy, optics, blood and camera around a parameter set.

    params, spec = family.draw(seed, base=vsnet.V1)

params: a vsnet parameter dict (name "V1v") for engine.Patient; spec: the session settings that vary with the patient
(camera gain with the lamp level that keeps the frame at the recordings' brightness, focus offset). summary(params,
spec) lists what was drawn, for the set's index.

The ranges are set so that four reference recordings lie inside them: vessel scale and web density from a
sparse to a dense site, tortuosity from gently curved to winding, focus from the superficial web to 20 µm under it,
gain 18.6-20.6 dB as the recorded strips."""
import copy, math
import numpy as np

RANGES = dict(
    dc_um=(11.5, 14.5), mu_scale=(0.78, 1.06), psf_sigma_px=(1.35, 1.65), focus_depth_um=(125.0, 155.0), scatter_veil_length_um=(320.0, 500.0),
    inflow_discharge_haematocrit=(0.36, 0.44), speed_mm_s=(0.28, 0.5, "log"), alongside_frac=(0.15, 0.4),
    gain_db=(18.6, 20.6), lamp=(0.93, 1.07), focus_offset_um=(-12.0, 12.0), illumination_p5_p95=(0.38, 0.62),
    anatomy=dict(web_ven_spacing=(23.0, 34.0, "log"), web_art_spacing=(80.0, 125.0, "log"), collect_rate=(0.5, 1.1), tortuosity_gain=(1.2, 2.2),
                 p_tortuous=(0.1, 0.3), web_heading_sd_deg=(16.0, 28.0), mesh_density=(1.8e-4, 3.2e-4, "log"), web_p_pair_V=(0.75, 1.0),
                 plexus_spacing=(110.0, 180.0, "log"), twig_spacing=(42.0, 70.0, "log"), web_arcade_spacing=(70.0, 110.0, "log")))


def _u(rng, lo, hi, *how):
    x = rng.uniform()
    return float(math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo)))) if how else float(lo + x * (hi - lo))


def draw(seed, base):
    rng = np.random.default_rng([int(seed), 1101])
    P = copy.deepcopy(base)
    d = {k: _u(rng, *v) for k, v in RANGES.items() if k != "anatomy"}
    an = {k: _u(rng, *v) for k, v in RANGES["anatomy"].items()}
    P["name"] = str(base.get("name", "V1")) + "v"
    P["dc_um"] = d["dc_um"]
    P["speed_mm_s"] = d["speed_mm_s"]
    d["mu_scale"] *= float(base.get("mu_gain", 1.0))                  # a set whose optics take contrast away absorbs more (V3's halo)
    d["scatter_veil_length_um"] *= float(base.get("veil_gain", 1.0))  # V4: less light scattered back from above the vessels
    P["optics"] = dict(P["optics"], mu_scale=d["mu_scale"], psf_sigma_px=d["psf_sigma_px"], focus_depth_um=d["focus_depth_um"],
                       scatter_veil_length_um=d["scatter_veil_length_um"], illumination_p5_p95=d["illumination_p5_p95"])
    P["physiology"] = dict(P["physiology"], inflow_discharge_haematocrit=d["inflow_discharge_haematocrit"])
    P["alongside"] = dict(P.get("alongside") or {}, frac=d["alongside_frac"])
    P["anatomy"] = dict(P["anatomy"], **an)
    P["orientation_deg"] = (float(rng.normal(0.0, 14.0)), 0.0)        # this patient's direction of the web against the strip
    P["drawn"] = dict(d, orientation_deg=P["orientation_deg"][0], **an)
    if base.get("vary_meander"):                                       # how much this patient's wide vessels wind (its own stream:
        r2 = np.random.default_rng([int(seed), 1201])                  # the draws above stay as they were for earlier sets)
        m = {k: _u(r2, *v) for k, v in base["vary_meander"].items()}
        P["meander"] = dict(P.get("meander") or {}, **m)
        P["drawn"].update({"meander_" + k: v for k, v in m.items()})
    if base.get("vary_mottle"):                                        # how blotchy this patient's sclera is at 20-100 µm (its own stream)
        from ..anatomy import Optics
        lo, hi = base["vary_mottle"]
        g = float(lo * (hi / lo) ** (np.random.default_rng([int(seed), 1301]).uniform() ** 2))       # most patients near lo, a few near hi
        amp = P["optics"].get("texture_amplitudes", Optics.texture_amplitudes)
        P["optics"]["texture_amplitudes"] = tuple(float(a_) * (g if k_ >= len(amp) - 2 else 1.0) for k_, a_ in enumerate(amp))
        P["drawn"]["mottle_gain"] = g
    # the lamp is set so that the frame is as bright as the recordings' at this gain (their operator does the same)
    spec = dict(gain_db=round(d["gain_db"], 2), illumination=0.645 * 10 ** ((20.6 - d["gain_db"]) / 20.0) * d["lamp"], focus_offset_um=d["focus_offset_um"])
    return P, spec


