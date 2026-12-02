"""Figures of the vessel statistics: the one-page dashboard of a recording, and shared plot helpers.

Ported from the vessel statistics prototype (vfig.py), unchanged."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"        # categorical slots, fixed order
CLASS_COL = dict(measured=C1, provisional=C2, unresolved=C3)
CLASS_LAB = dict(measured="measured (width, 30 µm and up)", provisional="provisional (width, 20-30 µm)", unresolved="unresolved (from contrast, under 20 µm)")
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
SEQ_WARM = LinearSegmentedColormap.from_list("seq_warm", ["#fde3c8", "#f9b27a", "#f47230", "#b8480f", "#6e2600"])
UM = 3.26

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans"})


def _bg(ax, S, light=0.55):
    img = S.get("mean8"); valid = S["valid"]
    if img is None:
        od = S["od"]; img = np.clip(255 * (1 - (od - np.percentile(od[valid], 1)) / (np.percentile(od[valid], 99.5) - np.percentile(od[valid], 1) + 1e-9)), 0, 255)
    g = img.astype(float) / 255.0; g = 1 - (1 - g) * (1 - light); g = np.where(valid, g, 1.0)
    ax.imshow(g, cmap="gray", vmin=0, vmax=1, interpolation="bilinear"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    H, W = valid.shape; ax.set_xlim(0, W); ax.set_ylim(H, 0)


def _scalebar(ax, S, um=UM, mm=0.5):
    H, W = S["valid"].shape; L = mm * 1000 / um; x0, y0 = W - L - 30, H - 22
    ax.plot([x0, x0 + L], [y0, y0], color=INK, lw=2.5, solid_capstyle="butt"); ax.text(x0 + L / 2, y0 - 8, f"{mm:g} mm", ha="center", va="bottom", fontsize=8, color=INK)


def _lw(d_um, ptpx):
    return float(np.clip(0.45 * d_um / UM * ptpx, 0.9, 4.0))


def network_map(ax, S, A, colour="class", ptpx=0.6, label_ids=()):
    _bg(ax, S); rows = {r["vessel"]: r for r in A["rows"]}; sm = None
    if colour == "speed":
        rep = [r["speed_um_s"] for r in A["rows"] if r["speed_reportable"]]; vmax = float(np.percentile(rep, 95)) if rep else 1.0
        norm = plt.Normalize(0, vmax); sm = plt.cm.ScalarMappable(norm=norm, cmap=SEQ_WARM)
    for v in S["V"]:
        r = rows[v["id"]]; P = np.asarray(v["path"])
        if colour == "class": c = CLASS_COL[r["d_class"]]
        else: c = sm.to_rgba(r["speed_um_s"]) if r["speed_reportable"] else "#9c9c9c"
        ax.plot(P[:, 0], P[:, 1], color="white", lw=_lw(r["d_um"], ptpx) + 1.2, solid_capstyle="round", zorder=2)
        ax.plot(P[:, 0], P[:, 1], color=c, lw=_lw(r["d_um"], ptpx), solid_capstyle="round", zorder=3)
        if colour == "speed" and r["speed_reportable"] and len(P) >= 40:
            n = len(P); step = max(60, n // 4)
            for i in range(step // 2, n - 6, step):
                a, b = (P[i], P[i + 5]) if r["speed_px_frame"] > 0 else (P[i + 5], P[i])
                ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=9), zorder=5)
    if colour == "class":
        J = A["junctions"]
        for kind, mk, lab in (("junction", dict(marker="o", s=14, facecolor=INK, edgecolor="white", linewidth=0.6), "junction"), ("t-contact", dict(marker="o", s=16, facecolor="white", edgecolor=INK, linewidth=0.9), "T-contact (branch or pass-over undecided)")):
            P = np.array([[j["x_px"], j["y_px"]] for j in J if j["kind"] == kind]).reshape(-1, 2)
            if len(P): ax.scatter(P[:, 0], P[:, 1], zorder=6, label=lab, **mk)
        X = np.array([x["p"] for x in S["R"].get("crossings", []) if x["kind"] in ("crossing", "contact")]).reshape(-1, 2)
        if len(X): ax.scatter(X[:, 0], X[:, 1], marker="x", s=22, color=INK, linewidth=1.0, zorder=6, label="crossing")
        for c in ("measured", "provisional", "unresolved"): ax.plot([], [], color=CLASS_COL[c], lw=2.5, label=CLASS_LAB[c])
        ax.legend(loc="upper left", fontsize=7.5, ncol=3, framealpha=0.85, frameon=True, edgecolor="none", borderpad=0.5)
    for k, vid in enumerate(label_ids):
        v = next(x for x in S["V"] if x["id"] == vid); P = np.asarray(v["path"]); p = P[len(P) // 2]
        ax.text(p[0], p[1] - 14, "ABCDEFGH"[k], fontsize=11, fontweight="bold", color=INK, ha="center", va="bottom", zorder=8, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=INK2, lw=0.5))
    _scalebar(ax, S)
    return sm


def main_vessels(A, n=3):
    """the longest vessels with a measured diameter and a reportable speed (fallback: the longest)"""
    R = sorted([r for r in A["rows"] if r["d_class"] == "measured" and r["speed_reportable"]], key=lambda r: -r["length_mm"])
    if len(R) < n: R += sorted([r for r in A["rows"] if r not in R], key=lambda r: -r["length_mm"])
    return [r["vessel"] for r in R[:n]]


def _hist(ax, x, bins, color=C1, label=None, log=False):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    ax.hist(x, bins=bins, color=color, edgecolor="white", linewidth=0.8, label=label)
    if log and len(x): ax.set_xscale("log")
    if len(x): ax.axvline(np.median(x), color=INK, lw=1.0, ls=(0, (4, 2))); ax.text(0.98, 0.95, f"n = {len(x)}\nmedian {np.median(x):.3g}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)


def _loglog(ax, data):
    if not len(data): ax.text(0.5, 0.5, "no vessel qualifies", transform=ax.transAxes, ha="center", color=INK2); return
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.set_xscale("log"); ax.set_yscale("log"); lo, hi = ax.get_xlim(); t = [x for x in (5, 10, 20, 50, 100, 200, 500) if lo <= x <= hi]
    ax.xaxis.set_major_locator(FixedLocator(t)); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    lo, hi = ax.get_ylim(); ty = [y for y in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000) if lo <= y <= hi]
    if len(ty) >= 2: ax.yaxis.set_major_locator(FixedLocator(ty)); ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def dashboard(S, A, path, name):
    rows = A["rows"]; net = A["network"]; H, W = S["valid"].shape; fw = 16.0; mw = 0.92; mh = fw * mw * H / W; ptpx = 72 * fw * mw / W
    head, gap, low = 1.5, 0.5, 10.6; fh = head + 2 * (mh + gap) + low; fig = plt.figure(figsize=(fw, fh)); yb = lambda inch: inch / fh
    gs = fig.add_gridspec(3, 4, hspace=0.5, wspace=0.3, left=0.05, right=0.97, top=yb(low - 0.45), bottom=yb(0.55))
    ax_head = fig.add_axes([0.05, yb(fh - head + 0.35), 0.92, yb(head - 0.5)]); ax_m1 = fig.add_axes([0.035, yb(low + mh + gap), mw, yb(mh)]); ax_m2 = fig.add_axes([0.035, yb(low), mw, yb(mh)])
    main = main_vessels(A, 3)
    # header: summary numbers
    ax = ax_head; ax.axis("off")
    ax.text(0, 1.0, f"Vessel statistics: recording {name}", fontsize=15, fontweight="bold", va="top")
    sp = net["speed"]; mu = net["murray"]; pl = A["pulse"]; rep = [r for r in rows if r["speed_reportable"]]; fl = [r for r in rows if np.isfinite(r["flow_pl_s"])]
    med = lambda k, R=rows: (float(np.nanmedian([r[k] for r in R])) if len(R) and np.isfinite([r[k] for r in R]).any() else float("nan"))
    tiles = [("field", f"{net['field_mm2']:.1f} mm²"), ("vessels", f"{net['vessels']}"), ("length density", f"{net['length_density_mm_mm2']:.2f} mm/mm²"), ("area fraction", f"{100*net['area_fraction']:.0f} %"),
             ("branch points", f"{net['branch_point_density_mm2']:.1f} /mm²"), ("crossings", f"{net['crossing_density_mm2']:.1f} /mm²"), ("fractal dimension", f"{net['fractal_dim_centreline']:.2f}"),
             ("median speed", f"{sp['median_um_s'] or float('nan'):.0f} µm/s"), ("speeds reportable", f"{sp['reportable']} ({100*sp['length_share']:.0f} % of length)"),
             ("median flow", f"{med('flow_pl_s', fl):.0f} pL/s" if fl else "none"), ("median shear rate", f"{med('shear_rate_s', fl):.0f} /s" if fl else "none"),
             ("median arc/chord", f"{med('tort_dm'):.3f}")]
    for i, (k, v) in enumerate(tiles):
        x = (i % 6) / 6.0; y = 0.62 - 0.42 * (i // 6); ax.text(x, y, k, fontsize=8.5, color=INK2, va="top"); ax.text(x, y - 0.14, v, fontsize=12.5, fontweight="bold", va="top")
    note = (f"{S['fps']:.1f} frames/s, 3.26 µm/px. Speed cannot be read above {sp['aliasing_limit_um_s']/1000:.2f} mm/s at this frame rate. Diameters under 30 µm are not measurements: 20-30 µm provisional, under 20 µm an equivalent from contrast. "
            f"Curvature and tortuosity at a smoothing scale of {net['settings']['sigma_um']:.0f} µm.")
    ax.text(0, -0.28, note, fontsize=8, color=INK2, va="top", wrap=True)
    # maps
    ax = ax_m1; network_map(ax, S, A, "class", ptpx, main); ax.set_title("Network: diameter class, junctions, crossings (letters: the vessels profiled below)")
    ax = ax_m2; sm = network_map(ax, S, A, "speed", ptpx, main); ax.set_title("Red-cell speed and direction of flow (grey: no reportable speed)")
    cax = fig.add_axes([0.035 + mw + 0.004, yb(low + 0.15 * mh), 0.008, yb(0.7 * mh)]); cb = fig.colorbar(sm, cax=cax); cax.set_title("µm/s", fontsize=8, fontweight="normal", loc="left"); cb.outline.set_visible(False)
    # distributions
    ax = fig.add_subplot(gs[0, 0]); d = {c: [r["d_um"] for r in rows if r["d_class"] == c] for c in CLASS_COL}; bins = np.arange(8, max(110, max(max(v) if v else 0 for v in d.values()) + 8), 4)
    for c in ("unresolved", "provisional", "measured"): ax.hist(d[c], bins=bins, color=CLASS_COL[c], edgecolor="white", linewidth=0.8, label=c)
    ax.set_title("Diameter"); ax.set_xlabel("diameter, µm"); ax.set_ylabel("vessels"); ax.legend(fontsize=7.5)
    ax = fig.add_subplot(gs[0, 1]); x = [r["speed_um_s"] for r in rep]; _hist(ax, x, np.linspace(0, max(1200, np.max(x) if x else 1200), 25), C1); ax.set_title("Red-cell speed (reportable vessels)"); ax.set_xlabel("speed, µm/s"); ax.set_ylabel("vessels")
    ax = fig.add_subplot(gs[0, 2]); x = np.array([r["tort_dm"] for r in rows]) - 1; x = x[np.isfinite(x) & (x > 0)]; _hist(ax, x, np.logspace(-4, 0.3, 24), C1, log=True); ax.set_title("Tortuosity: arc/chord − 1"); ax.set_xlabel("arc/chord − 1 (log scale)"); ax.set_ylabel("vessels")
    ax = fig.add_subplot(gs[0, 3]); x = [r["tort_soam_rad_mm"] for r in rows]; _hist(ax, x, 22, C1); ax.set_title("Tortuosity: turning per length"); ax.set_xlabel("sum of angles / length, rad/mm"); ax.set_ylabel("vessels")
    # relations
    ax = fig.add_subplot(gs[1, 0])
    for c in ("measured", "provisional", "unresolved"):
        R = [r for r in rep if r["d_class"] == c]; ax.scatter([r["d_um"] for r in R], [r["speed_um_s"] for r in R], s=22, color=CLASS_COL[c], edgecolor="white", linewidth=0.6, label=c, zorder=3)
    f = net["speed_vs_diameter"].get("width", {})
    if f.get("exponent") is not None:
        xx = np.linspace(20, max(r["d_um"] for r in rep), 50); ax.plot(xx, f["a"] * xx ** f["exponent"], color=INK, lw=1.2); ax.text(0.03, 0.97, f"width-measured: v ∝ d^{f['exponent']:.2f} ± {f['exponent_se']:.2f}\nr = {f['r']:.2f}, n = {f['n']}", transform=ax.transAxes, va="top", fontsize=8, color=INK2)
    _loglog(ax, rep); ax.set_title("Speed against diameter"); ax.set_xlabel("diameter, µm"); ax.set_ylabel("speed, µm/s"); ax.legend(fontsize=7.5, loc="lower right") if rep else None
    ax = fig.add_subplot(gs[1, 1])
    for c in ("measured", "provisional"):
        R = [r for r in fl if r["d_class"] == c]; ax.scatter([r["d_um"] for r in R], [r["flow_pl_s"] for r in R], s=22, color=CLASS_COL[c], edgecolor="white", linewidth=0.6, label=c, zorder=3)
    if len(fl) >= 6:
        x = np.log([r["d_um"] for r in fl]); y = np.log([r["flow_pl_s"] for r in fl]); b, a = np.polyfit(x, y, 1); xx = np.linspace(x.min(), x.max(), 20); ax.plot(np.exp(xx), np.exp(a + b * xx), color=INK, lw=1.2)
        ax.text(0.03, 0.97, f"Q ∝ d^{b:.2f}, n = {len(fl)}", transform=ax.transAxes, va="top", fontsize=8, color=INK2)
    _loglog(ax, fl); ax.set_title("Flow against diameter"); ax.set_xlabel("diameter, µm"); ax.set_ylabel("flow, pL/s"); ax.legend(fontsize=7.5, loc="lower right") if fl else None
    ax = fig.add_subplot(gs[1, 2])
    for c in ("measured", "provisional"):
        R = [r for r in fl if r["d_class"] == c]; ax.scatter([r["d_um"] for r in R], [r["shear_rate_s"] for r in R], s=22, color=CLASS_COL[c], edgecolor="white", linewidth=0.6, label=c, zorder=3)
    _loglog(ax, fl); ax.set_title("Wall shear rate against diameter"); ax.set_xlabel("diameter, µm"); ax.set_ylabel("shear rate, 1/s"); ax.legend(fontsize=7.5, loc="upper right") if fl else None
    ax = fig.add_subplot(gs[1, 3]); J = [j for j in A["junctions"] if j.get("all_resolved") and j["kind"] == "junction" and j.get("degree") == 3]
    _hist(ax, [j["murray_ratio"] for j in J], np.linspace(0, 3, 25), C1); ax.axvline(1.0, color=C5, lw=1.2); ax.text(1.03, ax.get_ylim()[1] * 0.6, "Murray's law", color=INK2, fontsize=8, rotation=90, va="center")
    ax.set_title("Murray ratio at junctions"); ax.set_xlabel("ratio"); ax.set_ylabel("junctions")
    # profiles
    byv = {v["id"]: v for v in S["V"]}; cols = (C1, C2, C3); axd = fig.add_subplot(gs[2, 0]); axs = fig.add_subplot(gs[2, 1])
    rr = {r["vessel"]: r for r in rows}
    for k, vid in enumerate(main):
        v = byv[vid]; s = np.arange(len(v["path"])) * UM / 1000; lab = f"{'ABC'[k]}: {rr[vid]['d_um']:.0f} µm, {rr[vid]['length_mm']:.1f} mm"
        d = 2 * UM * np.asarray(v["r"], float); pad = int(max(6, 0.75 * np.median(v["r"])))
        for b in list(v.get("breaks", [])) + [len(d) - 1]: d[max(0, b - pad):b + pad + 1] = np.nan          # joins between pieces and the ends: the width there is the junction's
        axd.plot(s, d, color=cols[k], lw=1.4, label=lab)
        if "speed_along" in v:
            c, vs = v["speed_along"]; axs.plot(c * UM / 1000, vs, color=cols[k], lw=1.6, marker="o", ms=4.5, mec="white", mew=0.6, label="ABC"[k])
    axd.set_title("Width along vessels A, B, C"); axd.set_xlabel("distance along the vessel, mm"); axd.set_ylabel("fitted width, µm"); axd.legend(fontsize=7.5); axd.set_ylim(0, None)
    axs.set_title("Speed along A, B, C"); axs.set_xlabel("distance along the vessel, mm"); axs.set_ylabel("speed, µm/s"); axs.set_ylim(0, None)
    if axs.lines: axs.legend(fontsize=7.5)
    axp = fig.add_subplot(gs[2, 2]); axf = fig.add_subplot(gs[2, 3])
    if pl.get("ok"):
        axp.plot(pl["t"], 100 * pl["m"], color=C1, lw=1.4); axp.axhline(0, color=INK2, lw=0.6); axp.set_title(f"Speed over time, {pl['vessels']} vessels pooled"); axp.set_xlabel("time, s"); axp.set_ylabel("change from mean speed, %")
        m = pl["f"] <= 5; axf.plot(pl["f"][m], pl["P"][m], color=C1, lw=1.4); axf.axvspan(pl["band"][0], pl["band"][1], color=GRID, alpha=0.6, lw=0); axf.axhline(pl["null_p95"], color=INK2, lw=0.9, ls=(0, (4, 2)))
        axf.text(4.95, pl["null_p95"], "95 % of time-shuffled vessels", ha="right", va="bottom", fontsize=7.5, color=INK2)
        sh = pl.get("split_half") or {}; sig = pl["p_value"] < 0.05 and (sh.get("p") or 1) < 0.05; axf.set_title("Its spectrum" + (f": peak at {pl['peak_hz']:.2f} Hz ({pl['peak_bpm']:.0f} per min)" if sig else ": no peak above chance"))
        axf.set_xlabel("frequency, Hz"); axf.set_ylabel("power"); axf.text(0.98, 0.95, f"p = {pl['p_value']:.3f}\ntwo halves of the vessels: r = {sh.get('r') or float('nan'):.2f}\namplitude ±{100*pl['amplitude']:.0f} %\nresolution {pl['resolution_hz']:.2f} Hz", transform=axf.transAxes, ha="right", va="top", fontsize=8, color=INK2)
    else:
        for a_ in (axp, axf): a_.axis("off")
        axp.text(0, 0.5, "No speed time series: " + pl.get("why", ""), color=INK2)
    fig.savefig(path, dpi=110); plt.close(fig)
