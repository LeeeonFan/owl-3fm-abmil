"""Default report sections (one page each)."""

from __future__ import annotations

import numpy as np

from pathfusion.attribution.render import paint_tiles
from pathfusion.registry import register
from owl.report.builder import ReportContext, downscale_map

MAX_SIDE = 900  # map/thumbnail pixels on the longer side in the PDF


def _title(fig, text: str, sub: str = "") -> None:
    fig.text(0.08, 0.955, text, fontsize=15, weight="bold")
    if sub:
        fig.text(0.08, 0.932, sub, fontsize=9, color="0.35")


def _map(ctx: ReportContext, values: np.ndarray) -> np.ndarray:
    heat = paint_tiles(values, ctx.coords, ctx.read_size, ctx.map_shape, ctx.map_downsample)
    return downscale_map(heat, MAX_SIDE)


def _show_overlay(ax, ctx: ReportContext, heat: np.ndarray, cmap: str, title: str, vmax: float) -> None:
    if ctx.thumbnail is not None:
        ax.imshow(ctx.thumbnail, extent=(0, heat.shape[1], heat.shape[0], 0))
    masked = np.ma.masked_invalid(np.where(heat > 0, heat, np.nan))
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=vmax, alpha=0.65, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return im


@register("report_section", "prediction")
def prediction_section(ctx: ReportContext, fig) -> None:
    p = ctx.prediction
    _title(fig, "1. Prediction", "What the model predicts for this case, and how certain it is")
    lines = []
    if ctx.label_type == "survival":
        if "predicted_years" in p:
            lines.append(f"Predicted time to biochemical recurrence (RMST): {p['predicted_years']:.2f} years")
        if "risk_group" in p:
            lines.append(f"Risk group: {p['risk_group'].upper()}")
        if "percentile" in p:
            lines.append(f"Risk percentile within the training cohort: {p['percentile']:.0f}")
        lines.append(f"Model risk score (log-hazard): {p['output']:.3f}")
    else:
        lines.append(f"Model output: {p['output']}")
    if ctx.fold_outputs is not None and len(ctx.fold_outputs) > 1:
        f = np.asarray(ctx.fold_outputs, dtype=float)
        lines.append(f"Cross-validation models: risk {f.mean():.3f} +/- {f.std(ddof=1):.3f} (n={len(f)})")
    for i, line in enumerate(lines):
        fig.text(0.08, 0.88 - 0.028 * i, line, fontsize=10.5)

    ax = fig.add_axes([0.12, 0.30, 0.78, 0.40])
    for group, (t, s) in sorted(ctx.reference_curves.items()):
        ax.step(t, s, where="post", lw=1.2, alpha=0.8, label=f"training cohort: {group} risk (Kaplan-Meier)")
    if ctx.survival_curve is not None:
        t, s = ctx.survival_curve
        ax.step(t, s, where="post", lw=2.5, color="black", label="this case (model)")
    ax.set_xlabel("years")
    ax.set_ylabel("probability of no recurrence")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc="lower left")
    fig.text(0.08, 0.22, "The predicted time is the restricted mean survival time of the model's survival curve "
             "(Cox model with Breslow baseline fitted on the training cohort). Risk groups are tertiles of "
             "training-cohort risk.", fontsize=8.5, wrap=True, color="0.25")


@register("report_section", "where")
def where_section(ctx: ReportContext, fig) -> None:
    _title(fig, "2. Where the model looked",
           "Tile-level gradient x input attribution; red increases, blue decreases predicted risk")
    total = ctx.total_attribution
    vmax = float(np.percentile(np.abs(total), 99)) or 1.0
    ax1 = fig.add_axes([0.05, 0.50, 0.44, 0.40])
    _show_overlay(ax1, ctx, _map(ctx, np.clip(total, 0, None)), "Reds", "risk-increasing regions", vmax)
    ax2 = fig.add_axes([0.51, 0.50, 0.44, 0.40])
    _show_overlay(ax2, ctx, _map(ctx, np.clip(-total, 0, None)), "Blues", "risk-decreasing regions", vmax)

    n = len(ctx.fms)
    width = 0.86 / max(n, 1)
    for i, fm in enumerate(ctx.fms):
        ax = fig.add_axes([0.07 + i * width, 0.22, width * 0.95, 0.24])
        a = ctx.attribution_per_fm[fm]
        vm = float(np.percentile(np.abs(a), 99)) or 1.0
        _show_overlay(ax, ctx, _map(ctx, np.clip(a, 0, None)), "Reds", f"{fm}: risk-increasing", vm)

    mass = {fm: float(np.abs(ctx.attribution_per_fm[fm]).sum()) for fm in ctx.fms}
    total_mass = sum(mass.values()) or 1.0
    ax3 = fig.add_axes([0.25, 0.06, 0.5, 0.11])
    ax3.barh(list(mass), [m / total_mass for m in mass.values()], color="0.4")
    ax3.set_xlim(0, 1)
    ax3.set_xlabel("share of total attribution (per foundation model)", fontsize=8)
    ax3.tick_params(labelsize=8)


@register("report_section", "what")
def what_section(ctx: ReportContext, fig) -> None:
    _title(fig, "3. What the model saw",
           "Most influential tiles and data-driven tissue phenotypes (no annotations or grading used)")
    for row, (key, label) in enumerate([("increase", "Tiles that most increase risk"),
                                        ("decrease", "Tiles that most decrease risk")]):
        tiles = ctx.tile_images.get(key, [])[:6]
        fig.text(0.08, 0.895 - row * 0.2, label, fontsize=10, weight="bold")
        for j, (img, score) in enumerate(tiles):
            ax = fig.add_axes([0.06 + j * 0.15, 0.735 - row * 0.2, 0.14, 0.14])
            ax.imshow(img)
            ax.set_title(f"{score:+.3f}", fontsize=7)
            ax.axis("off")
        if not tiles:
            fig.text(0.08, 0.80 - row * 0.2, "(tile images not available)", fontsize=8, color="0.4")

    ax = fig.add_axes([0.06, 0.06, 0.88, 0.42])
    ax.axis("off")
    if ctx.phenotype_patient is None:
        ax.text(0, 0.9, "Phenotype analysis not available.", fontsize=9)
        return
    pt = ctx.phenotype_patient.copy()
    if ctx.phenotype_cohort is not None:
        pt = pt.merge(ctx.phenotype_cohort[["phenotype", "hr_per_sd", "p"]], on="phenotype", how="left")
    pt = pt.sort_values("increase_share", ascending=False)
    header = ["phenotype", "tiles %", "risk-increasing %", "risk-decreasing %", "cohort HR/SD", "p"]
    cells = []
    for _, r in pt.iterrows():
        k = int(r["phenotype"])
        name = ctx.phenotype_names.get(k, f"P{k}")
        cells.append([name, f"{100 * r['tile_share']:.1f}", f"{100 * r['increase_share']:.1f}",
                      f"{100 * r['decrease_share']:.1f}",
                      "" if np.isnan(r.get("hr_per_sd", np.nan)) else f"{r['hr_per_sd']:.2f}",
                      "" if np.isnan(r.get("p", np.nan)) else f"{r['p']:.3f}"])
    table = ax.table(cellText=cells, colLabels=header, loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.25)
    ax.set_title("Phenotypes (k-means on foundation-model features of training tiles). "
                 "Cohort HR: hazard ratio per SD of a patient's phenotype fraction, training cohort.",
                 fontsize=8, loc="left")


@register("report_section", "reliability")
def reliability_section(ctx: ReportContext, fig) -> None:
    _title(fig, "4. How reliable is this explanation",
           "Deletion test: remove the most risk-increasing tiles vs the same number of random tiles")
    f = ctx.faithfulness
    if not f:
        fig.text(0.08, 0.85, "Faithfulness test not available for this case.", fontsize=10)
        return
    fracs = sorted(float(k.split("@")[1]) for k in f if k.startswith("delta_top@"))
    top = [f[f"delta_top@{x:g}"] for x in fracs]
    rnd = [f[f"delta_random@{x:g}"] for x in fracs]
    ax = fig.add_axes([0.12, 0.45, 0.78, 0.40])
    xs = np.arange(len(fracs))
    ax.bar(xs - 0.2, top, 0.4, label="remove top-attributed tiles", color="tab:red")
    ax.bar(xs + 0.2, rnd, 0.4, label="remove random tiles (mean)", color="0.6")
    ax.set_xticks(xs, [f"{100 * x:g}%" for x in fracs])
    ax.set_xlabel("fraction of tiles removed")
    ax.set_ylabel("change in predicted risk")
    ax.axhline(0, color="black", lw=0.8)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    gaps = [f[f"gap@{x:g}"] for x in fracs]
    verdict = ("The attribution identifies tiles that drive the prediction more than random tiles do."
               if np.mean(gaps) > 0 else
               "Warning: removing top-attributed tiles changes the prediction no more than random removal; "
               "treat this explanation with caution.")
    fig.text(0.08, 0.36, verdict, fontsize=10, wrap=True)
    fig.text(0.08, 0.31, f"Base risk {f['base']:.3f}; mean gap {np.mean(gaps):+.3f}.", fontsize=9, color="0.3")


@register("report_section", "notes")
def notes_section(ctx: ReportContext, fig) -> None:
    _title(fig, "5. Method and limitations")
    n = ctx.notes
    text = [
        "Method",
        f"  Model: {n.get('model_tag', '?')}. Foundation models: {', '.join(ctx.fms)}.",
        f"  Tiles: {n.get('tiling', '?')}; {len(ctx.coords)} tiles analysed (spatially uniform budget).",
        "  Training used only H&E slides and patient outcomes (no annotations, no grading systems).",
        "  Attribution: gradient x input of the predicted risk w.r.t. each tile's foundation-model features.",
        "  Phenotypes: unsupervised clusters of training tiles; names, if any, were assigned after the fact.",
        "",
        "Limitations",
        "  Attributions explain this model, not the biology; associations are not causal.",
        "  Phenotype-outcome associations are univariate and estimated on the training cohort only.",
        "  Research use only. Not for clinical decision making.",
        "",
        f"Software: pathfusion {n.get('version', '')}, commit {str(n.get('git_commit', ''))[:10]}.",
    ]
    for i, line in enumerate(text):
        fig.text(0.08, 0.89 - 0.026 * i, line, fontsize=9.5, weight="bold" if line in ("Method", "Limitations") else None)

