"""Generate LaTeX table bodies directly from realized_summary.csv and pace/revision/*.csv."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PACE_ROOT = REPO / "pace"
REV_DIR = PACE_ROOT / "revision"

DS_ORDER = ["lisa_sign", "lisa_light", "gtsrb", "openlane_v2"]
DS_NAMES = {
    "lisa_sign": "LISA Sign",
    "lisa_light": "LISA Light",
    "gtsrb": "GTSRB",
    "openlane_v2": "OpenLane-V2",
}
DS_LABELS = {
    "lisa_sign": r"LISA Sign ($15$)",
    "lisa_light": r"LISA Light ($22$)",
    "gtsrb": r"GTSRB ($1{,}307$)",
    "openlane_v2": r"OpenLane-V2 ($589$)",
}

REALIZED_SUMMARY_PATHS = {
    "lisa_sign": PACE_ROOT / "results_lisa_sign" / "eval" / "realized_summary.csv",
    "lisa_light": PACE_ROOT / "results_lisa_light (1)" / "eval" / "realized_summary.csv",
    "gtsrb": PACE_ROOT / "results_gtsrb" / "eval" / "realized_summary.csv",
    "openlane_v2": (
        PACE_ROOT
        / "commit_openlane_v2-20261208T114353Z-1-001"
        / "commit_openlane_v2"
        / "eval"
        / "realized_summary.csv"
    ),
}

BACKBONES = [
    ("convnext_tiny", "ConvNeXt-Tiny"),
    ("dinov2_small", "DINOv2-Small"),
    ("resnet50", "ResNet-50"),
    ("vit_small", "ViT-Small"),
]

MAIN_POLICIES = [
    ("fixed", "Fixed"),
    ("confidence", "Conf."),
    ("margin", "Margin"),
    ("stable", "Stable"),
    ("cn", "CN"),
    ("rac+geo", "RAC+G"),
]

PACING_POLICIES = ["fixed", "confidence", "margin", "stable", "cn"]
PACING_LABELS = {
    "fixed": "Fixed",
    "confidence": "Conf.",
    "margin": "Margin",
    "stable": "Stable",
    "cn": "CN",
}


def ci_excludes_zero(lo: float, hi: float) -> bool:
    return (lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0)


def fmt_signed(val: float) -> str:
    if abs(float(val)) < 0.005:
        return "0.00"
    return f"{float(val):+.2f}"


def load_realized_summaries() -> pd.DataFrame:
    dfs = []
    for ds in DS_ORDER:
        df = pd.read_csv(REALIZED_SUMMARY_PATHS[ds])
        df["dataset"] = ds
        dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)

    # Assert backbone-level constants are invariant across policies
    for (ds, bb), grp in all_df.groupby(["dataset", "backbone"]):
        for col in ("first_acc", "end_acc", "ms_per_call"):
            span = float(grp[col].max() - grp[col].min())
            assert span < 1e-9, f"{col} varies across policies for {ds}/{bb}: span={span}"
    return all_df


def make_table2_acc() -> str:
    df = load_realized_summaries().set_index(["dataset", "backbone", "policy"])
    lines = []
    for bb_i, (bb, bb_label) in enumerate(BACKBONES):
        best_rc = {
            ds: max(round(float(df.loc[(ds, bb, pol), "rc_auc"]), 2) for pol, _ in MAIN_POLICIES)
            for ds in DS_ORDER
        }
        for pol_i, (pol, pol_label) in enumerate(MAIN_POLICIES):
            prefix = rf"\multirow{{6}}{{*}}{{{bb_label}}}" if pol_i == 0 else " "
            cells = [prefix, pol_label]
            for ds in DS_ORDER:
                rc = float(df.loc[(ds, bb, pol), "rc_auc"])
                cells.append(rf"\textbf{{{rc:.2f}}}" if round(rc, 2) == best_rc[ds] else f"{rc:.2f}")
            lines.append(" & ".join(cells) + r" \\")
        if bb_i < len(BACKBONES) - 1:
            lines.append(r"\midrule")
    return "\n".join(lines)


def make_table3_cost() -> str:
    df = load_realized_summaries().set_index(["dataset", "backbone", "policy"])
    lines = []
    for bb_i, (bb, bb_label) in enumerate(BACKBONES):
        best_c99 = {
            ds: min(round(float(df.loc[(ds, bb, pol), "calls_to_99"]), 2) for pol, _ in MAIN_POLICIES)
            for ds in DS_ORDER
        }
        best_cend = {
            ds: min(round(float(df.loc[(ds, bb, pol), "calls_to_end"]), 2) for pol, _ in MAIN_POLICIES)
            for ds in DS_ORDER
        }
        for pol_i, (pol, pol_label) in enumerate(MAIN_POLICIES):
            prefix = rf"\multirow{{6}}{{*}}{{{bb_label}}}" if pol_i == 0 else " "
            cells = [prefix, pol_label]
            for ds in DS_ORDER:
                r = df.loc[(ds, bb, pol)]
                c99 = float(r["calls_to_99"])
                cend = float(r["calls_to_end"])
                c99_str = rf"\textbf{{{c99:.2f}}}" if round(c99, 2) == best_c99[ds] else f"{c99:.2f}"
                cend_str = rf"\textbf{{{cend:.2f}}}" if round(cend, 2) == best_cend[ds] else f"{cend:.2f}"
                cells.extend([c99_str, cend_str])
            lines.append(" & ".join(cells) + r" \\")
        if bb_i < len(BACKBONES) - 1:
            lines.append(r"\midrule")
    return "\n".join(lines)


def _load_dual_002_map() -> dict[tuple[str, str], dict[str, float | bool]]:
    out: dict[tuple[str, str], dict[str, float | bool]] = {}
    for sc in ("cn", "confidence"):
        df = pd.read_csv(REV_DIR / f"controller_ci_{sc}.csv")
        sub = df[
            (df["scope"] == "dataset_mean")
            & (df["controller"] == "dual_unclipped")
            & (df["row_kind"] == "fixed_grid")
            & (np.isclose(df["eta"], 0.02))
        ].set_index("dataset")
        for ds in DS_ORDER:
            r = sub.loc[ds]
            out[(ds, sc)] = {
                "E_D": float(r["violation_pct"]),
                "iso_D": float(r["iso_gap_pp"]),
                "sig_D": ci_excludes_zero(float(r["dE_vs_static_ci_low"]), float(r["dE_vs_static_ci_high"])),
            }

    margin_ci = pd.read_csv(PACE_ROOT / "pace_dual_ci_all.csv")
    margin_ci = margin_ci[
        (margin_ci["scope"] == "dataset_mean")
        & (margin_ci["scorer"] == "margin")
        & (np.isclose(margin_ci["eta"], 0.02))
    ].set_index("dataset")
    margin_ab = pd.read_csv(PACE_ROOT / "pace_controller_ablation.csv")
    margin_ab = margin_ab[
        (margin_ab["scope"] == "dataset_mean")
        & (margin_ab["scorer"] == "margin")
        & (margin_ab["controller"] == "dual_unclipped")
        & (np.isclose(margin_ab["eta"], 0.02))
    ].set_index("dataset")
    for ds in DS_ORDER:
        rc = margin_ci.loc[ds]
        ra = margin_ab.loc[ds]
        assert abs(float(rc["paced_violation_pct"]) - float(ra["violation_pct"])) < 1e-9
        out[(ds, "margin")] = {
            "E_D": float(rc["paced_violation_pct"]),
            "iso_D": float(ra["iso_gap_pp"]),
            "sig_D": ci_excludes_zero(
                float(rc["violation_reduction_ci_low"]),
                float(rc["violation_reduction_ci_high"]),
            ),
        }
    return out


def make_table4_pacing() -> str:
    iso = pd.read_csv(REV_DIR / "iso_table2.csv").set_index(["dataset", "scorer"])
    dual_map = _load_dual_002_map()

    lines = []
    for ds_i, ds in enumerate(DS_ORDER):
        for pol_i, pol in enumerate(PACING_POLICIES):
            r = iso.loc[(ds, pol)]
            e_s = float(r["E_S"])
            e_m = float(r["E_M"])
            e_p = float(r["E_P"])
            sig_p = ci_excludes_zero(float(r["dE_vs_S_ci_low"]), float(r["dE_vs_S_ci_high"]))
            iso_p = float(r["iso_P_pp"])

            dual_info = dual_map.get((ds, pol))
            vals = [e_s, e_m, e_p] + ([float(dual_info["E_D"])] if dual_info is not None else [])
            best_e = min(round(v, 2) for v in vals)

            def fmt_e(val: float, dag: bool = False) -> str:
                s = rf"\mathbf{{{val:.2f}}}" if round(val, 2) == best_e else f"{val:.2f}"
                if dag:
                    s += r"^{\dagger}"
                return f"${s}$"

            s_col = fmt_e(e_s)
            m_col = fmt_e(e_m)
            p_col = fmt_e(e_p, dag=sig_p)
            iso_p_col = f"${fmt_signed(iso_p)}$"
            if dual_info is not None:
                e_d = float(dual_info["E_D"])
                sig_d = bool(dual_info["sig_D"])
                iso_d = float(dual_info["iso_D"])
                d_col = fmt_e(e_d, dag=sig_d)
                iso_d_col = f"${fmt_signed(iso_d)}$"
            else:
                d_col = "--"
                iso_d_col = "--"

            prefix = rf"\multirow{{5}}{{*}}{{{DS_LABELS[ds]}}}" if pol_i == 0 else " "
            lines.append(
                f"{prefix} & {PACING_LABELS[pol]} & {s_col} & {m_col} & {p_col} & {d_col} & {iso_p_col} & {iso_d_col} \\\\"
            )
        if ds_i < len(DS_ORDER) - 1:
            lines.append(r"\midrule")
    return "\n".join(lines)


def main() -> None:
    print("===== TABLE 2 (PER-BACKBONE ACCURACY SUMMARY) =====")
    print(make_table2_acc())
    print("\n===== TABLE 3 (PER-BACKBONE COST SUMMARY) =====")
    print(make_table3_cost())
    print("\n===== TABLE 4 (PACING SUMMARY) =====")
    print(make_table4_pacing())


if __name__ == "__main__":
    main()
