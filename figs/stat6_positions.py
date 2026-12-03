"""STAT6 の記載と埋め込みの上の位置（paper1/v2 の本文の図）: figs/pathology_checks.py の c–e だけを a–c として組む。

    a–b  コホート全体の UMAP に、STAT6 免疫染色の記載がある院内の症例を重ねる（a 補正なし / b 平行移動）。描画は pathology_checks._stat6_umap。
    c    距離の差 d(髄膜腫の平均) − d(SFT の平均)（EBRAINS の平均、> 0 で SFT 側）を STAT6 の状態の群ごとに（pathology_checks._margins）。
         補正なしの側に、診断と反対側に割り当てられた院内の症例（misassigned_cases の図の行）の位置を、その図のパネル記号で示す
         （症例番号は出さない）。
除外した EBRAINS の 1 患者のパネル（pathology_checks の a–b）は Supplementary の図（figs/excluded_patient.py）に分けた（2026-12-03）。

入力: pathology_checks と同じ（output_dir/umap/{original,centroid}/coords.csv、output_dir/stat6/cases.csv、config の stat6.status_csv）、
      output_dir/misassigned_cases/cases.csv（印を付ける症例）
出力: fig/{fig n}_stat6_positions.{png,pdf}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.stat6_positions
"""
from __future__ import annotations

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from figs import MAIN, label
from figs.common import FONT, SITE_DISPLAY, config, out_root, panel, save, src_markers
from figs.misassigned_cases import rows as misassigned_rows
from figs.pathology_checks import BG_COLOR, GROUPS, OTHER_COLOR, SUBTYPES, _load, _margins, _stat6_umap
from figs.umap_held_out import TITLES, VARIANTS
from utils.display import shorten, subtype_color_map

NAME = "stat6_positions"
# c に印を付けるのは、misassigned_cases の図の行のうち診断と反対側に割り当てられた症例（role が MARK_ROLES）。記号はその図のパネル記号
MARK_ROLES = ("missed_sft", "sft_side_meningioma")
MARK_X = -0.2          # _margins の補正なしの箱の位置（群の番号 + この値）
LABEL_OFFSET = {("missed_sft", 1): (0.0, -1.2), ("sft_side_meningioma", 1): (0.34, 0.0),   # 記号を置く向き（群の中心から dx, dy）
                ("sft_side_meningioma", 2): (0.34, 0.9), ("sft_side_meningioma", 3): (-0.42, 0.9)}
LABEL_OFFSET_DEFAULT = (0.34, 0.0)


def _mark(ax: plt.Axes, cfg: dict, cases: pd.DataFrame) -> str | None:
    """補正なしの距離の差の上に、misassigned_cases の図の症例を記号で示す。その図の呼び名（例 "Fig 2"）を返す。"""
    path = out_root(cfg) / "misassigned_cases" / "cases.csv"
    if "misassigned_cases" not in MAIN or not path.exists():
        return None
    mis = pd.read_csv(path, dtype={"case_id": str})
    marked = [(role, order, "abcdefgh"[i]) for i, (role, order) in enumerate(misassigned_rows(mis)) if role in MARK_ROLES]
    mis = mis.set_index(["role", "order"])
    orig = cases[cases["condition"] == "original"].set_index("case_id")
    groups = [g for g, _ in GROUPS if (cases["group_text"] == g).any()]
    fig_no = label("misassigned_cases").split()[-1]
    for role, order, letter in marked:
        r = orig.loc[mis.loc[(role, order), "case_id"]]
        x, y = groups.index(r["group_text"]) + MARK_X, r["margin"]
        dx, dy = LABEL_OFFSET.get((role, order), LABEL_OFFSET_DEFAULT)
        ax.scatter([x], [y], s=26, facecolors="none", edgecolors="black", linewidths=0.9, zorder=6)
        ax.annotate(f"{fig_no}{letter}", (x, y), xytext=(x + dx, y + dy), fontsize=FONT - 2, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.5, shrinkA=1, shrinkB=3), zorder=7)
    return label("misassigned_cases")


def build(cfg: dict) -> plt.Figure:
    ref, site = cfg["reference"], cfg["stat6"]["site"]
    coords, status, cases = _load(cfg)
    src_mkr = src_markers(cfg, sorted(coords["original"]["source"].unique()))
    sub_color = subtype_color_map(SUBTYPES, cfg)
    men = status[status["group_text"] == "Men_STAT6tested"]
    n_sub = men["subtype"].value_counts()
    n_other = int(len(men) - sum(n_sub.get(s, 0) for s in SUBTYPES))

    fig = plt.figure(figsize=(7.2, 3.75))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[2.55, 0.9], hspace=0.2)
    mid = gs[0].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.4], wspace=0.3)
    for i, v in enumerate(VARIANTS):
        ax = fig.add_subplot(mid[0, i])
        _stat6_umap(ax, coords[v], cfg, site, ref, src_mkr, sub_color)
        ax.set_title(TITLES[v], fontsize=FONT)
        if i:
            ax.set_ylabel("")
        panel(ax, "ab"[i], x=-0.04)
    ax_c = fig.add_subplot(mid[0, 2])
    handles = _margins(ax_c, cases, ref)
    marked = _mark(ax_c, cfg, cases)
    if marked:
        handles.append(Line2D([0], [0], marker="o", mfc="none", mec="black", mew=0.9, ls="none", markersize=5, label=f"Cases in {marked}"))
    ax_c.legend(handles=handles, loc="upper right", frameon=False, fontsize=FONT - 2, handlelength=1.2, handleheight=0.9, borderaxespad=0.2)
    panel(ax_c, "c", x=-0.2)

    bot = gs[1].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.05)
    ax_l1 = fig.add_subplot(bot[0, 0]); ax_l1.axis("off")
    mkr = src_mkr[site]
    h1 = [Line2D([0], [0], marker=mkr, mfc=sub_color[s], mec="black", mew=0.4, ls="none", markersize=5,
                 label=f"{shorten(s, cfg)} ({int(n_sub.get(s, 0))})") for s in SUBTYPES]
    h1 += [Line2D([0], [0], marker=mkr, mfc=OTHER_COLOR, mec="black", mew=0.4, ls="none", markersize=5, label=f"Other ({n_other})")]
    ax_l1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, 0.55), ncol=3, frameon=False,
                 title=f"Meningioma with STAT6 recorded ({SITE_DISPLAY.get(site, site)}, n = {len(men)}), by subtype",
                 title_fontsize=FONT - 1, handlelength=1.0, columnspacing=1.0, handletextpad=0.4, borderaxespad=0, fontsize=FONT - 1)
    ax_l2 = fig.add_subplot(bot[0, 1]); ax_l2.axis("off")
    n_pos = int((status["group_text"] == "SFT_STAT6pos").sum())
    n_unt = int((status["group_text"] == "SFT_untested").sum())
    n_ref_sft = int(((coords["original"]["source"] == ref) & coords["original"]["subtype"].str.contains("sft", case=False)).sum())
    h2 = [Line2D([0], [0], marker=mkr, mfc="black", mec="black", ls="none", markersize=5,
                 label=f"SFT, STAT6+ ({SITE_DISPLAY.get(site, site)}, n = {n_pos})"),
          Line2D([0], [0], marker="D", mfc="white", mec="black", mew=0.8, ls="none", markersize=5,
                 label=f"SFT, STAT6 not recorded ({SITE_DISPLAY.get(site, site)}, n = {n_unt})"),
          Line2D([0], [0], marker=src_mkr[ref], mfc="none", mec="black", mew=0.5, ls="none", markersize=5,
                 label=f"SFT ({SITE_DISPLAY.get(ref, ref)}, n = {n_ref_sft})"),
          Line2D([0], [0], marker="o", mfc=BG_COLOR, mec="none", ls="none", markersize=4,
                 label=f"All other slides (● {SITE_DISPLAY.get(ref, ref)}, ■ {SITE_DISPLAY.get(site, site)})")]
    ax_l2.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.5, 0.55), ncol=2, frameon=False, title="SFT and background",
                 title_fontsize=FONT - 1, handlelength=1.0, columnspacing=1.0, handletextpad=0.4, borderaxespad=0, fontsize=FONT - 1)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.03)
    return fig


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    save(build(cfg), cfg, NAME)


if __name__ == "__main__":
    main()
