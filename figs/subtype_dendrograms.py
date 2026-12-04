"""サブタイプの構造（paper1/v3 の本文の図。2026-12-04）: 施設 × サブタイプの平均ベクトルの樹形図を 3 段で。

    a 補正なし / b 平行移動 / c ComBat

ken の決定（2026-12-04）: 補正は深く追わず、「平行移動と ComBat でこれくらい対応する」を本文の樹形図で見せる。画像に掛ける補正
（Macenko 法、GAN）の数は本文の 1 文と Supplementary の表（dendrogram_sensitivity）に置き、樹形図には載せない。UMAP は Supplementary の
umap_harmonization（5 条件）だけにする。paper1/v2 の本文の図（subtype_alignment: UMAP 2 枚 ＋ 樹形図 2 段）と、Supplementary の
4 段の樹形図（subtype_structure）を、v3 ではこの 1 枚に置き換えた。

描画は figs/subtype_structure と同じ（dendrogram.draw_dendrogram。葉の並びで同じサブタイプの 2 施設が隣り合ったら点線の四角。
縦軸の上限は 3 段で共通）。各段の見出しの数は髄膜腫の 12 サブタイプのうち隣り合った数（本文と同じ数え方。SFT の組は図にはあるが
数に入れない）。robustness_checks.py の出力（dendrogram_sensitivity.csv の全群の行）と、図の四角の数から SFT の組を引いた数が一致する
ことを確かめる。凡例は樹形図に出る群だけ（片方のコホートにしか無いサブタイプは樹形図に出ない）。

入力: output_dir/dendrogram/{variant}/euc_mean_raw*.{csv,npz}、output_dir/robustness_checks/dendrogram_sensitivity.csv
出力: fig/{fig n}_subtype_dendrograms.{png,pdf}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.subtype_dendrograms
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import dendrogram
from figs import label, stem
from figs.common import config, fig_dir, out_root, src_markers
from figs.subtype_structure import (AX_B, AX_L, AX_R, FRAME_PAD, LEGEND_H, MARKER_SIZE, ROW_H, ROW_W, TREE_SCALE, _row_geometry,
                                    check_frames, load, marker_specs, save_tree_figure)
from utils.display import SITE_LABELS, ordered_subtypes, shorten, subtype_color_map

NAME = "subtype_dendrograms"
VARIANTS = ["original", "centroid", "combat"]
TITLES = {"original": "Uncorrected", "centroid": "Translation", "combat": "ComBat"}   # umap_harmonization と同じ表記
ALL_GROUPS = "all groups in both cohorts"
FS = 22               # 見出しの文字（subtype_structure と同じ）


def build(cfg: dict) -> plt.Figure:
    sens = pd.read_csv(out_root(cfg) / "robustness_checks" / "dendrogram_sensitivity.csv")
    sens = sens[sens["set"] == ALL_GROUPS].set_index("condition")
    row_h, ah, band_frac, bottom_frac = _row_geometry(TREE_SCALE)
    fig_h = len(VARIANTS) * row_h + LEGEND_H
    fig = plt.figure(figsize=(ROW_W, fig_h))
    data = {v: load(cfg, v) for v in VARIANTS}
    ymax = max(dendrogram.dendrogram_height(mat) for _, mat in data.values()) * 1.05
    for i, v in enumerate(VARIANTS):
        groups, mat = data[v]
        row_bottom = fig_h - (i + 1) * row_h
        ax = fig.add_axes([AX_L, (row_bottom + AX_B * ROW_H) / fig_h, AX_R - AX_L, ah / fig_h])
        npairs = dendrogram.draw_dendrogram(ax, mat, False, marker_specs(groups, cfg), ymax=ymax, marker_size=MARKER_SIZE,
                                            frame_pad=FRAME_PAD, band_frac=band_frac, bottom_frac=bottom_frac)
        check_frames(ax)
        ax.set_ylabel("Merge height\n(normalized distance)", fontsize=FS - 6, labelpad=10)
        n_men, k_men = int(sens.loc[v, "n_meningioma_groups"]), int(sens.loc[v, "adjacent_pairs_meningioma"])
        assert npairs == int(sens.loc[v, "adjacent_pairs"]) and npairs - k_men in (0, 1), (v, npairs, k_men)
        ax.set_title(f"{TITLES[v]}   meningioma subtypes adjacent across cohorts: {k_men}/{n_men}", fontsize=FS, loc="left", pad=8)
        ax.text(-0.06, 1.08, "abc"[i], transform=ax.transAxes, fontsize=30, fontweight="bold", va="bottom")

    # 凡例（樹形図に出る群だけ）
    groups, _ = data[VARIANTS[0]]
    subs = ordered_subtypes(set(groups["subtype"]), cfg)
    sub_map = subtype_color_map(subs, cfg)
    specs = marker_specs(groups, cfg)
    assert all(specs[lab]["color"] == sub_map[s] for lab, s in zip(groups["label"], groups["subtype"]))   # 凡例の色 = 葉の色
    ax_l = fig.add_axes([AX_L, 0.0, AX_R - AX_L, LEGEND_H / fig_h]); ax_l.axis("off")
    h = [Patch(color=sub_map[s], label=shorten(s, cfg)) for s in subs]
    h += [Line2D([0], [0], marker=m, color="#555555", ls="none", markersize=18, label=SITE_LABELS.get(t, t))
          for t, m in src_markers(cfg, sorted(groups["source"].unique())).items()]
    h.append(Rectangle((0, 0), 1, 1, fill=False, linestyle="--", edgecolor="#555555", linewidth=2.0,
                       label="same subtype, both cohorts adjacent"))
    ax_l.legend(handles=h, loc="center", ncol=9, frameon=False, fontsize=18, handlelength=1.6, handletextpad=0.5, columnspacing=1.4)
    return fig


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    fig_dir(cfg).mkdir(parents=True, exist_ok=True)
    save_tree_figure(build(cfg), fig_dir(cfg) / stem(NAME))


if __name__ == "__main__":
    main()
