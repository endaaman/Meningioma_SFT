"""サブタイプの構造（paper1/v2 の本文の図。2026-12-04）: 補正なしと平行移動の 2 条件で、UMAP と樹形図を 1 枚に。

    a–b  スライド埋め込みの UMAP（a 補正なし / b 平行移動）。サブタイプの色、施設の記号。描画は figs/umap_harmonization._draw_umap。
    c–d  施設 × サブタイプの平均ベクトルの樹形図（c 補正なし / d 平行移動）。描画は figs/subtype_structure と同じ
         （dendrogram.draw_dendrogram、葉の並びで同じサブタイプの 2 施設が隣り合ったら点線の四角）。
4 条件（補正なし / GAN / ComBat / 平行移動）の樹形図は Supplementary の subtype_structure、5 条件の UMAP と指標は umap_harmonization。
各段の見出しの数は髄膜腫の 12 サブタイプのうち隣り合った数（本文と同じ数え方。SFT の組は図にはあるが数に入れない）。
robustness_checks.py の出力（dendrogram_sensitivity.csv の全群の行）を読み、図の四角の数から SFT の組を引いた数と一致することを確かめる。

図の大きさは subtype_structure と同じ（樹形図の 1 段 = 幅 24 in の元の単体 png の比率）。UMAP の文字と点はその大きさに合わせる。

入力: output_dir/umap/{original,centroid}/coords.csv、output_dir/dendrogram/{variant}/euc_mean_raw*.{csv,npz}、
      output_dir/robustness_checks/dendrogram_sensitivity.csv
出力: fig/{fig n}_subtype_alignment.{png,pdf}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.subtype_alignment
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import dendrogram
from figs import label, stem
from figs.common import config, fig_dir, out_root, src_markers
from figs.subtype_structure import (AX_B, AX_L, AX_R, FRAME_PAD, MARKER_SIZE, ROW_H, ROW_W, TREE_SCALE, _row_geometry,
                                    check_frames, load, marker_specs, save_tree_figure)
from utils.display import SITE_LABELS, ordered_subtypes, shorten, subtype_color_map

NAME = "subtype_alignment"
VARIANTS = ["original", "centroid"]
TITLES = {"original": "Uncorrected", "centroid": "Translation"}   # umap_harmonization と同じ表記
UMAP_H = 8.6          # in。UMAP の段の高さ（見出しと軸の題を含む）
LEGEND_H = 2.0        # in
ALL_GROUPS = "all groups in both cohorts"
FS = 22               # 見出しの文字（subtype_structure と同じ）


def _umap(ax: plt.Axes, coords: pd.DataFrame, sub_map: dict, src_mkr: dict) -> None:
    for src, mkr in src_mkr.items():
        for sub, color in sub_map.items():
            m = (coords["source"] == src) & (coords["subtype"] == sub)
            if m.any():
                ax.scatter(coords.loc[m, "umap1"], coords.loc[m, "umap2"], c=[color], marker=mkr, s=42, alpha=0.75, linewidths=0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP1", fontsize=FS - 4); ax.set_ylabel("UMAP2", fontsize=FS - 4)
    for sp in ax.spines.values():
        sp.set_linewidth(1.4)
    ax.spines[["top", "right"]].set_visible(False)


def build(cfg: dict) -> plt.Figure:
    root = out_root(cfg)
    coords = {v: pd.read_csv(root / "umap" / cfg["variants"].get(v, v) / "coords.csv", dtype={"case_id": str}) for v in VARIANTS}
    subs = ordered_subtypes(set(coords["original"]["subtype"]), cfg)
    sub_map = subtype_color_map(subs, cfg)
    src_mkr = src_markers(cfg, sorted(coords["original"]["source"].unique()))
    sens = pd.read_csv(root / "robustness_checks" / "dendrogram_sensitivity.csv")
    sens = sens[sens["set"] == ALL_GROUPS].set_index("condition")

    row_h, ah, band_frac, bottom_frac = _row_geometry(TREE_SCALE)
    fig_h = UMAP_H + len(VARIANTS) * row_h + LEGEND_H
    fig = plt.figure(figsize=(ROW_W, fig_h))

    # a–b: UMAP（樹形図の軸の左端・右端に合わせて 2 枚）
    gap = 0.07
    w = (AX_R - AX_L - gap) / 2
    for i, v in enumerate(VARIANTS):
        ax = fig.add_axes([AX_L + i * (w + gap), (fig_h - UMAP_H + 1.0) / fig_h, w, (UMAP_H - 2.2) / fig_h])
        _umap(ax, coords[v], sub_map, src_mkr)
        ax.set_title(TITLES[v], fontsize=FS, loc="left", pad=8)
        ax.text(-0.115 if i == 0 else -0.06, 1.05, "ab"[i], transform=ax.transAxes, fontsize=30, fontweight="bold", va="bottom")

    # c–d: 樹形図（subtype_structure.tree_figure と同じ描き方）
    data = {v: load(cfg, v) for v in VARIANTS}
    ymax = max(dendrogram.dendrogram_height(mat) for _, mat in data.values()) * 1.05
    for i, v in enumerate(VARIANTS):
        groups, mat = data[v]
        row_bottom = fig_h - UMAP_H - (i + 1) * row_h
        ax = fig.add_axes([AX_L, (row_bottom + AX_B * ROW_H) / fig_h, AX_R - AX_L, ah / fig_h])
        npairs = dendrogram.draw_dendrogram(ax, mat, False, marker_specs(groups, cfg), ymax=ymax, marker_size=MARKER_SIZE,
                                            frame_pad=FRAME_PAD, band_frac=band_frac, bottom_frac=bottom_frac)
        check_frames(ax)
        ax.set_ylabel("Merge height\n(normalized distance)", fontsize=FS - 6, labelpad=10)
        n_men, k_men = int(sens.loc[v, "n_meningioma_groups"]), int(sens.loc[v, "adjacent_pairs_meningioma"])
        assert npairs == int(sens.loc[v, "adjacent_pairs"]) and npairs - k_men in (0, 1), (v, npairs, k_men)
        ax.set_title(f"{TITLES[v]}   meningioma subtypes adjacent across cohorts: {k_men}/{n_men}", fontsize=FS, loc="left", pad=8)
        ax.text(-0.06, 1.08, "cd"[i], transform=ax.transAxes, fontsize=30, fontweight="bold", va="bottom")

    # 凡例（a–d 共通）
    ax_l = fig.add_axes([AX_L, 0.0, AX_R - AX_L, LEGEND_H / fig_h]); ax_l.axis("off")
    h = [Patch(color=sub_map[s], label=shorten(s, cfg)) for s in subs]
    h += [Line2D([0], [0], marker=m, color="#555555", ls="none", markersize=18, label=SITE_LABELS.get(t, t)) for t, m in src_mkr.items()]
    h.append(Rectangle((0, 0), 1, 1, fill=False, linestyle="--", edgecolor="#555555", linewidth=2.0,
                       label="same subtype, both cohorts adjacent (c, d)"))
    ax_l.legend(handles=h, loc="center", ncol=10, frameon=False, fontsize=18, handlelength=1.6, handletextpad=0.5, columnspacing=1.4)
    return fig


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    fig_dir(cfg).mkdir(parents=True, exist_ok=True)
    save_tree_figure(build(cfg), fig_dir(cfg) / stem(NAME))


if __name__ == "__main__":
    main()
