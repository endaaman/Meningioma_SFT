"""サブタイプの構造（paper1/v3 の本文の図。2026-12-04）: 補正なし・平行移動・ComBat の 3 条件で、UMAP と樹形図を 1 枚に。

    a–c  スライド埋め込みの UMAP（a 補正なし / b 平行移動 / c ComBat）。サブタイプの色、施設の記号（umap_harmonization と同じ）。
         条件ごとに別々に当てはめた配置なので、条件の間で点の位置を比べる図ではない。
    d–f  施設 × サブタイプの平均ベクトルの樹形図（d 補正なし / e 平行移動 / f ComBat）。a↔d、b↔e、c↔f が同じ条件。

ken の決定（2026-12-04）: 補正は深く追わず、「平行移動と ComBat でこれくらい対応する」を本文の樹形図で見せる。同日、「補正で UMAP が
重なる図は本文に入れないの？ UMAP くらいはピックアップして本文に」で、同じ 3 条件の UMAP を上段に足した（図は 6 パネル、本文の
図表は 5 点のまま）。画像に掛ける補正（Macenko 法、GAN）の数は本文の 1 文と Supplementary の表（dendrogram_sensitivity）に置き、
5 条件の UMAP と指標は Supplementary の umap_harmonization に残す。

樹形図の描画は figs/subtype_structure と同じ（dendrogram.draw_dendrogram。葉の並びで同じサブタイプの 2 施設が隣り合ったら点線の四角。
縦軸の上限は 3 段で共通）。各段の見出しの数は髄膜腫の 12 サブタイプのうち隣り合った数（本文と同じ数え方。SFT の組は図にはあるが
数に入れない）。robustness_checks.py の出力（dendrogram_sensitivity.csv の全群の行）と、図の四角の数から SFT の組を引いた数が一致する
ことを確かめる。凡例は UMAP に出る全サブタイプ（片方のコホートにしか無いサブタイプは樹形図には出ない。図の説明に書く）。

入力: output_dir/umap/{original,centroid,combat}/coords.csv、output_dir/dendrogram/{variant}/euc_mean_raw*.{csv,npz}、
      output_dir/robustness_checks/dendrogram_sensitivity.csv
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
from figs import SUBMISSION, V4_LAYOUT, label, stem
from figs.common import CONDITION_TITLES, config, fig_dir, fsize, out_root, panel_case, save, src_markers, tick_labelsize
from figs.subtype_structure import (AX_B, AX_L, AX_R, DPI, FRAME_PAD, MARKER_SIZE, ROW_H, ROW_W, TREE_SCALE, _row_geometry,
                                    check_frames, load, marker_specs, save_tree_figure)
from utils.display import SITE_LABELS, ordered_subtypes, shorten, subtype_color_map

NAME = "subtype_dendrograms"
VARIANTS = ["original", "centroid", "combat"]
TITLES = CONDITION_TITLES   # umap_harmonization と同じ表記（投稿用（英語版）の補正なしは "No harmonization"）
ALL_GROUPS = "all groups in both cohorts"
FS = 22               # 見出しの文字（subtype_structure と同じ）
UMAP_H = 8.0          # in。UMAP の段の高さ（見出しと軸の題を含む）
LEGEND_H3 = 2.0       # in。凡例（UMAP の全サブタイプが入るので 2 行）
# 樹形図の縦軸の目盛りと題（既定は draw_dendrogram の既定と同じ 16）、UMAP の軸の題（既定 FS − 4）、凡例（既定 18）。
# 投稿用（英語版）は 18.5（仕上がりの幅 178 mm で約 1/3 に縮小して 6 pt 以上。18 では 5.97 pt）
TREE_TICK_FS = fsize(FS - 6, 18.5)
UMAP_LABEL_FS = fsize(FS - 4, 18.5)
LEGEND_FS = fsize(18, 18.5)
TREE_YLABEL = "Ward merge height"   # paper1/v4 の樹形図の縦軸（日本語版の図も図の中の語は英語）


def _umap(ax: plt.Axes, coords: pd.DataFrame, sub_map: dict, src_mkr: dict) -> None:
    """umap_harmonization._draw_umap と同じ描き方（サブタイプの色、施設の記号）。点と文字はこの図の大きさに合わせる。"""
    for src, mkr in src_mkr.items():
        for sub, color in sub_map.items():
            m = (coords["source"] == src) & (coords["subtype"] == sub)
            if m.any():
                ax.scatter(coords.loc[m, "umap1"], coords.loc[m, "umap2"], c=[color], marker=mkr, s=30, alpha=0.75, linewidths=0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP1", fontsize=UMAP_LABEL_FS); ax.set_ylabel("UMAP2", fontsize=UMAP_LABEL_FS)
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
    fig_h = UMAP_H + len(VARIANTS) * row_h + LEGEND_H3
    fig = plt.figure(figsize=(ROW_W, fig_h))

    # a–c: UMAP（樹形図の軸の左端・右端に合わせて 3 枚。条件の順は樹形図の段と同じ）
    gap = 0.045
    w = (AX_R - AX_L - 2 * gap) / 3
    for i, v in enumerate(VARIANTS):
        assert set(coords[v]["subtype"]) <= set(subs), v
        ax = fig.add_axes([AX_L + i * (w + gap), (fig_h - UMAP_H + 1.0) / fig_h, w, (UMAP_H - 2.2) / fig_h])
        _umap(ax, coords[v], sub_map, src_mkr)
        ax.set_title(TITLES[v], fontsize=FS, loc="left", pad=8)
        ax.text(-0.17 if i == 0 else -0.09, 1.05, panel_case("abc"[i]), transform=ax.transAxes, fontsize=30, fontweight="bold", va="bottom")

    # d–f: 樹形図
    data = {v: load(cfg, v) for v in VARIANTS}
    ymax = max(dendrogram.dendrogram_height(mat) for _, mat in data.values()) * 1.05
    for i, v in enumerate(VARIANTS):
        groups, mat = data[v]
        row_bottom = fig_h - UMAP_H - (i + 1) * row_h
        ax = fig.add_axes([AX_L, (row_bottom + AX_B * ROW_H) / fig_h, AX_R - AX_L, ah / fig_h])
        specs = marker_specs(groups, cfg)
        assert all(specs[lab]["color"] == sub_map[s] for lab, s in zip(groups["label"], groups["subtype"]))   # 葉の色 = 凡例・UMAP の色
        npairs = dendrogram.draw_dendrogram(ax, mat, False, specs, ymax=ymax, marker_size=MARKER_SIZE,
                                            frame_pad=FRAME_PAD, band_frac=band_frac, bottom_frac=bottom_frac)
        tick_labelsize(ax, "y", FS - 6, TREE_TICK_FS)   # 既定は draw_dendrogram の既定（16）と同じ
        check_frames(ax)
        if V4_LAYOUT:
            # 縦軸は Ward 法の結合の高さ（最大値で割った距離から作るが、結合の高さは 1 を超える）。目盛りは 0 から（0 より下は葉の印の帯）
            ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= ax.get_ylim()[1]])
            ax.set_ylabel(TREE_YLABEL, fontsize=TREE_TICK_FS, labelpad=10)
        else:
            ax.set_ylabel("Merge height\n(normalized distance)", fontsize=TREE_TICK_FS, labelpad=10)
        n_men, k_men = int(sens.loc[v, "n_meningioma_groups"]), int(sens.loc[v, "adjacent_pairs_meningioma"])
        assert npairs == int(sens.loc[v, "adjacent_pairs"]) and npairs - k_men in (0, 1), (v, npairs, k_men)
        ax.set_title(f"{TITLES[v]}   meningioma subtypes adjacent across cohorts: {k_men}/{n_men}", fontsize=FS, loc="left", pad=8)
        ax.text(-0.06, 1.08, panel_case("def"[i]), transform=ax.transAxes, fontsize=30, fontweight="bold", va="bottom")

    # 凡例（a–f 共通。UMAP に出る全サブタイプ）
    ax_l = fig.add_axes([AX_L, 0.0, AX_R - AX_L, LEGEND_H3 / fig_h]); ax_l.axis("off")
    h = [Patch(color=sub_map[s], label=shorten(s, cfg)) for s in subs]
    h += [Line2D([0], [0], marker=m, color="#555555", ls="none", markersize=18, label=SITE_LABELS.get(t, t)) for t, m in src_mkr.items()]
    h.append(Rectangle((0, 0), 1, 1, fill=False, linestyle="--", edgecolor="#555555", linewidth=2.0,
                       label=f"same subtype, both cohorts adjacent ({panel_case('d–f')})"))
    ax_l.legend(handles=h, loc="center", ncol=10, frameon=False, fontsize=LEGEND_FS, handlelength=1.6, handletextpad=0.5, columnspacing=1.4)
    return fig


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    if SUBMISSION:   # 投稿用（英語版）: figs.common.save（fig_en/ の PNG は既定と同じ 150 dpi）
        save(build(cfg), cfg, NAME, dpi=DPI)
        return
    fig_dir(cfg).mkdir(parents=True, exist_ok=True)
    save_tree_figure(build(cfg), fig_dir(cfg) / stem(NAME))


if __name__ == "__main__":
    main()
