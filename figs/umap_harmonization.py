"""施設差と補正: UMAP（補正なし / Macenko / GAN / ComBat / 平行移動）と、補正法の比較（施設差の除去と構造の保存）。

条件は CONDITIONS_FIG3 の 5 条件（本文の 4 条件 ＋ 色正規化 Macenko）。並びは 補正なし → 画像レベル（Macenko → GAN）
→ 埋め込みレベル（ComBat → 平行移動）で、x 軸の下に none / image / embedding の括りを置く（ken 決定 2026-10-20）。

入力:
    output_dir/umap/{variant}/coords.csv          （umap_plot.py）
    output_dir/method_compare/summary.csv         （method_compare.py: 施設指標・隣接ペア・形の指標・施設平均の距離）
    output_dir/harmonization/site_null.csv        （harmonization.py: 施設指標の chance level。補正なし条件の within_subtype 帰無の平均を使う）
出力: fig/{fig n}_umap_harmonization.{png,pdf}（番号は figs/__init__.py）

パネル:
    a–e  UMAP（パラメータ共通）
    f    施設差をどれだけ落としたか: 施設平均どうしの距離 / ASW 施設（chance の破線 = 補正なし条件の within-subtype 置換帰無の平均）/ iLISI（同）/ 隣接ペア
    g    病変の構造を壊していないか（補正しすぎ）: patho2 内 SFT−髄膜腫 距離（EBRAINS の値の破線）/ ASW 組織型 /
         cLISI 組織型 / 組織型間距離の施設差（%）

Usage:
    uv run python -m figs.umap_harmonization
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figs import SUBMISSION, V3_LAYOUT, label
from figs.common import (CONDITION_COLORS, CONDITION_LABELS_SHORT, CONDITION_TITLES, FONT, config, fsize, out_root, panel,
                         save, src_markers, tick_labelsize, wording)
from utils.display import CONDITIONS_FIG3, SITE_LABELS, ordered_subtypes, shorten, subtype_color_map

NAME = "umap_harmonization"
VARIANTS = CONDITIONS_FIG3
TITLES = CONDITION_TITLES
# x 軸の下の括り（VARIANTS の添字）。投稿用（英語版、2026-12-18）は補正なしの目盛りが "No harmonization" なので、none の括りは置かない
TIERS = [("image", [1, 2]), ("embedding", [3, 4])] if SUBMISSION else [("none", [0]), ("image", [1, 2]), ("embedding", [3, 4])]
NULL_KIND = "within_subtype"  # chance level の基準（サブタイプ内で施設ラベルを並べ替え）
NULL_STATE = "original"       # chance level は補正なし条件の帰無平均（本文・Table S3・Fig S4 と同じ基準。条件平均は使わない）
# paper1/v3（2026-12-04、Supplementary の整理）: 補正なし・ComBat・平行移動の UMAP は本文の図（subtype_dendrograms の a–c）にあるので、
# ここの UMAP は画像に掛ける補正の 2 枚（Macenko 法、GAN）だけにする。隣り合う組は本文・表と同じ髄膜腫の 12 群で数える
# （robustness_checks の dendrogram_sensitivity.csv の全群の行。method_compare の値は SFT を含む 13 群）。ほかの版の出力は変えない。
V3 = V3_LAYOUT
# 目盛り・条件名・括り・棒の上の値の文字（投稿用（英語版）は仕上がりの幅 178 mm で 6 pt 以上に）。値を大きくしても隣の棒の値と
# 触れない（d の 10.29 と 10.53 など）よう、投稿用は棒グラフの間（BAR_WSPACE）を詰めて棒の間隔を広げる
SMALL = fsize(FONT - 3, 5.6)
BAR_WSPACE = fsize(0.55, 0.4)
UMAP_VARIANTS = ["macenko", "gan"] if V3 else list(VARIANTS)


def _draw_umap(ax: plt.Axes, coords: pd.DataFrame, sub_map: dict, src_mkr: dict) -> None:
    for src, mkr in src_mkr.items():
        for sub, color in sub_map.items():
            m = (coords["source"] == src) & (coords["subtype"] == sub)
            if m.any():
                ax.scatter(coords.loc[m, "umap1"], coords.loc[m, "umap2"], c=[color], marker=mkr,
                           s=5, alpha=0.75, linewidths=0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP1", fontsize=FONT - 1); ax.set_ylabel("UMAP2", fontsize=FONT - 1)
    ax.spines[["top", "right"]].set_visible(False)


def _bar(ax: plt.Axes, s: pd.DataFrame, key: str, title: str, fmt: str, ref: float | None = None,
         ref_label: str = "", zero_line: bool = False, scale: float = 1.0, arrow: str = "",
         ymin: float | None = None, xlabels: bool = True) -> None:
    """条件ごとの棒（値を棒の上に）。ref は基準の破線（chance / EBRAINS の値）、ymin で y 軸の下端を切る。"""
    vals = s.loc[VARIANTS, key].to_numpy(dtype=float) * scale
    x = np.arange(len(VARIANTS))
    base = 0.0 if ymin is None else ymin
    ax.bar(x, vals - base, bottom=base, color=[CONDITION_COLORS[c] for c in VARIANTS], width=0.7, edgecolor="none")
    lo, hi = min(base, vals.min()), max(base, vals.max())
    sub = ""
    if ref is not None:
        ax.axhline(ref, color="#555555", lw=0.8, ls="--")
        lo, hi = min(lo, ref), max(hi, ref)
        sub = f"\n(dashed: {ref_label})"
    if zero_line:
        ax.axhline(0, color="#999999", lw=0.6)
    span = (hi - lo) or 1.0
    texts = []
    for xi, v in zip(x, vals):
        up = v >= base
        texts.append(ax.text(xi, v + (0.03 * span if up else -0.03 * span), fmt.format(v), ha="center",
                             va="bottom" if up else "top", fontsize=SMALL))
    ax.set_ylim(lo - 0.12 * span if lo < base else lo, hi + 0.24 * span)
    ax.set_xlim(-0.6, len(VARIANTS) - 0.4)
    if SUBMISSION:
        _unclash(ax, [t for t, v in zip(texts, vals) if v >= base])
    ax.set_xticks(x)
    if xlabels:
        # 投稿用（英語版）は縦書き（"No harmonization" を 35° で斜めにすると隣の図の括りの文字に掛かる）
        ax.set_xticklabels([CONDITION_LABELS_SHORT[c] for c in VARIANTS], fontsize=SMALL,
                           **(dict(rotation=90, ha="center", va="top") if SUBMISSION else
                              dict(rotation=35, ha="right", rotation_mode="anchor")))
    else:
        ax.set_xticklabels([])
    ax.set_title(title + (f" {arrow}" if arrow else "") + sub, fontsize=FONT - 1)
    tick_labelsize(ax, "y", FONT - 3, SMALL)
    ax.spines[["top", "right"]].set_visible(False)


def _unclash(ax: plt.Axes, texts: list) -> None:
    """投稿用（英語版）: 隣り合う棒の上の値（左から順）が触れるとき、2 つを左右に半分ずつ離す（値を大きくしたので、高さの近い隣どうし、
    d の 10.29 と 10.53 などが触れる。上下にずらすと基準の破線に掛かる）。軸の範囲と位置が決まってから呼ぶ。"""
    r = ax.figure.canvas.get_renderer()
    pad = ax.figure.dpi / 72   # 1 pt
    to_data = ax.transData.inverted()
    for _ in range(len(texts)):
        moved = False
        for a, b in zip(texts, texts[1:]):
            ea, eb = a.get_window_extent(r), b.get_window_extent(r)
            if ea.x1 + pad <= eb.x0 or ea.y1 + pad <= eb.y0 or eb.y1 + pad <= ea.y0:
                continue
            half = (ea.x1 + pad - eb.x0) / 2
            for t, sign in ((a, -1), (b, 1)):
                xd, yd = ax.transData.transform(t.get_position())
                t.set_x(to_data.transform((xd + sign * half, yd))[0])
            moved = True
        if not moved:
            return


def _tiers(ax: plt.Axes, y: float = -0.42) -> None:
    """x 軸の下に none / image / embedding の括りを描く。投稿用（英語版）は縦書きの条件名のすぐ下に（括る条件名の下端から 2 pt）。"""
    if SUBMISSION:
        ax.figure.canvas.draw()
        r = ax.figure.canvas.get_renderer()
        labels = ax.get_xticklabels()
        y_disp = min(labels[i].get_window_extent(r).y0 for _, idx in TIERS for i in idx) - 2 * ax.figure.dpi / 72
        y = ax.transAxes.inverted().transform((0, y_disp))[1]
    for name, idx in TIERS:
        x0, x1 = idx[0] - 0.35, idx[-1] + 0.35
        ax.plot([x0, x1], [y, y], color="#333333", lw=0.7, transform=ax.get_xaxis_transform(), clip_on=False)
        ax.text((x0 + x1) / 2, y - 0.05, name, ha="center", va="top", fontsize=SMALL,
                transform=ax.get_xaxis_transform(), clip_on=False)


def build(cfg: dict) -> plt.Figure:
    root = out_root(cfg)
    coords = {v: pd.read_csv(root / "umap" / cfg["variants"].get(v, v) / "coords.csv", dtype={"case_id": str})
              for v in VARIANTS}
    s = pd.read_csv(root / "method_compare" / "summary.csv").set_index("variant")
    null = pd.read_csv(root / "harmonization" / "site_null.csv")
    null = null[(null["null"] == NULL_KIND) & (null["state"] == NULL_STATE)].set_index("metric")["null_mean"]
    ref, other = cfg["reference"], next(k for k in cfg["embedding"] if k != cfg["reference"])
    n_sub = int(s["n_subtypes"].iloc[0])
    d_ref = float(s[f"sft_men_dist_{ref}"].iloc[0])
    subs = ordered_subtypes(set(coords["original"]["subtype"]), cfg)
    sub_map = subtype_color_map(subs, cfg)
    src_mkr = src_markers(cfg, sorted(coords["original"]["source"].unique()))

    n_adj = n_sub
    if V3:
        ds = pd.read_csv(root / "robustness_checks" / "dendrogram_sensitivity.csv")
        ds = ds[ds["set"] == "all groups in both cohorts"].set_index("condition")
        assert (s.loc[VARIANTS, "adjacent_pairs"].astype(int) == ds.loc[VARIANTS, "adjacent_pairs_meningioma"].astype(int) + 1).all(), \
            "隣り合う組: 13 群の数が 12 群の数 + 1 でない（SFT の組が隣り合っていない条件がある）"
        s = s.copy()
        s.loc[VARIANTS, "adjacent_pairs"] = ds.loc[VARIANTS, "adjacent_pairs_meningioma"].astype(float)
        n_adj = int(ds["n_meningioma_groups"].iloc[0])
    letters = iter("abcdefg")

    fig = plt.figure(figsize=(7.2, 6.7))
    gs = GridSpec(4, 1, figure=fig, height_ratios=[1.1, 0.16, 0.95, 1.0], hspace=0.62)
    if V3:   # UMAP 2 枚を中央に寄せる（左右に余白の列）
        top = gs[0].subgridspec(1, 4, width_ratios=[0.6, 1, 1, 0.6], wspace=0.25)
        slots = [top[0, 1], top[0, 2]]
    else:
        top = gs[0].subgridspec(1, len(VARIANTS), wspace=0.12)
        slots = [top[0, i] for i in range(len(VARIANTS))]
    for i, v in enumerate(UMAP_VARIANTS):
        ax = fig.add_subplot(slots[i])
        _draw_umap(ax, coords[v], sub_map, src_mkr)
        ax.set_title(TITLES[v], fontsize=FONT)
        if i:
            ax.set_ylabel("")
        panel(ax, next(letters), x=-0.04)

    # 凡例は UMAP の下に横並び（a–e 共通）
    ax_leg = fig.add_subplot(gs[1]); ax_leg.axis("off")
    handles = [Patch(facecolor=sub_map[t], label=shorten(t, cfg)) for t in subs]
    handles += [Line2D([0], [0], marker=m, color="#666666", ls="none", markersize=5, label=SITE_LABELS.get(t, t))
                for t, m in src_mkr.items()]
    ax_leg.legend(handles=handles, loc="center", ncol=10, frameon=False, handlelength=1.0,
                  handleheight=0.9, columnspacing=0.9, handletextpad=0.4, borderaxespad=0, fontsize=FONT - 1)

    # f: 施設差をどれだけ落としたか。投稿用（英語版、2026-12-18）は本文の語（cohort、distance）に揃える
    site = wording("site", "cohort")
    row_f = gs[2].subgridspec(1, 4, wspace=BAR_WSPACE)
    axf = [fig.add_subplot(row_f[0, i]) for i in range(4)]
    _bar(axf[0], s, "site_shift_norm", f"Distance between\n{site} means", "{:.2f}", arrow="↓", xlabels=False)
    _bar(axf[1], s, "asw_batch", f"ASW ({site})", "{:.3f}", ref=float(null["asw_batch"]), ref_label="chance", arrow="↓",
         xlabels=False)
    _bar(axf[2], s, "ilisi", f"iLISI ({site})", "{:.2f}", ref=float(null["ilisi"]), ref_label="chance", arrow="↑",
         xlabels=False)
    _bar(axf[3], s, "adjacent_pairs", f"Adjacent same-subtype\npairs (/{n_adj})", "{:.0f}", arrow="↑", xlabels=False)
    panel(axf[0], next(letters) if V3 else "f", x=-0.42, y=1.22)

    # g: 病変の構造を壊していないか（補正しすぎ）
    row_g = gs[3].subgridspec(1, 4, wspace=BAR_WSPACE)
    axg = [fig.add_subplot(row_g[0, i]) for i in range(4)]
    _bar(axg[0], s, f"sft_men_dist_{other}", f"SFT–meningioma {wording('dist.', 'distance')} ({SITE_LABELS.get(other, other)})", "{:.2f}",
         ref=d_ref, ref_label=f"{ref.upper()} value", ymin=8.0)
    _bar(axg[1], s, "asw_bio", "ASW (subtype)", "{:+.3f}", zero_line=True, arrow="↑")
    _bar(axg[2], s, "clisi", "cLISI (subtype)", "{:.2f}", arrow="↓")
    _bar(axg[3], s, "subtype_dist_mismatch", f"{wording('Site', 'Cohort')} mismatch of\nsubtype distances (%)", "{:.1f}", scale=100,
         arrow="↓")
    panel(axg[0], next(letters) if V3 else "g", x=-0.42, y=1.22)
    for ax in axg:
        _tiers(ax)
    return fig


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    save(build(cfg), cfg, NAME)


if __name__ == "__main__":
    main()
