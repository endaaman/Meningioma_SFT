"""コホートから除外した EBRAINS の 1 患者の 3 枚: UMAP の上の位置と HE（paper1/v2 の本文の図。2026-12-04）。

    a    コホート全体の UMAP（補正なし）に 3 枚を番号 1〜3 で示す（色と記号は figs/umap_held_out と同じ。3 枚は UMAP の当てはめに使わず写しただけ）。
         umap_held_out の拡大の枠には補正なしでは 1 が入らないので、ここでは拡大せず全体を描く。
    b–d  3 枚それぞれの HE: 左に弱拡大（選んだパッチの位置を番号つきの四角で示す）、右に強拡大のパッチ。
         見出しは番号と診断名（figs/umap_held_out.ORDER）、EBRAINS の平均での距離の差と割り当て。
ここでは並べるだけ。弱拡大・パッチの候補・距離の差は excluded_patient_histology.py の出力（距離の差は held_out_case.py の値）。
パッチは候補（スライドのパッチ埋め込みの平均に近い順、互いに離れたもの）の順位番号 PICK で選ぶ。差し替えは PICK を書き換えるだけでよい
（候補の一覧は output_dir/excluded_patient/candidate_sheets/）。患者の番号・年齢は図に出さない。

入力: output_dir/excluded_patient/{slides.csv, candidates.csv, patches/{case}/rank{k}.png, thumbnails/{case}.png}、
      output_dir/umap/original/{coords,heldout_coords}.csv
出力: fig/{番号}_excluded_patient_histology.{png,pdf}

Usage:
    uv run python -m figs.excluded_patient_histology
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from PIL import Image

from figs import label
from figs.common import CONDITION_TITLES, FONT, config, out_root, panel_case, save
from figs.misassigned_cases import MARGIN_PATCHES, PATCH_BAR_UM, THUMB_BAR_MM, _bar
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figs.common import SITE_DISPLAY, src_markers
from figs.umap_held_out import HIGHLIGHT, MEN_COLOR, ORDER, _colors, _held, _scatter
from figs.umap_held_out import load as load_umap

NAME = "excluded_patient_histology"
PICK_DEFAULT = [1, 2, 3]                 # 各段で使う候補の順位（左から）
PICK: dict[int, list[int]] = {}          # 段ごとの差し替え（番号 1〜3 → 順位）
LABEL_OFFSET = {1: (16, 14), 2: (30, -9), 3: (27, 19)}   # a の番号の位置（points）。2 と 3 はほぼ重なるので反対側に逃がす
EXPECTED = {1: ("SFT", 0.89), 2: ("Meningioma", -2.10), 3: ("Meningioma", -1.89)}   # 既存の値との照合（held_out_case.py、補正なし、EBRAINS の平均）


def _title(r: pd.Series) -> str:
    side = "SFT side" if r.assigned == "SFT" else "meningioma side"
    diff = f"{r.margin:+.2f}".replace("-", "−")
    return f"{int(r.order)}  {r.label} — distance difference {diff} ({side})"


def _umap(ax: plt.Axes, cfg: dict) -> list:
    """a: コホート全体の UMAP（補正なし）と 3 枚。凡例のハンドルを返す。"""
    ref = cfg["reference"]
    coords, held = load_umap(cfg)
    c, h = coords["original"], held["original"]
    color = _colors(c, cfg)
    src_mkr = src_markers(cfg, sorted(c["source"].unique()))
    _scatter(ax, c, color, src_mkr, s=7, alpha=0.9)
    _held(ax, h, src_mkr[ref], s=55, lw=1.1)
    for i, (case_id, _) in enumerate(ORDER, start=1):
        r = h[h["case_id"] == case_id].iloc[0]
        ax.annotate(str(i), (r["umap1"], r["umap2"]), xytext=LABEL_OFFSET[i], textcoords="offset points", ha="center", va="center",
                    fontsize=FONT, fontweight="bold", zorder=12, bbox=dict(boxstyle="circle,pad=0.22", fc="white", ec="black", lw=0.7),
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.6, shrinkA=0, shrinkB=4))
    mx = 0.06 * (c["umap1"].max() - c["umap1"].min())
    my = 0.06 * (c["umap2"].max() - c["umap2"].min())
    ax.set_xlim(c["umap1"].min() - mx, c["umap1"].max() + mx)
    ax.set_ylim(c["umap2"].min() - my, c["umap2"].max() + my)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP1", fontsize=FONT - 1); ax.set_ylabel("UMAP2", fontsize=FONT - 1)
    handles = [Patch(facecolor=color[next(s for s in color if "sft" in s.lower())], label="SFT")]
    handles += [Patch(facecolor=color[sub], label=sub) for sub in HIGHLIGHT]
    handles += [Patch(facecolor=MEN_COLOR, label="Other meningioma")]
    handles += [Line2D([0], [0], marker=m, color="#666666", ls="none", markersize=5, label=SITE_DISPLAY.get(t, t)) for t, m in src_mkr.items()]
    handles += [Line2D([0], [0], marker=src_mkr[ref], mfc="white", mec="black", mew=1.0, ls="none", markersize=7,
                       label="Slides 1–3 of the excluded EBRAINS patient")]
    return handles


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    root = out_root(cfg) / "excluded_patient"
    slides = pd.read_csv(root / "slides.csv").sort_values("order")
    cand = pd.read_csv(root / "candidates.csv").set_index(["case_id", "rank"])
    assert [(r.case_id, r.label) for r in slides.itertuples()] == ORDER
    for r in slides.itertuples():
        assert (r.assigned, round(r.margin, 2)) == EXPECTED[r.order], (r.order, r.assigned, r.margin)

    n_patch = len(PICK_DEFAULT)
    patch_in, thumb_in, title_in = 1.5, 2.3, 0.26   # inch
    umap_in, gap_in = 2.75, 0.08
    width = thumb_in + patch_in * n_patch + 0.25
    row_in = patch_in + title_in
    height = umap_in + gap_in + row_in * len(slides) + 0.1
    fig = plt.figure(figsize=(width, height))

    # a: UMAP の拡大（補正なし）と凡例
    top, bottom = 1 - 0.28 / height, 1 - (0.28 + umap_in - 0.5) / height
    ax_a = fig.add_axes([0.045, bottom, 0.5, top - bottom])
    handles = _umap(ax_a, cfg)
    ax_a.set_title(f"All slides, {CONDITION_TITLES['original'].lower()}", fontsize=FONT)   # 投稿用（英語版）は "no harmonization"
    fig.text(0.0, top + 0.02 / height, panel_case("a"), fontsize=FONT + 3, fontweight="bold", va="bottom")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.58, top), ncol=1, frameon=False, handlelength=1.0,
               handleheight=0.9, handletextpad=0.5, labelspacing=0.55, borderaxespad=0, fontsize=FONT - 0.5)

    # b–d: HE
    y_top = 1 - (umap_in + gap_in + title_in) / height
    gs = GridSpec(len(slides), n_patch + 1, figure=fig, left=0.035, right=0.995, top=y_top, bottom=0.005,
                  width_ratios=[thumb_in] + [patch_in] * n_patch, wspace=0.03, hspace=title_in / patch_in)
    for i, r in enumerate(slides.itertuples()):
        picks = [cand.loc[(r.case_id, k)] for k in PICK.get(r.order, PICK_DEFAULT)]
        ps = r.patch_size * r.coord_downsample   # パッチの辺（level 0 の画素）。座標 x, y も level_used の画素なので同じ倍率を掛ける
        # 弱拡大: サムネイルのうち白でない範囲に切り出す（misassigned_cases の図と同じ）
        thumb = np.asarray(Image.open(root / "thumbnails" / f"{r.case_id}.png").convert("RGB"))
        nonwhite = (thumb.max(axis=2).astype(int) - thumb.min(axis=2).astype(int)) > 25
        ys, xs = np.where(nonwhite)
        m = MARGIN_PATCHES * ps * r.thumb_scale
        x0, x1 = max(0, np.percentile(xs, 0.5) - m), min(thumb.shape[1], np.percentile(xs, 99.5) + m)
        y0, y1 = max(0, np.percentile(ys, 0.5) - m), min(thumb.shape[0], np.percentile(ys, 99.5) + m)
        side = ps * r.thumb_scale
        bx = [p.x * r.coord_downsample * r.thumb_scale for p in picks]
        by = [p.y * r.coord_downsample * r.thumb_scale for p in picks]
        x0, x1 = max(0, min(x0, min(bx) - 2 * side)), min(thumb.shape[1], max(x1, max(bx) + 3 * side))   # 選んだパッチの四角と番号が切れないように
        y0, y1 = max(0, min(y0, min(by) - 5 * side)), min(thumb.shape[0], max(y1, max(by) + 3 * side))
        ax = fig.add_subplot(gs[i, 0])
        ax.imshow(thumb)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        ax.set_aspect("equal", adjustable="box"); ax.set_anchor("C")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
        side = ps * r.thumb_scale
        for k, p in enumerate(picks, 1):
            px, py = p.x * r.coord_downsample * r.thumb_scale, p.y * r.coord_downsample * r.thumb_scale
            ax.add_patch(plt.Rectangle((px - side, py - side), side * 3, side * 3, fill=False, ec="black", lw=0.9))
            below = py - 6 * side < y0   # 上の端に近いパッチは番号を四角の下に置く（見出しに掛からないように）
            ax.annotate(str(k), (px + side / 2, py + 2 * side if below else py - side), xytext=(0, -1.5 if below else 1.5),
                        textcoords="offset points", ha="center", va="top" if below else "bottom",
                        fontsize=FONT - 1, fontweight="bold", color="black",
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
        bar = THUMB_BAR_MM * 1000 / r.wsi_mpp * r.thumb_scale
        _bar(ax, x0 + (x1 - x0) * 0.04, y1 - (y1 - y0) * 0.06, bar, f"{THUMB_BAR_MM} mm", (y1 - y0) * 0.02, "black")
        pos = ax.get_subplotspec().get_position(fig)
        fig.text(0.0, pos.y1 + 0.04 / height, panel_case("bcd"[i]), fontsize=FONT + 3, fontweight="bold", va="bottom")
        fig.text(0.035, pos.y1 + 0.05 / height, _title(pd.Series(r._asdict())), fontsize=FONT, va="bottom")

        for j, p in enumerate(picks):
            img = np.asarray(Image.open(root / "patches" / r.case_id / f"rank{int(p.name[1])}.png").convert("RGB"))
            axp = fig.add_subplot(gs[i, j + 1])
            axp.imshow(img)
            axp.set_xticks([]); axp.set_yticks([])
            for s in axp.spines.values():
                s.set_linewidth(0.4)
            axp.text(0.04, 0.96, str(j + 1), transform=axp.transAxes, ha="left", va="top", fontsize=FONT - 1, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
            if j == 0:
                n = img.shape[0]
                _bar(axp, n * 0.06, n * 0.93, PATCH_BAR_UM / r.patch_mpp, f"{PATCH_BAR_UM} µm", n * 0.03, "white")
    save(fig, cfg, NAME)


if __name__ == "__main__":
    main()
