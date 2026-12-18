"""SFT と髄膜腫の分離と STAT6 の記載（paper1/v2 の本文の図。2026-12-04 に stat6_positions と classification を置き換えた）。

    a  コホート全体の UMAP（補正なし、両コホートの全スライド）。SFT は黒、院内の STAT6 の記載がある髄膜腫はサブタイプの色、ほかは灰。
       丸 = EBRAINS、四角 = In-house（描き方は pathology_checks._stat6_umap と同じ。大きく描く）。
    b  院内の症例の距離の差 d(髄膜腫の平均) − d(SFT の平均)（EBRAINS の平均で判定、補正なし、> 0 で SFT 側）を STAT6 の状態の 4 群で。
       SFT 側に割り当てられた髄膜腫（misassigned_cases の図の行）を、その図の番号と段の記号（例 S1a。本文に sft_side_histology があればその番号、例 3a）で示す。症例番号は出さない。
    c  EBRAINS のスライドの距離の差（院内の平均で判定、補正なし）を SFT / Anaplastic / ほかの髄膜腫 の 3 群で。
ここでは計算しない。b は stat6_case.py の出力、c は nc.py の予測（binary の prob = 距離の差）を読むだけで、
群の数と SFT 側の数を既存の出力（robustness_checks.py の anaplastic.csv、misassigned_cases.py の cases.csv）と突き合わせる。

入力: output_dir/umap/original/coords.csv、output_dir/stat6/cases.csv、config の stat6.status_csv、
      output_dir/nc/binary/trained_by_{院内}/original/predictions.csv、label.{reference}.subtype、
      output_dir/robustness_checks/anaplastic.csv、output_dir/misassigned_cases/cases.csv
出力: fig/{fig n}_sft_separation.{png,pdf}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.sft_separation
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from figs import MAIN, SUBMISSION, SUPP, V4_LAYOUT, label
from figs.common import (CONDITION_TITLES, FONT, SITE_DISPLAY, config, fsize, out_root, panel, panel_case, save, src_markers,
                         tick_labelsize, wording)
from figs.misassigned_cases import rows as misassigned_rows
from figs.pathology_checks import BG_COLOR, GROUPS, OTHER_COLOR, SUBTYPES
from utils.display import shorten, subtype_color_map

NAME = "sft_separation"
CONDITION = "original"
ANAPLASTIC = "Anaplastic meningioma"
BOX_COLOR = "#444444"
SFT_COLOR = "black"
MEN_COLOR = "#8C8C8C"
STRIP_MANY = 100                 # これより多い群は点を小さく薄く
MIN_BOX = 5           # これより少ない群は箱ひげを描かない（模擬査読 2026-12-04: n = 2 の箱ひげ図）
MARK_ROLE = "sft_side_meningioma"
# b の印の記号を置く向き（群の中心から dx, dy）。misassigned_cases の図の行（role, order）ごと
LABEL_OFFSET = {(MARK_ROLE, 1): (-0.62, 0.0), (MARK_ROLE, 2): (-0.62, 1.4), (MARK_ROLE, 3): (0.3, 2.3)}
# b の群の表示名（GROUPS の並び。幅が狭いので Meningioma を 1 行に収める）
# 2026-12-04: 院内の SFT は 1 群（22 枚）。STAT6 の記載が無かった 1 枚は、同じ患者の前年の標本が核陽性（data/patho2/stat6_review.csv の same patient）
LABELS_B = {"SFT_STAT6pos": "SFT", "SFT_untested": "SFT\nSTAT6 not\nrecorded",
            "Men_STAT6tested": "Meningioma\nSTAT6\nrecorded", "Men_untested": "Meningioma\nSTAT6 not\nrecorded"}
# paper1/v4（2026-12-05、ken「stat6が施行されて陰性が確認された、でいいじゃん」）: 「記載あり / なし」は内部の区分の言い方なので、
# 施行して核陰性 / 施行していない、と書く（v3 以前の図は変えない）
MEN_TESTED_TITLE = "Meningioma with STAT6 recorded"
if V4_LAYOUT:
    # 投稿用（英語版、2026-12-18）: 本文の "STAT6 nuclear-negative meningioma(s)" に揃える
    LABELS_B = {**LABELS_B, "Men_STAT6tested": wording("Meningioma\nSTAT6\nnegative", "STAT6\nnuclear-negative\nmeningioma"),
                "Men_untested": "Meningioma\nSTAT6 not\nperformed"}
    MEN_TESTED_TITLE = wording("STAT6-negative meningioma", "STAT6 nuclear-negative meningiomas")
# 目盛り、箱ひげの群の名前、b の印の記号の文字（投稿用（英語版）は仕上がりの幅 178 mm で 6 pt 以上に）。群の名前を大きくしても
# c の "Anaplastic meningioma" と "Other meningiomas"、b の "nuclear-negative" と "STAT6 not" が触れないよう、投稿用は a を狭めて
# b と c を広げる（WIDTHS、WSPACE）。凡例は右へはみ出すと仕上がりの縮小が強くなるので、投稿用は a の色の凡例の見出しを 2 行にし、
# 右の凡例を左へ寄せる（LEGEND2_X）
TICK_FS = fsize(FONT - 2, 6.5)
GROUP_FS = fsize(FONT - 2.5, 6.4)
WIDTHS = ([0.85, 2.05], [1.03, 1.0]) if SUBMISSION else ([1.0, 1.9], [1.3, 1.0])   # (a : b と c), (b : c)
WSPACE = 0.17 if SUBMISSION else 0.2
LEGEND2_X = 0.42 if SUBMISSION else 0.52
# paper1/v4（2026-12-18）: 点は半透明をやめ、白の上に重ねたときの色で不透明に描く（EPS は透明度を持てず、投稿用の EPS で点が濃くなっていた）。
# v3 以前の図は変えない
OPAQUE = V4_LAYOUT
ALPHA_MANY, ALPHA = 0.3, 0.85    # 点の透明度（STRIP_MANY を超える群 / ほか）
# OPAQUE で STRIP_MANY を超える群は、半透明の点が重なって濃く見えていた分を見込み、白の上にこの透明度で重ねた色にする
# （2026-12-18、日本語版の PNG の点の領域の平均の濃さが前と揃う値）
ALPHA_MANY_OPAQUE = 0.44
# c の群（表示名）
GROUPS_C = ["SFT", "Anaplastic\nmeningioma", "Other\nmeningiomas"]


def _fill(color: str, alpha: float) -> tuple[str, float | None]:
    """点の色と透明度。OPAQUE では、白の上に alpha で重ねたときの色を不透明で（透明度は None）。"""
    if not OPAQUE:
        return color, alpha
    if alpha == ALPHA_MANY:
        alpha = ALPHA_MANY_OPAQUE
    return to_hex([1 - alpha * (1 - v) for v in to_rgb(color)]), None


def _umap(ax: plt.Axes, c: pd.DataFrame, site: str, ref: str, src_mkr: dict, sub_color: dict) -> None:
    for src, mkr in src_mkr.items():
        m = c["source"] == src
        ax.scatter(c.loc[m, "umap1"], c.loc[m, "umap2"], marker=mkr, s=7, c=BG_COLOR, linewidths=0, zorder=1)
    sft_ref = c[(c["source"] == ref) & c["subtype"].str.contains("sft", case=False)]
    fc, alpha = _fill("black", ALPHA)
    ax.scatter(sft_ref["umap1"], sft_ref["umap2"], marker=src_mkr[ref], s=22, c=fc, linewidths=0, alpha=alpha, zorder=2)
    mkr = src_mkr[site]
    men = c[(c["source"] == site) & (c["group_text"] == "Men_STAT6tested")]
    ax.scatter(men["umap1"], men["umap2"], marker=mkr, s=24, c=[sub_color.get(s, OTHER_COLOR) for s in men["subtype"]],
               edgecolors="black", linewidths=0.4, zorder=3)
    sft = c[(c["source"] == site) & c["group_text"].isin(["SFT_STAT6pos", "SFT_untested"])]
    ax.scatter(sft["umap1"], sft["umap2"], marker=mkr, s=22, c="black", linewidths=0, zorder=4)
    allsft = c[c["subtype"].str.contains("sft", case=False)]
    ax.annotate("SFT", (allsft["umap1"].median(), allsft["umap2"].median()), xytext=(0, -16), textcoords="offset points",
                ha="center", va="top", fontsize=FONT, fontweight="bold")
    mx = 0.06 * (c["umap1"].max() - c["umap1"].min())
    my = 0.06 * (c["umap2"].max() - c["umap2"].min())
    ax.set_xlim(c["umap1"].min() - mx, c["umap1"].max() + mx)
    ax.set_ylim(c["umap2"].min() - my, c["umap2"].max() + my)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP1", fontsize=FONT - 1); ax.set_ylabel("UMAP2", fontsize=FONT - 1)


def _boxes(ax: plt.Axes, data: list[np.ndarray], labels: list[str], colors: list[str], hide: list[np.ndarray | None] | None = None) -> None:
    """hide: 群ごとの真偽の配列。真の点は散らした点として描かない（別に白抜きの丸で示す標本を 2 回描かないため。箱と n には数える）。"""
    rng = np.random.default_rng(42)
    ax.axhline(0, color="#888888", lw=0.8, ls="--", zorder=0)
    pos = list(range(len(data)))
    boxed = [i for i, d in enumerate(data) if len(d) >= MIN_BOX]   # 例数の少ない群（n = 2）は箱を描かず点だけ
    ax.boxplot([data[i] for i in boxed], positions=boxed, widths=0.5, showfliers=False, medianprops={"color": "#111111", "lw": 1.1},
               boxprops={"color": BOX_COLOR, "lw": 0.9}, whiskerprops={"color": BOX_COLOR, "lw": 0.8},
               capprops={"color": BOX_COLOR, "lw": 0.8}, zorder=2)
    for i, (x, d, col) in enumerate(zip(pos, data, colors)):
        many = len(d) > STRIP_MANY
        few = len(d) < MIN_BOX
        xs = x + rng.uniform(-0.17, 0.17, len(d))   # 乱数は全点ぶん引く（隠す点があっても、ほかの点の位置を変えない）
        show = np.ones(len(d), bool) if hide is None or hide[i] is None else ~hide[i]
        fc, alpha = _fill(col, ALPHA_MANY if many else ALPHA)
        ax.scatter(xs[show], d[show], s=3 if many else (14 if few else 8), color=fc,
                   alpha=alpha, lw=0, zorder=3 if few else 1)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{lab}\n(n = {len(d)})" for lab, d in zip(labels, data)], fontsize=GROUP_FS)
    ax.set_xlim(-0.6, len(data) - 0.4)
    tick_labelsize(ax, "y", FONT - 2, TICK_FS)
    ax.spines[["top", "right"]].set_visible(False)


def _inhouse(cfg: dict) -> pd.DataFrame:
    """院内の症例の距離の差（EBRAINS の平均、補正なし）。"""
    d = pd.read_csv(out_root(cfg) / "stat6" / "cases.csv", dtype={"case_id": str})
    d = d[(d["centroid_site"] == cfg["reference"]) & (d["condition"] == CONDITION)]
    lab = pd.read_csv(cfg["label"][cfg["stat6"]["site"]]["subtype"], dtype={"case_id": str})   # 枚数はラベルから（2026-12-05 に 577 → 581。決め打ちにしない）
    assert set(d["case_id"]) == set(lab["case_id"]) and len(d) == len(lab), "院内: out/stat6/cases.csv がいまのコホートと合わない（stat6_case.py を流し直す）"
    assert (d[d["diagnosis"] == "SFT"]["margin"] > 0).all(), "院内: SFT はすべて SFT 側のはず"
    return d


def _ebrains(cfg: dict) -> pd.DataFrame:
    """EBRAINS のスライドの距離の差（院内の平均、補正なし）。nc.py の binary の prob が距離の差。"""
    ref, site = cfg["reference"], cfg["stat6"]["site"]
    p = pd.read_csv(out_root(cfg) / "nc" / "binary" / f"trained_by_{site}" / CONDITION / "predictions.csv", dtype={"case_id": str})
    lab = pd.read_csv(cfg["label"][ref]["subtype"], dtype={"case_id": str})
    col = next(c for c in cfg.get("subtype_cols", ["subtype"]) if c in lab.columns)
    p = p.merge(lab[["case_id", col]].rename(columns={col: "subtype"}), on="case_id", validate="one_to_one")
    assert ((p["prob"] > 0) == (p["pred"] == 1)).all(), "prob の符号と割り当てが合わない（prob は距離の差のはず）"
    p["group"] = np.where(p["true"] == 1, GROUPS_C[0], np.where(p["subtype"] == ANAPLASTIC, GROUPS_C[1], GROUPS_C[2]))
    # 既存の出力（robustness_checks.py）との突き合わせ
    a = pd.read_csv(out_root(cfg) / "robustness_checks" / "anaplastic.csv")
    a = a[(a["train"] == site) & (a["test"] == ref) & (a["condition"] == CONDITION)].iloc[0]
    an, ot = p[p["group"] == GROUPS_C[1]]["prob"], p[p["group"] == GROUPS_C[2]]["prob"]
    assert (len(an), int((an > 0).sum()), len(ot), int((ot > 0).sum())) == (
        int(a["n_anaplastic"]), int(a["anaplastic_sft_side"]), int(a["n_other"]), int(a["other_sft_side"])), "anaplastic.csv と数が合わない"
    assert np.isclose(an.median(), a["median_margin_anaplastic"], atol=1e-6) and np.isclose(ot.median(), a["median_margin_other"], atol=1e-6)
    assert (p[p["true"] == 1]["prob"] > 0).all(), "EBRAINS: SFT はすべて SFT 側のはず"
    return p


def _mark(ax: plt.Axes, cfg: dict, inhouse: pd.DataFrame, groups: list[str]) -> str | None:
    """b に、misassigned_cases の図の SFT 側の髄膜腫を、その図の番号と段の記号で示す。図の呼び名を返す。"""
    path = out_root(cfg) / "misassigned_cases" / "cases.csv"
    if "misassigned_cases" not in MAIN + SUPP or not path.exists():
        return None
    mis = pd.read_csv(path, dtype={"case_id": str})
    marked = [(role, order, "abcdefgh"[i]) for i, (role, order) in enumerate(misassigned_rows(mis)) if role == MARK_ROLE]
    mis = mis.set_index(["role", "order"])
    d = inhouse.set_index("case_id")
    side = inhouse[(inhouse["diagnosis"] == "Meningioma") & (inhouse["margin"] > 0)]
    assert set(side["case_id"]) == {mis.loc[(r, o), "case_id"] for r, o, _ in marked}, "SFT 側の髄膜腫が misassigned_cases の行と合わない"
    # 印の番号は、本文に SFT 側の髄膜腫の図（sft_side_histology。行と記号は misassigned_cases の先頭の行と同じ）があればその番号（例 3a）、
    # 無ければ Supplementary の misassigned_cases の番号（例 S2a）
    ref = "sft_side_histology" if "sft_side_histology" in MAIN else "misassigned_cases"
    fig_no = label(ref).split()[-1]
    for role, order, letter in marked:
        r = d.loc[mis.loc[(role, order), "case_id"]]
        x, y = groups.index(r["group_text"]), r["margin"]
        dx, dy = LABEL_OFFSET.get((role, order), (0.6, 0.0))
        ax.scatter([x], [y], s=30, facecolors="none", edgecolors="black", linewidths=0.9, zorder=6)
        ax.annotate(f"{fig_no}{panel_case(letter)}", (x, y), xytext=(x + dx, y + dy), fontsize=TICK_FS, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.5, shrinkA=1, shrinkB=3), zorder=7)
    return label(ref)


def build(cfg: dict) -> plt.Figure:
    ref, site = cfg["reference"], cfg["stat6"]["site"]
    status = pd.read_csv(cfg["stat6"]["status_csv"], dtype={"case_id": str})
    coords = pd.read_csv(out_root(cfg) / "umap" / cfg["variants"].get(CONDITION, CONDITION) / "coords.csv", dtype={"case_id": str})
    coords = coords.merge(status[["case_id", "group_text"]], on="case_id", how="left")
    src_mkr = src_markers(cfg, sorted(coords["source"].unique()))
    sub_color = subtype_color_map(SUBTYPES, cfg)
    inhouse, ebrains = _inhouse(cfg), _ebrains(cfg)

    fig = plt.figure(figsize=(7.2, 4.3))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[3.3, 0.8], width_ratios=WIDTHS[0], hspace=0.3, wspace=WSPACE)
    right = gs[0, 1].subgridspec(1, 2, width_ratios=WIDTHS[1], wspace=0.08)
    ax_a = fig.add_subplot(gs[0, 0])
    _umap(ax_a, coords, site, ref, src_mkr, sub_color)
    ax_a.set_title(f"All slides, {CONDITION_TITLES['original'].lower()}", fontsize=FONT)
    panel(ax_a, "a", x=-0.03)

    ax_b = fig.add_subplot(right[0, 0])
    groups = [(g, lab) for g, lab in GROUPS if (inhouse["group_text"] == g).any()]
    data_b = [inhouse[inhouse["group_text"] == g]["margin"].to_numpy() for g, _ in groups]
    # 2026-12-04: 院内の SFT は 1 群（20 報告書 ＋ 1 標本の見直し ＋ 1 同じ患者の別の標本）。群の枚数は診断ごとの枚数と合うことだけを確かめる
    # （2026-12-05 の時点で 22 / 49 / 510。コホートに標本を足すと変わるので決め打ちにしない）
    n_dx = inhouse["diagnosis"].value_counts()
    assert [g for g, _ in groups] == ["SFT_STAT6pos", "Men_STAT6tested", "Men_untested"] and len(data_b[0]) == int(n_dx["SFT"]) \
        and len(data_b[1]) + len(data_b[2]) == int(n_dx["Meningioma"]), [(g, len(d)) for (g, _), d in zip(groups, data_b)]
    # 白抜きの丸で示す標本（SFT 側に割り当てられた髄膜腫。_mark が misassigned_cases の行と一致を確かめる）は、散らした点としては描かない
    # （同じ標本が丸の横にもう 1 点見えていた。査読者役 B、2026-12-05）
    will_mark = "misassigned_cases" in MAIN + SUPP and (out_root(cfg) / "misassigned_cases" / "cases.csv").exists()
    hide_b = [((inhouse[inhouse["group_text"] == g]["diagnosis"] == "Meningioma") & (inhouse[inhouse["group_text"] == g]["margin"] > 0)).to_numpy()
              if will_mark else None for g, _ in groups]
    _boxes(ax_b, data_b, [lab for _, lab in groups], [SFT_COLOR if g.startswith("SFT") else MEN_COLOR for g, _ in groups], hide=hide_b)
    marked = _mark(ax_b, cfg, inhouse, [g for g, _ in groups])
    ax_b.set_ylabel("d(meningioma) − d(SFT)   (> 0: SFT side)", fontsize=FONT - 1)
    ax_b.set_title(f"{SITE_DISPLAY.get(site, site)} slides\n({SITE_DISPLAY.get(ref, ref)} centroids)", fontsize=FONT)   # 院内も 1 点 = 1 枚（同じ患者の複数の標本を含む。2026-12-04 までは "cases"）
    panel(ax_b, "b", x=-0.16)

    ax_c = fig.add_subplot(right[0, 1], sharey=ax_b)
    data_c = [ebrains[ebrains["group"] == g]["prob"].to_numpy() for g in GROUPS_C]
    assert sum(len(d) for d in data_c) == len(ebrains) and len(data_c[0]) == int((ebrains["true"] == 1).sum()), [len(d) for d in data_c]   # EBRAINS は 32 / 46 / 473
    _boxes(ax_c, data_c, GROUPS_C, [SFT_COLOR, MEN_COLOR, MEN_COLOR])
    ax_c.set_title(f"{SITE_DISPLAY.get(ref, ref)} slides\n({SITE_DISPLAY.get(site, site)} centroids)", fontsize=FONT)
    plt.setp(ax_c.get_yticklabels(), visible=False)
    panel(ax_c, "c", x=-0.02)

    # 凡例（a の記号と色、b の印）
    ax_l = fig.add_subplot(gs[1, :]); ax_l.axis("off")
    ax_b.set_xticklabels([f"{LABELS_B[g]}\n(n = {len(d)})" for (g, _), d in zip(groups, data_b)], fontsize=GROUP_FS)
    men = status[status["group_text"] == "Men_STAT6tested"]
    n_sub = men["subtype"].value_counts()
    n_other = int(len(men) - sum(n_sub.get(s, 0) for s in SUBTYPES))
    mkr = src_mkr[site]
    h1 = [Line2D([0], [0], marker=mkr, mfc=sub_color[s], mec="black", mew=0.4, ls="none", markersize=5,
                 label=f"{shorten(s, cfg)} ({int(n_sub.get(s, 0))})") for s in SUBTYPES]
    h1 += [Line2D([0], [0], marker=mkr, mfc=OTHER_COLOR, mec="black", mew=0.4, ls="none", markersize=5, label=f"Other ({n_other})")]
    leg1 = ax_l.legend(handles=h1, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False,
                       title=f"{MEN_TESTED_TITLE}{wording(' ', chr(10))}({SITE_DISPLAY.get(site, site)}, n = {len(men)}), by subtype",
                       title_fontsize=FONT - 1, handlelength=1.0, columnspacing=1.0, handletextpad=0.4, borderaxespad=0, fontsize=FONT - 1)
    leg1._legend_box.align = "left"
    ax_l.add_artist(leg1)
    n_sft = {s: int(((coords["source"] == s) & coords["subtype"].str.contains("sft", case=False)).sum()) for s in (ref, site)}
    h2 = [Line2D([0], [0], marker=src_mkr[ref], mfc="black", mec="none", ls="none", markersize=5,
                 label=f"SFT ({SITE_DISPLAY.get(ref, ref)}, n = {n_sft[ref]})"),
          Line2D([0], [0], marker=mkr, mfc="black", mec="none", ls="none", markersize=5,
                 label=f"SFT ({SITE_DISPLAY.get(site, site)}, n = {n_sft[site]})"),
          Line2D([0], [0], marker="o", mfc=BG_COLOR, mec="none", ls="none", markersize=5,
                 label=f"All other slides (● {SITE_DISPLAY.get(ref, ref)}, ■ {SITE_DISPLAY.get(site, site)})")]
    if marked:
        h2.append(Line2D([0], [0], marker="o", mfc="none", mec="black", mew=0.9, ls="none", markersize=5,
                         label=f"Slides shown in Supplementary {marked}" if marked.startswith("Fig S") else f"Slides shown in {marked}"))
    leg2 = ax_l.legend(handles=h2, loc="upper left", bbox_to_anchor=(LEGEND2_X, 1.0), ncol=2, frameon=False, title="SFT and other slides",
                       title_fontsize=FONT - 1, handlelength=1.0, columnspacing=1.0, handletextpad=0.4, borderaxespad=0, fontsize=FONT - 1)
    leg2._legend_box.align = "left"
    fig.subplots_adjust(left=0.035, right=0.995, top=0.92, bottom=0.0)
    return fig


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    save(build(cfg), cfg, NAME)


if __name__ == "__main__":
    main()
