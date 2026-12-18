"""SFT と髄膜腫の分離と STAT6（本文の図）。距離の差 = d(髄膜腫の平均) − d(SFT の平均)（補正なし、> 0 で SFT 側）。

paper1/v4（V4_LAYOUT）: a〜d を 1 段に並べる（b〜d は縦軸を共有）。
    a  コホート全体の UMAP（補正なし、両コホートの全スライド）。髄膜腫はコホートの色（config の display.colors.sources）、SFT は黒、
       記号はコホート（丸 = EBRAINS、四角 = In-house）。凡例は a の下に 4 項目（枚数は座標の表から数える）。
    b  院内のスライド（EBRAINS の平均で判定）を SFT / Anaplastic / ほかの髄膜腫 の 3 群で。SFT 側に割り当てられた髄膜腫
       （すべて Anaplastic であることを確かめる）を白抜きの丸と、本文の組織像の図の番号と段の記号（例 3A）で示す。症例番号は出さない。
    c  EBRAINS のスライド（院内の平均で判定）を同じ 3 群で。
    d  院内の髄膜腫（b と同じ値）を STAT6 の状態の 2 群で（診断時に施行して核陰性 / 施行していない）。
paper1/v3: a UMAP（院内の STAT6 の記載がある髄膜腫をサブタイプの色）、b 院内を STAT6 の状態の 3 群で、c EBRAINS を 3 群で。

ここでは計算しない。院内は stat6_case.py の出力、EBRAINS は nc.py の予測（binary の prob = 距離の差）を読むだけで、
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

from figs import MAIN, SUPP, V4_LAYOUT, label
from figs.common import CONDITION_TITLES, FONT, SITE_DISPLAY, config, out_root, panel, panel_case, save, src_markers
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
MIN_BOX = 5           # これより少ない群は箱ひげを描かない（n = 2 の群は点だけ）
MARK_ROLE = "sft_side_meningioma"
# 3 群（SFT / Anaplastic / ほかの髄膜腫。v4 の b・c と v3 の c）の表示名
GROUPS_C = ["SFT", "Anaplastic\nmeningioma", "Other\nmeningiomas"]
# v4 の d の群（院内の髄膜腫を STAT6 の状態で）
GROUPS_D = [("Men_STAT6tested", "STAT6\nnuclear-\nnegative"), ("Men_untested", "STAT6\nnot\nperformed")]
# 文字の大きさ。v4 は日本語版も投稿用（英語版）も同じ（仕上がりの幅 178 mm で 6 pt 以上）
TICK_FS = 6.5 if V4_LAYOUT else FONT - 2      # 目盛りと b の印の記号
GROUP_FS = 6.4 if V4_LAYOUT else FONT - 2.5   # 箱ひげの群の名前
# 印の記号を置く向き（点から dx, dy）。misassigned_cases の図の行（role, order）ごと。v4 は Anaplastic の群の右（ほかの髄膜腫の群との間）
LABEL_OFFSET = ({(MARK_ROLE, 1): (0.5, 0.5), (MARK_ROLE, 2): (0.5, 0.9)} if V4_LAYOUT else
                {(MARK_ROLE, 1): (-0.62, 0.0), (MARK_ROLE, 2): (-0.62, 1.4), (MARK_ROLE, 3): (0.3, 2.3)})
# v4 は点を不透明で、白の上に下の透明度で重ねたときの色で描く（EPS は透明度を持てない）。v3 は半透明
OPAQUE = V4_LAYOUT
ALPHA_MANY, ALPHA = 0.3, 0.85    # 点の透明度（STRIP_MANY を超える群 / ほか）
# OPAQUE で STRIP_MANY を超える群は、半透明の点が重なって濃く見えていた分を見込み、白の上にこの透明度で重ねた色にする
ALPHA_MANY_OPAQUE = 0.44
UMAP_MEN_ALPHA = 0.55            # v4 の a の髄膜腫（コホートの色を白の上にこの透明度で重ねた色。SFT の黒を目立たせる）
STAT6_MARK_SIZE, STAT6_MARK_COLOR, STAT6_MARK_LW = 9, "#333333", 0.45   # v4 の a の STAT6 核陰性の院内の髄膜腫の印（塗りなしの四角）
# v4 の配置（インチ）。a | b | c | d の 1 段、凡例は下。b と c の群の幅（3 群）は "Anaplastic meningioma" と "Other meningiomas" が
# 触れない幅、d（2 群）は狭く。x と幅は a, b, c, d の順
FIG_W, FIG_H = 7.2, 3.25
AX_Y, AX_H = 0.78, 1.95
AX_X = [(0.2, 1.45), (2.10, 1.95), (4.12, 1.95), (6.14, 1.04)]
# 箱ひげの横の余白（群の間隔を 1 とした、両端の群の外側の幅）。v4 は詰めて群の間隔を広げる（両端の群の名前は短い / 隣の図との間に収まる）
X_PAD = 0.42 if V4_LAYOUT else None

# v3 の b の群の表示名（GROUPS の並び。幅が狭いので Meningioma を 1 行に収める）と、a の色の凡例の見出し
LABELS_B_V3 = {"SFT_STAT6pos": "SFT", "SFT_untested": "SFT\nSTAT6 not\nrecorded",
               "Men_STAT6tested": "Meningioma\nSTAT6\nrecorded", "Men_untested": "Meningioma\nSTAT6 not\nrecorded"}
MEN_TESTED_TITLE_V3 = "Meningioma with STAT6 recorded"


def _fill(color: str, alpha: float) -> tuple[str, float | None]:
    """点の色と透明度。OPAQUE では、白の上に alpha で重ねたときの色を不透明で（透明度は None）。"""
    if not OPAQUE:
        return color, alpha
    if alpha == ALPHA_MANY:
        alpha = ALPHA_MANY_OPAQUE
    return to_hex([1 - alpha * (1 - v) for v in to_rgb(color)]), None


def _umap_frame(ax: plt.Axes, c: pd.DataFrame) -> None:
    allsft = c[c["subtype"].str.contains("sft", case=False)]
    # SFT の塊は右端にあるので、v4（a が狭い）は字の右端を塊の中央に揃えて枠の中に収める
    ax.annotate("SFT", (allsft["umap1"].median(), allsft["umap2"].median()), xytext=(4, -14) if V4_LAYOUT else (0, -16),
                textcoords="offset points", ha="right" if V4_LAYOUT else "center", va="top", fontsize=FONT, fontweight="bold")
    mx = 0.06 * (c["umap1"].max() - c["umap1"].min())
    my = 0.06 * (c["umap2"].max() - c["umap2"].min())
    ax.set_xlim(c["umap1"].min() - mx, c["umap1"].max() + mx)
    ax.set_ylim(c["umap2"].min() - my, c["umap2"].max() + my)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP1", fontsize=FONT - 1); ax.set_ylabel("UMAP2", fontsize=FONT - 1)


def _umap_stat6(ax: plt.Axes, c: pd.DataFrame, site: str, ref: str, src_mkr: dict, sub_color: dict) -> None:
    """v3 の a: 院内の STAT6 の記載がある髄膜腫をサブタイプの色、SFT を黒、ほかを灰。"""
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
    _umap_frame(ax, c)


def _umap_cohort(ax: plt.Axes, c: pd.DataFrame, cohorts: list[str], site: str, src_mkr: dict, colors: dict) -> list[Line2D]:
    """v4 の a: 髄膜腫をコホートの色、SFT を黒（記号はコホート）。その上に、院内の STAT6 を施行して核陰性の髄膜腫を
    塗りなしの細い縁取りで重ねる（コホートの色と SFT の黒を邪魔しない印）。凡例の項目を返す。"""
    is_sft = c["subtype"].str.contains("sft", case=False)
    handles = []
    for sft, size, z in ((False, 4, 1), (True, 7, 3)):
        for s in cohorts:
            m = (c["source"] == s) & (is_sft if sft else ~is_sft)
            fc = "black" if sft else _fill(colors[s], UMAP_MEN_ALPHA)[0]
            ax.scatter(c.loc[m, "umap1"], c.loc[m, "umap2"], marker=src_mkr[s], s=size, c=fc, linewidths=0, zorder=z)
            handles.append(Line2D([0], [0], marker=src_mkr[s], mfc=fc, mec="none", ls="none", markersize=4.5,
                                  label=f"{'SFT' if sft else 'Meningioma'}, {SITE_DISPLAY.get(s, s)} (n = {int(m.sum())})"))
    m = (c["source"] == site) & (c["group_text"] == "Men_STAT6tested")
    ax.scatter(c.loc[m, "umap1"], c.loc[m, "umap2"], marker=src_mkr[site], s=STAT6_MARK_SIZE, facecolors="none",
               edgecolors=STAT6_MARK_COLOR, linewidths=STAT6_MARK_LW, zorder=4)
    handles.append(Line2D([0], [0], marker=src_mkr[site], mfc="none", mec=STAT6_MARK_COLOR, mew=STAT6_MARK_LW, ls="none", markersize=4.5,
                          label=f"STAT6 nuclear-negative meningioma, {SITE_DISPLAY.get(site, site)} (n = {int(m.sum())})"))
    _umap_frame(ax, c)
    return handles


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
    if X_PAD is None:
        ax.set_xlim(-0.6, len(data) - 0.4)
    else:
        ax.set_xlim(-X_PAD, len(data) - 1 + X_PAD)
    ax.tick_params(axis="y", labelsize=TICK_FS)
    ax.spines[["top", "right"]].set_visible(False)


def _check_anaplastic(cfg: dict, train: str, test: str, d: pd.DataFrame, value: str) -> None:
    """Anaplastic とほかの髄膜腫の群の枚数・SFT 側の枚数・中央値を robustness_checks.py の anaplastic.csv と突き合わせる。"""
    a = pd.read_csv(out_root(cfg) / "robustness_checks" / "anaplastic.csv")
    a = a[(a["train"] == train) & (a["test"] == test) & (a["condition"] == CONDITION)].iloc[0]
    an, ot = d[d["group"] == GROUPS_C[1]][value], d[d["group"] == GROUPS_C[2]][value]
    assert (len(an), int((an > 0).sum()), len(ot), int((ot > 0).sum())) == (
        int(a["n_anaplastic"]), int(a["anaplastic_sft_side"]), int(a["n_other"]), int(a["other_sft_side"])), f"anaplastic.csv と数が合わない（{train} → {test}）"
    assert np.isclose(an.median(), a["median_margin_anaplastic"], atol=1e-6) and np.isclose(ot.median(), a["median_margin_other"], atol=1e-6)


def _inhouse(cfg: dict) -> pd.DataFrame:
    """院内の症例の距離の差（EBRAINS の平均、補正なし）。group = 3 群（SFT / Anaplastic / ほかの髄膜腫）。"""
    d = pd.read_csv(out_root(cfg) / "stat6" / "cases.csv", dtype={"case_id": str})
    d = d[(d["centroid_site"] == cfg["reference"]) & (d["condition"] == CONDITION)]
    lab = pd.read_csv(cfg["label"][cfg["stat6"]["site"]]["subtype"], dtype={"case_id": str})   # 枚数はラベルから（決め打ちにしない）
    assert set(d["case_id"]) == set(lab["case_id"]) and len(d) == len(lab), "院内: out/stat6/cases.csv がいまのコホートと合わない（stat6_case.py を流し直す）"
    assert (d[d["diagnosis"] == "SFT"]["margin"] > 0).all(), "院内: SFT はすべて SFT 側のはず"
    d = d.assign(group=np.where(d["diagnosis"] == "SFT", GROUPS_C[0], np.where(d["subtype"] == ANAPLASTIC, GROUPS_C[1], GROUPS_C[2])))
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
    _check_anaplastic(cfg, site, ref, p, "prob")
    assert (p[p["true"] == 1]["prob"] > 0).all(), "EBRAINS: SFT はすべて SFT 側のはず"
    return p


def _will_mark(cfg: dict) -> bool:
    return "misassigned_cases" in MAIN + SUPP and (out_root(cfg) / "misassigned_cases" / "cases.csv").exists()


def _mark(ax: plt.Axes, cfg: dict, inhouse: pd.DataFrame, groups: list[str], col: str) -> str | None:
    """院内の箱ひげに、misassigned_cases の図の SFT 側の髄膜腫を、その図の番号と段の記号で示す（x は inhouse[col] の groups での位置）。
    図の呼び名を返す。"""
    if not _will_mark(cfg):
        return None
    mis = pd.read_csv(out_root(cfg) / "misassigned_cases" / "cases.csv", dtype={"case_id": str})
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
        x, y = groups.index(r[col]), r["margin"]
        dx, dy = LABEL_OFFSET.get((role, order), (0.6, 0.0))
        ax.scatter([x], [y], s=30, facecolors="none", edgecolors="black", linewidths=0.9, zorder=6)
        ax.annotate(f"{fig_no}{panel_case(letter)}", (x, y), xytext=(x + dx, y + dy), fontsize=TICK_FS, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.5, shrinkA=1, shrinkB=3), zorder=7)
    return label(ref)


def _hide_sft_side(inhouse: pd.DataFrame, col: str, groups: list[str], cfg: dict) -> list[np.ndarray | None]:
    """白抜きの丸で示す標本（SFT 側に割り当てられた髄膜腫。_mark が misassigned_cases の行と一致を確かめる）は、散らした点としては描かない。"""
    return [((inhouse[inhouse[col] == g]["diagnosis"] == "Meningioma") & (inhouse[inhouse[col] == g]["margin"] > 0)).to_numpy()
            if _will_mark(cfg) else None for g in groups]


def _build_v4(cfg: dict) -> plt.Figure:
    ref, site = cfg["reference"], cfg["stat6"]["site"]
    status = pd.read_csv(cfg["stat6"]["status_csv"], dtype={"case_id": str})
    coords = pd.read_csv(out_root(cfg) / "umap" / cfg["variants"].get(CONDITION, CONDITION) / "coords.csv", dtype={"case_id": str})
    coords = coords.merge(status[["case_id", "group_text"]], on="case_id", how="left")
    src_mkr = src_markers(cfg, sorted(coords["source"].unique()))
    inhouse, ebrains = _inhouse(cfg), _ebrains(cfg)
    _check_anaplastic(cfg, ref, site, inhouse, "margin")
    side = inhouse[(inhouse["diagnosis"] == "Meningioma") & (inhouse["margin"] > 0)]
    assert len(side) > 0 and (side["subtype"] == ANAPLASTIC).all(), f"SFT 側の院内の髄膜腫はすべて Anaplastic のはず: {side[['case_id', 'subtype']].values.tolist()}"
    n_dx = inhouse["diagnosis"].value_counts()

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax_a, ax_b, ax_c, ax_d = (fig.add_axes([x / FIG_W, AX_Y / FIG_H, w / FIG_W, AX_H / FIG_H]) for x, w in AX_X)
    for ax in (ax_c, ax_d):
        ax.sharey(ax_b)

    handles = _umap_cohort(ax_a, coords, [ref, site], site, src_mkr, cfg["display"]["colors"]["sources"])
    n_umap = {h.get_label() for h in handles}
    n_stat6 = int((inhouse["group_text"] == "Men_STAT6tested").sum())
    for s, n_sft, n_men in ((ref, int((ebrains["true"] == 1).sum()), int((ebrains["true"] == 0).sum())),
                            (site, int(n_dx["SFT"]), int(n_dx["Meningioma"]))):
        assert {f"SFT, {SITE_DISPLAY.get(s, s)} (n = {n_sft})", f"Meningioma, {SITE_DISPLAY.get(s, s)} (n = {n_men})"} <= n_umap, \
            f"UMAP の枚数が判定の表と合わない（{s}）"
    assert f"STAT6 nuclear-negative meningioma, {SITE_DISPLAY.get(site, site)} (n = {n_stat6})" in n_umap, "UMAP の STAT6 核陰性の枚数が d と合わない"
    ax_a.set_title(f"All slides,\n{CONDITION_TITLES['original'].lower()}", fontsize=FONT)
    panel(ax_a, "a", x=-0.06)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(AX_X[0][0] / FIG_W, 0.02), ncol=3, frameon=False, fontsize=FONT - 1.5,
               handlelength=1.0, handletextpad=0.3, columnspacing=1.6, labelspacing=0.35, borderaxespad=0)

    data_b = [inhouse[inhouse["group"] == g]["margin"].to_numpy() for g in GROUPS_C]
    assert len(data_b[0]) == int(n_dx["SFT"]) and len(data_b[1]) + len(data_b[2]) == int(n_dx["Meningioma"]), [len(d) for d in data_b]
    _boxes(ax_b, data_b, GROUPS_C, [SFT_COLOR, MEN_COLOR, MEN_COLOR], hide=_hide_sft_side(inhouse, "group", GROUPS_C, cfg))
    _mark(ax_b, cfg, inhouse, GROUPS_C, "group")
    ax_b.set_ylabel("d(meningioma) − d(SFT)   (> 0: SFT side)", fontsize=FONT - 1)
    ax_b.set_title(f"{SITE_DISPLAY.get(site, site)} slides\n({SITE_DISPLAY.get(ref, ref)} centroids)", fontsize=FONT)
    panel(ax_b, "b", x=-0.2)

    data_c = [ebrains[ebrains["group"] == g]["prob"].to_numpy() for g in GROUPS_C]
    assert sum(len(d) for d in data_c) == len(ebrains) and len(data_c[0]) == int((ebrains["true"] == 1).sum()), [len(d) for d in data_c]
    _boxes(ax_c, data_c, GROUPS_C, [SFT_COLOR, MEN_COLOR, MEN_COLOR])
    ax_c.set_title(f"{SITE_DISPLAY.get(ref, ref)} slides\n({SITE_DISPLAY.get(site, site)} centroids)", fontsize=FONT)
    plt.setp(ax_c.get_yticklabels(), visible=False)
    panel(ax_c, "c", x=-0.03)

    men = inhouse[inhouse["diagnosis"] == "Meningioma"]
    data_d = [men[men["group_text"] == g]["margin"].to_numpy() for g, _ in GROUPS_D]
    assert sum(len(d) for d in data_d) == len(men) and all(len(d) for d in data_d), [len(d) for d in data_d]
    _boxes(ax_d, data_d, [lab for _, lab in GROUPS_D], [MEN_COLOR, MEN_COLOR])
    # d は狭いので、見出しは右端を d の右端に揃え（図の外にはみ出さない）、左へはみ出す分は c の見出しとの間に置く
    ax_d.set_title(f"{SITE_DISPLAY.get(site, site)}\nmeningiomas\n({SITE_DISPLAY.get(ref, ref)} centroids)", fontsize=FONT,
                   loc="right", multialignment="center")
    plt.setp(ax_d.get_yticklabels(), visible=False)
    panel(ax_d, "d", x=-0.12)
    return fig


def _build_v3(cfg: dict) -> plt.Figure:
    ref, site = cfg["reference"], cfg["stat6"]["site"]
    status = pd.read_csv(cfg["stat6"]["status_csv"], dtype={"case_id": str})
    coords = pd.read_csv(out_root(cfg) / "umap" / cfg["variants"].get(CONDITION, CONDITION) / "coords.csv", dtype={"case_id": str})
    coords = coords.merge(status[["case_id", "group_text"]], on="case_id", how="left")
    src_mkr = src_markers(cfg, sorted(coords["source"].unique()))
    sub_color = subtype_color_map(SUBTYPES, cfg)
    inhouse, ebrains = _inhouse(cfg), _ebrains(cfg)

    fig = plt.figure(figsize=(7.2, 4.3))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[3.3, 0.8], width_ratios=[1.0, 1.9], hspace=0.3, wspace=0.2)
    right = gs[0, 1].subgridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.08)
    ax_a = fig.add_subplot(gs[0, 0])
    _umap_stat6(ax_a, coords, site, ref, src_mkr, sub_color)
    ax_a.set_title(f"All slides, {CONDITION_TITLES['original'].lower()}", fontsize=FONT)
    panel(ax_a, "a", x=-0.03)

    ax_b = fig.add_subplot(right[0, 0])
    groups = [(g, lab) for g, lab in GROUPS if (inhouse["group_text"] == g).any()]
    data_b = [inhouse[inhouse["group_text"] == g]["margin"].to_numpy() for g, _ in groups]
    # 院内の SFT は 1 群。群の枚数は診断ごとの枚数と合うことだけを確かめる（コホートに標本を足すと変わるので決め打ちにしない）
    n_dx = inhouse["diagnosis"].value_counts()
    assert [g for g, _ in groups] == ["SFT_STAT6pos", "Men_STAT6tested", "Men_untested"] and len(data_b[0]) == int(n_dx["SFT"]) \
        and len(data_b[1]) + len(data_b[2]) == int(n_dx["Meningioma"]), [(g, len(d)) for (g, _), d in zip(groups, data_b)]
    _boxes(ax_b, data_b, [lab for _, lab in groups], [SFT_COLOR if g.startswith("SFT") else MEN_COLOR for g, _ in groups],
           hide=_hide_sft_side(inhouse, "group_text", [g for g, _ in groups], cfg))
    marked = _mark(ax_b, cfg, inhouse, [g for g, _ in groups], "group_text")
    ax_b.set_ylabel("d(meningioma) − d(SFT)   (> 0: SFT side)", fontsize=FONT - 1)
    ax_b.set_title(f"{SITE_DISPLAY.get(site, site)} slides\n({SITE_DISPLAY.get(ref, ref)} centroids)", fontsize=FONT)   # 院内も 1 点 = 1 枚（同じ患者の複数の標本を含む）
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
    ax_b.set_xticklabels([f"{LABELS_B_V3[g]}\n(n = {len(d)})" for (g, _), d in zip(groups, data_b)], fontsize=GROUP_FS)
    men = status[status["group_text"] == "Men_STAT6tested"]
    n_sub = men["subtype"].value_counts()
    n_other = int(len(men) - sum(n_sub.get(s, 0) for s in SUBTYPES))
    mkr = src_mkr[site]
    h1 = [Line2D([0], [0], marker=mkr, mfc=sub_color[s], mec="black", mew=0.4, ls="none", markersize=5,
                 label=f"{shorten(s, cfg)} ({int(n_sub.get(s, 0))})") for s in SUBTYPES]
    h1 += [Line2D([0], [0], marker=mkr, mfc=OTHER_COLOR, mec="black", mew=0.4, ls="none", markersize=5, label=f"Other ({n_other})")]
    leg1 = ax_l.legend(handles=h1, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False,
                       title=f"{MEN_TESTED_TITLE_V3} ({SITE_DISPLAY.get(site, site)}, n = {len(men)}), by subtype",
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
    leg2 = ax_l.legend(handles=h2, loc="upper left", bbox_to_anchor=(0.52, 1.0), ncol=2, frameon=False, title="SFT and other slides",
                       title_fontsize=FONT - 1, handlelength=1.0, columnspacing=1.0, handletextpad=0.4, borderaxespad=0, fontsize=FONT - 1)
    leg2._legend_box.align = "left"
    fig.subplots_adjust(left=0.035, right=0.995, top=0.92, bottom=0.0)
    return fig


def build(cfg: dict) -> plt.Figure:
    return _build_v4(cfg) if V4_LAYOUT else _build_v3(cfg)


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    save(build(cfg), cfg, NAME)


if __name__ == "__main__":
    main()
