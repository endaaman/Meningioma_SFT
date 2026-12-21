"""figs.misassigned_cases — SFT 対 髄膜腫で診断と反対側に割り当てられた院内の症例の組織像。

行 = 症例（髄膜腫側に割り当てられた SFT（あれば）、SFT 側に割り当てられた髄膜腫、比べる相手として正しく割り当てられた SFT）。
各行は左に弱拡大（スライド全体のサムネイルを、白でない範囲に切り出したもの。選んだパッチの位置を番号つきの四角で示す）、
右に強拡大のパッチ。症例・割り当て・距離の差・パッチの候補はすべて misassigned_cases.py の出力で、ここでは並べるだけ。
パッチは候補（スライドのパッチ埋め込みの平均に近い順、互いに離れたもの）の順位番号 PICK で選ぶ。差し替えは PICK を書き換えるだけでよい
（候補の一覧は {paper.dir}/{version}/patch_candidates_misassigned/）。症例番号は図に出さない。

入力: output_dir/misassigned_cases/{cases.csv, candidates.csv, patches/{case}/rank{k}.png, thumbnails/{case}.png}
出力: fig/{番号}_misassigned_cases.{png,pdf}

Usage:
    uv run python -m figs.misassigned_cases
"""
from __future__ import annotations

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.transforms import Bbox
from PIL import Image

from figs import V4_LAYOUT, label
from figs.common import FONT, config, fsize, out_root, panel_case, save

NAME = "misassigned_cases"

# 行は misassigned_cases.py の cases.csv にある症例を ROLE_ORDER の順に全部（その役の症例が無ければ行も無い）。
# 各行で使う候補の順位（左から）は PICK_DEFAULT、行ごとの差し替えは PICK に (role, order): [順位, …] を書く
ROLE_ORDER = ["missed_sft", "sft_side_meningioma", "reference_sft"]
PICK_DEFAULT = [1, 2, 3, 4]
PICK: dict[tuple[str, int], list[int]] = {}


def rows(cases: pd.DataFrame) -> list[tuple[str, int]]:
    """図の行（role, order）。cases は cases.csv（列 role, order）。パネル記号はこの並びの a, b, c, …"""
    c = cases.reset_index() if "role" not in cases.columns else cases
    return [(r.role, int(r.order)) for role in ROLE_ORDER for r in c[c["role"] == role].sort_values("order").itertuples()]

THUMB_BAR_MM = 2      # 弱拡大のスケールバー
PATCH_BAR_UM = 100    # 強拡大のスケールバー
MARGIN_PATCHES = 1.0  # 弱拡大を切り出すときの余白（パッチの辺の長さを 1 として）
BAR_FS = fsize(FONT - 2, 6.5)   # スケールバーの文字（投稿用（英語版）は仕上がりの幅 178 mm で 6 pt 以上に）
# 弱拡大のスケールバー（バーと字）を置く候補。好む順に、下の縁の左から右、上の縁の左から右。数は弱拡大の幅に対する、バーの左端の位置
# （"right" は右の縁に揃える）。paper1/v4 は、パッチの枠と番号に重ならず、組織（白でない画素）が BAR_MAX_TISSUE 以下の最初の候補に置く
# （無ければ、枠と番号に重ならない候補のうち組織の最も少ないところ）。v3 以前は先頭の候補に置く
BAR_SPOTS = [(edge, f) for edge in ("bottom", "top") for f in (0.04, 0.25, 0.5, 0.75, "right")]
BAR_MAX_TISSUE = 0.02


def _title(r: pd.Series, recorded: bool = True) -> str:
    """見出し。recorded = False は、診断の行に grade の記載が無い例を "grade not recorded" と出す（paper1/v3 以前。v4 以降は診断名から補った grade を出す）。"""
    dx = "SFT" if r.diagnosis == "SFT" else r.subtype
    grade = (f", CNS WHO grade {int(r.grade)}" if pd.notna(r.grade) else "") if recorded else ", grade not recorded"
    side = "the SFT side" if r.assigned == "SFT" else "the meningioma side"
    verdict = "assigned to" if r.assigned != r.diagnosis else "correctly assigned to"
    diff = f"{r.margin:+.2f}".replace("-", "−")
    stat6 = r.stat6
    if V4_LAYOUT and r.diagnosis != "SFT" and r.assigned == "SFT" and stat6 == "not recorded":
        stat6 = "nuclear negative"   # 本研究で追加した STAT6（2 枚とも陰性。ken 2026-12-08）。報告書には記載が無い
    return f"{dx}{grade}; STAT6 {stat6} — {verdict} {side} (distance difference {diff})"


def _grade_not_recorded(cfg: dict, cases: pd.DataFrame, keys: list[tuple]) -> set[tuple]:
    """診断の行に grade の記載が無い行（cases.csv の grade は、記載が無い Anaplastic を 3、Atypical を 2 と補った値なので、
    記録にある grade 別の数 out/robustness_checks/by_grade.csv と突き合わせて決める）。
    SFT 側に割り当てられた院内の髄膜腫が by_grade.csv で「grade 3: 0 例、記載なし: Anaplastic の数」のとき、Anaplastic の行は記載なし。
    by_grade.csv が無い、または数が合わないときは空（すべて記載ありとして出す）。"""
    path = out_root(cfg) / "robustness_checks" / "by_grade.csv"
    if not path.exists():
        return set()
    g = pd.read_csv(path, dtype={"grade": str})
    g = g[(g["train"] == cfg["reference"]) & (g["test"] != cfg["reference"]) & (g["diagnosis"] == "Meningioma")].set_index("grade")["n_sft_side"]
    side = [k for k in keys if cases.loc[k, "diagnosis"] == "Meningioma" and cases.loc[k, "assigned"] == "SFT"]
    ana = [k for k in side if "Anaplastic" in cases.loc[k, "subtype"]]
    rest = [k for k in side if k not in ana]
    if int(g.get("3", 0)) == 0 and int(g.get("not recorded", 0)) == len(ana) and int(g.sum()) == len(side) \
            and all(int(g.get(str(int(cases.loc[k, "grade"])), 0)) >= 1 for k in rest):
        return set(ana)
    return set()


def _bar(ax: plt.Axes, x0: float, y0: float, length: float, text: str, dy: float, color: str) -> tuple:
    # 白のバー（パッチの上）は淡い間質の上でも読めるよう、暗い縁取りを付ける
    dark = (0, 0, 0, 0.75)
    edge = [pe.withStroke(linewidth=2.0, foreground=dark)] if color == "white" else None
    line_edge = [pe.Stroke(linewidth=3.6, foreground=dark, capstyle="butt"), pe.Normal()] if color == "white" else None
    line, = ax.plot([x0, x0 + length], [y0, y0], color=color, lw=2.2, solid_capstyle="butt", path_effects=line_edge)
    t = ax.text(x0 + length / 2, y0 - dy, text, color=color, ha="center", va="bottom", fontsize=BAR_FS, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.7) if color == "black" else None,
                path_effects=edge)
    return line, t


def _place_thumb_bar(ax: plt.Axes, line, text, length: float, dy: float, box: tuple[float, float, float, float],
                     tissue: np.ndarray, avoid: list) -> None:
    """弱拡大のスケールバーを BAR_SPOTS の候補から選んだ位置へ動かす（説明は BAR_SPOTS）。box = 弱拡大の範囲 (x0, x1, y0, y1)、
    tissue = 白でない画素の真偽（サムネイルの画素 = データの座標）、avoid = 重ねない artist（パッチの枠と番号）。"""
    x0, x1, y0, y1 = box
    w, h = x1 - x0, y1 - y0
    ax.apply_aspect()
    r = ax.figure.canvas.get_renderer()
    pad = ax.figure.dpi / 72   # 1 pt
    keep = [a.get_window_extent(r).padded(pad) for a in avoid]
    inside = ax.get_window_extent(r)
    to_data = ax.transData.inverted()

    def move(x, y):
        line.set_data([x, x + length], [y, y])
        text.set_position((x + length / 2, y - dy))

    def footprint():
        return Bbox.union([line.get_window_extent(r), text.get_window_extent(r)]).padded(pad)

    by_bottom = y1 - h * 0.06
    move(x0 + w * 0.04, by_bottom)
    _, ty = to_data.transform([0, footprint().y1])
    rise = by_bottom - ty   # バーから字の上の端までの高さ（データの単位）
    per_px = to_data.transform([1, 0])[0] - to_data.transform([0, 0])[0]   # 横の 1 画素（表示）のデータの単位
    scored = []
    for edge, f in BAR_SPOTS:
        bx = x1 - w * 0.04 - length if f == "right" else x0 + w * f
        y = by_bottom if edge == "bottom" else y0 + h * 0.04 + rise
        move(bx, y)
        bb = footprint()
        # 字はバーより幅が広いことがあるので、枠の左右からはみ出す分だけ内側へずらす
        shift = max(0.0, inside.x0 + pad - bb.x0) - max(0.0, bb.x1 - (inside.x1 - pad))
        if shift:
            bx += shift * per_px
            move(bx, y)
            bb = footprint()
        if not (inside.x0 <= bb.x0 and bb.x1 <= inside.x1 and inside.y0 <= bb.y0 and bb.y1 <= inside.y1):
            continue
        (dx0, dy0), (dx1, dy1) = to_data.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        c0, c1 = sorted((int(max(0, min(dx0, dx1))), int(min(tissue.shape[1], max(dx0, dx1)))))
        r0, r1 = sorted((int(max(0, min(dy0, dy1))), int(min(tissue.shape[0], max(dy0, dy1)))))
        frac = float(tissue[r0:r1, c0:c1].mean()) if r1 > r0 and c1 > c0 else 1.0
        clash = any(bb.overlaps(k) for k in keep)
        if not clash and frac <= BAR_MAX_TISSUE:
            return
        scored.append((clash, frac, bx, y))
    clash, frac, bx, y = min(scored, key=lambda s: (s[0], s[1]))
    move(bx, y)


def load(cfg: dict) -> tuple:
    """(出力の置き場, cases.csv, candidates.csv)。"""
    root = out_root(cfg) / "misassigned_cases"
    cases = pd.read_csv(root / "cases.csv").set_index(["role", "order"])
    cand = pd.read_csv(root / "candidates.csv").set_index(["case_id", "rank"])
    return root, cases, cand


def draw(cfg: dict, name: str, row_keys: list[tuple[str, int]] | None = None, pick_default: list[int] | None = None,
         title=None) -> None:
    """行 = 症例、左に弱拡大、右に強拡大のパッチを並べて name の番号で保存する。
    row_keys（既定は cases.csv の全行）、pick_default（各行で使う候補の順位。既定は PICK_DEFAULT）、title（見出しを作る関数。既定は _title）を
    変えると、同じ材料で別の配置の図になる（figs/sft_side_histology.py が本文用の小さい図に使う）。"""
    root, cases, cand = load(cfg)

    ROWS = rows(cases) if row_keys is None else row_keys
    PICKS = PICK_DEFAULT if pick_default is None else pick_default
    title = _title if title is None else title
    # paper1/v4 以降は、記載の無い髄膜腫の grade を診断名から補う（utils/grade.py。cases.csv の grade は補った値）ので、見出しにそのまま出す
    not_recorded = set() if V4_LAYOUT else _grade_not_recorded(cfg, cases, rows(cases))
    n_patch = len(PICKS)
    patch_in, thumb_in, title_in = 1.22, 2.25, 0.24   # inch
    width = thumb_in + patch_in * n_patch + 0.25
    row_in = patch_in + title_in
    height = row_in * len(ROWS) + 0.1
    fig = plt.figure(figsize=(width, height))
    gs = GridSpec(len(ROWS), n_patch + 1, figure=fig, left=0.035, right=0.995, top=1 - title_in / height, bottom=0.005,
                  width_ratios=[thumb_in] + [patch_in] * n_patch, wspace=0.03, hspace=title_in / patch_in)

    for i, key in enumerate(ROWS):
        r = cases.loc[key]
        picks = [cand.loc[(r.case_id, k)] for k in PICK.get(key, PICKS)[:n_patch]]
        ps = r.patch_size

        # 弱拡大: サムネイルのうち白でない範囲（RGB の max − min > 25 の画素の 0.5〜99.5 パーセンタイル ＋ 余白）に切り出す
        thumb = np.asarray(Image.open(root / "thumbnails" / f"{r.case_id}.png").convert("RGB"))
        nonwhite = (thumb.max(axis=2).astype(int) - thumb.min(axis=2).astype(int)) > 25
        ys, xs = np.where(nonwhite)
        m = MARGIN_PATCHES * ps * r.thumb_scale
        x0, x1 = max(0, np.percentile(xs, 0.5) - m), min(thumb.shape[1], np.percentile(xs, 99.5) + m)
        y0, y1 = max(0, np.percentile(ys, 0.5) - m), min(thumb.shape[0], np.percentile(ys, 99.5) + m)
        ax = fig.add_subplot(gs[i, 0])
        ax.imshow(thumb)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        ax.set_aspect("equal", adjustable="box"); ax.set_anchor("C")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
        side = ps * r.thumb_scale
        marks = []
        for k, p in enumerate(picks, 1):
            px, py = p.x * r.thumb_scale, p.y * r.thumb_scale
            marks.append(ax.add_patch(plt.Rectangle((px - side, py - side), side * 3, side * 3, fill=False, ec="black", lw=0.9)))
            marks.append(ax.annotate(str(k), (px + side / 2, py - side), xytext=(0, 1.5), textcoords="offset points", ha="center",
                                     va="bottom", fontsize=FONT - 1, fontweight="bold", color="black",
                                     bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75)))
        bar = THUMB_BAR_MM * 1000 / r.wsi_mpp * r.thumb_scale
        line, text = _bar(ax, x0 + (x1 - x0) * 0.04, y1 - (y1 - y0) * 0.06, bar, f"{THUMB_BAR_MM} mm", (y1 - y0) * 0.02, "black")
        if V4_LAYOUT:
            _place_thumb_bar(ax, line, text, bar, (y1 - y0) * 0.02, (x0, x1, y0, y1), nonwhite, marks)
        # 行の見出し（パネル記号 ＋ 事実だけ）
        pos = ax.get_subplotspec().get_position(fig)
        fig.text(0.0, pos.y1 + 0.04 / height, panel_case("abcdefgh"[i]), fontsize=FONT + 3, fontweight="bold", va="bottom")
        fig.text(0.035, pos.y1 + 0.05 / height, title(r, recorded=key not in not_recorded), fontsize=FONT - 0.5, va="bottom")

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
    save(fig, cfg, name)


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    draw(config(), NAME)


if __name__ == "__main__":
    main()
