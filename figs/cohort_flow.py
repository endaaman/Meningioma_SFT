"""2 コホートの流れ図（Supplementary）: EBRAINS は 一覧 → 除外 → コホート → SFT / 髄膜腫、院内は コホート → SFT / 髄膜腫 → STAT6 の記載。

箱の数は review_noa_v3c_checks.py の出力を読むだけ（ここでは数えない）。描くのは、件数と中身を確かめられる段だけ:
    EBRAINS   公開の注釈にある髄膜腫と Haemangiopericytoma のスライド → 読めなかった 1 枚と、2 つの診断を持つ 1 患者の 3 枚を除外 → コホート
    院内      期間中に教室で診断され、全スライド画像が保存されていた髄膜腫と SFT の検体のすべて（コホート。2026-12-05 に 4 検体を足して 581 枚）→ STAT6 の記載
    院内（paper1/v4）  教室がルーチンで行っている脳腫瘍レビューに上がった検体のうち、期間中に髄膜腫または SFT と診断されたもの（ken 2026-12-05）
院内の列はコホートの箱から始める（2026-12-05）。cohort_flow.csv にある院内の上流の行（検体の一覧の件数 listed / not_selected）は、
何の集まりかを確かめていない数なので読まない。

入力: output_dir/review_noa_v3c_checks/cohort_flow.csv（site, step, key, n_slides, n_patients）
出力: fig/{fig Sn}_cohort_flow.{png,pdf}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.cohort_flow
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from figs import V4_LAYOUT, label
from figs.common import FONT, SITE_DISPLAY, config, out_root, save, spell, wording

NAME = "cohort_flow"
EDGE, FILL, SIDE = "#333333", "#ffffff", "#f3f1f5"
SFT_FILL, MEN_FILL = "#e6e6e6", "#f7f7f7"


LH = 0.0262   # 1 行の高さ（軸の座標。FONT − 0.5 の行送り）


def _box(ax, x: float, y: float, w: float, text: str, fill: str = FILL, bold_first: bool = True, n_bold: int = 1) -> tuple[float, float]:
    """中心 (x, y)、幅 w の箱。高さは行数で決める。1 行ずつ置く（先頭の n_bold 行は太字にできる）。箱の上端と下端の y を返す。"""
    lines = text.split("\n")
    h = len(lines) * LH + 0.028
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=fill, ec=EDGE, lw=0.8))
    for i, s in enumerate(lines):
        ax.text(x, y + ((len(lines) - 1) / 2 - i) * LH, s, ha="center", va="center", fontsize=FONT - 0.5,
                fontweight="bold" if (bold_first and i < n_bold) else "normal")
    return y + h / 2 + 0.004, y - h / 2 - 0.004


def _arrow(ax, p0: tuple[float, float], p1: tuple[float, float]) -> None:
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))


def _n(v) -> str:
    return f"{int(v):,}"


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    ref = cfg["reference"]
    oth = next(s for s in cfg["embedding"] if s != ref)
    f = pd.read_csv(out_root(cfg) / "review_noa_v3c_checks" / "cohort_flow.csv").set_index(["site", "key"])

    def sp(site: str, key: str, unit: str = "slides") -> str:
        r = f.loc[(site, key)]
        s = f"{_n(r.n_slides)} {unit}"
        return s + (f" ({_n(r.n_patients)} patients)" if pd.notna(r.n_patients) else "")

    y0 = 0.24                                     # 下端（箱はここより上にしか置かない。1 行の高さ LH は高さ 5.6 in で軸の 0–1 を取ったときの値なので、図の高さを合わせて縮める）
    fig, ax = plt.subplots(figsize=(8.4, 5.6 * (1 - y0)))
    ax.set_xlim(0, 1)
    ax.set_ylim(y0, 1)
    ax.axis("off")
    y1, y2, y3, y4 = 0.895, 0.74, 0.585, 0.445
    yg, top5 = 0.712, 0.612                       # 院内の列: SFT / 髄膜腫の段と、STAT6 の箱の上端（コホートの箱は y1）

    def column(site: str, xc: float, w: float, title: str, listed: str, excluded: str, cohort: str, x_sft: float, w_sft: float, x_men: float, w_men: float):
        ax.text(xc, 0.985, title, ha="center", va="center", fontsize=FONT + 1, fontweight="bold")
        _, b1 = _box(ax, xc, y1, w, listed, bold_first=False)
        xl = xc - w / 2 + 0.03                      # 左端近くを通る幹（除外の箱の左）
        we = w - 0.09
        _box(ax, xc + 0.045, y2, we, excluded, fill=SIDE)
        t3, b3 = _box(ax, xc, y3, w, cohort)
        _arrow(ax, (xl, b1), (xl, t3))
        _arrow(ax, (xl, y2), (xc + 0.045 - we / 2 - 0.004, y2))
        out = []
        for x, ww, key, name, fill in ((x_sft, w_sft, "sft", "SFT", SFT_FILL), (x_men, w_men, "meningioma", "Meningioma", MEN_FILL)):
            t4, b4 = _box(ax, x, y4, ww, name + "\n" + sp(site, key).replace(" (", "\n("), fill=fill)
            _arrow(ax, (x, b3), (x, t4))
            out.append(b4)
        return out

    # ── EBRAINS
    un, cf = f.loc[(ref, "excluded_unreadable_file")], f.loc[(ref, "excluded_conflicting_diagnoses")]
    # 投稿用（英語版、2026-12-18）: 本文と Supplementary Methods の語に揃える（EBRAINS の登録名 Haemangiopericytoma、public annotations、
    # 文の中のサブタイプ名は小文字）。既定の図は今までの語のまま
    column(ref, 0.21, 0.40, f"{SITE_DISPLAY[ref]} (public cohort)",
           wording("Slides listed as meningioma or\nhaemangiopericytoma in the public annotation\n",
                   "Slides listed as meningioma or\nHaemangiopericytoma in the public annotations\n") + sp(ref, "listed"),
           f"Excluded\n{_n(un.n_slides)} slide: public file unreadable\n{_n(cf.n_slides)} slides: {_n(cf.n_patients)} patient with "
           + wording("SFT and\natypical meningioma diagnoses", "diagnoses of\nboth SFT and atypical meningioma"),
           f"{SITE_DISPLAY[ref]} cohort\n" + sp(ref, "cohort"), 0.105, 0.19, 0.315, 0.19)
    # ── 院内（コホートの箱から始める）
    xs, ws, xm, wm = 0.5525, 0.225, 0.835, 0.31
    ax.text(0.715, 0.985, f"{SITE_DISPLAY[oth]} cohort", ha="center", va="center", fontsize=FONT + 1, fontweight="bold")
    # paper1/v4（2026-12-05、ken）: 院内コホートは、教室がルーチンで行っている脳腫瘍レビューに上がった検体のうち、期間中に髄膜腫または SFT と診断されたもの
    # 投稿用（英語版、2026-12-18）: 本文・図の説明の "the department's regular brain tumor review" に揃える
    top = (wording("Specimens in the routine departmental brain tumour review\n", "Specimens in the department's regular brain tumor review\n")
           + "diagnosed as meningioma or SFT, Oct 2017–Dec 2024\n" if V4_LAYOUT else
           "All meningioma and SFT specimens diagnosed at the department,\nOct 2017–Dec 2024, with a stored whole-slide image\n")
    _, b1 = _box(ax, 0.715, y1 - LH / 2, 0.55, spell(top) + "(one H&E slide per specimen)\n" + sp(oth, "cohort"), bold_first=False)
    b_par = []
    for x, ww, key, name, fill in ((xs, ws, "sft", "SFT", SFT_FILL), (xm, wm, "meningioma", "Meningioma", MEN_FILL)):
        t4, b4 = _box(ax, x, yg, ww, name + "\n" + sp(oth, key).replace(" (", "\n("), fill=fill)
        _arrow(ax, (x, b1), (x, t4))
        b_par.append(b4)
    b_sft, b_men = b_par
    # STAT6（院内だけ）
    n_rep, n_rev, n_same = (int(f.loc[(oth, k)].n_slides) for k in ("sft_stat6_by_report", "sft_stat6_by_slide_review", "sft_stat6_by_same_patient"))
    pos = f.loc[(oth, "sft_stat6_nuclear_positive")]
    assert n_rep + n_rev + n_same == int(pos.n_slides) == int(f.loc[(oth, "sft")].n_slides)
    rec, nrec = f.loc[(oth, "meningioma_stat6_recorded")], f.loc[(oth, "meningioma_stat6_not_recorded")]
    both = int(rec.n_patients) + int(nrec.n_patients) - int(f.loc[(oth, "meningioma")].n_patients)
    # paper1/v4（2026-12-05、ken「これも出す意味ある？無いよ」「22枚陽性でいいじゃん」）: SFT の STAT6 は内訳を出さず 1 行
    sft_text = ("STAT6 nuclear positive" if V4_LAYOUT else
                f"STAT6 nuclear positive\n{_n(pos.n_slides)} slides\n{n_rep}: pathology report\n{n_rev}: review of the slide\nstained at diagnosis\n"
                f"{n_same}: same patient's earlier\nspecimens positive")
    # paper1/v4（2026-12-05、ken「stat6が施行されて陰性が確認された、でいいじゃん」）: 「記載あり / なし」ではなく、施行して核陰性 / 施行していない
    rec_head, nrec_head = (("STAT6\nperformed\nat diagnosis\nnuclear negative", "STAT6 not\nperformed") if V4_LAYOUT else
                           ("STAT6 recorded\nnuclear negative", "STAT6 not\nrecorded"))
    boxes = [
        (xs, ws, sft_text, SFT_FILL, b_sft, xs),
        (xm - 0.08, 0.15, f"{rec_head}\n{_n(rec.n_slides)} slides\n({_n(rec.n_patients)} patients)", MEN_FILL, b_men, xm - 0.08),
        (xm + 0.08, 0.15, f"{nrec_head}\n{_n(nrec.n_slides)} slides\n({_n(nrec.n_patients)} patients)", MEN_FILL, b_men, xm + 0.08),
    ]
    low = []
    for x, w, text, fill, b_parent, xa in boxes:
        h = (text.count("\n") + 1) * LH + 0.028
        t5, b5 = _box(ax, x, top5 - h / 2, w, text, fill=fill, n_bold=3 if text.startswith("STAT6\nperformed") else 2 if text.startswith("STAT6 not") else 1)
        _arrow(ax, (xa, b_parent), (xa, t5))
        low.append(b5)
    if not V4_LAYOUT:  # v4 では注を出さない（読者に要らない内訳。ken 2026-12-05）
        ax.text(xm, min(low[1:]) - 0.02, f"{both} patients have slides in both groups", ha="center", va="center", fontsize=FONT - 1.5, color="#444444")
    # 判定（2 方向）
    _box(ax, 0.5025, 0.30, 0.985, "Nearest-centroid assignment of each slide, with the other cohort as the reference (both directions)", bold_first=False)
    save(fig, cfg, NAME)
    print(f"  {SITE_DISPLAY[ref]}: {sp(ref, 'listed')} -> {sp(ref, 'cohort')} / {SITE_DISPLAY[oth]}: {sp(oth, 'cohort')}")


if __name__ == "__main__":
    main()
