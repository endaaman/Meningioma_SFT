"""STAT6 を染めた集団の中での SFT 対 髄膜腫の分離の表（Supplementary）。

院内で STAT6 を染めた症例（SFT 核陽性 対 STAT6 の記載がある髄膜腫 = 実際に鑑別が問題になった集団）と院内の全例について、
EBRAINS の SFT・髄膜腫の平均までの距離の差（stat6_groups と同じ値。> 0 で SFT 側）で SFT と髄膜腫を分けたときの
ROC AUC、感度、特異度、PPV、NPV を条件ごとに並べる。逆向き（院内の平均で EBRAINS を判定）の PPV・NPV と、
STAT6 の記載がある髄膜腫 対 記載の無い髄膜腫を同じ値で見分ける AUC（全体、サブタイプで層別）も同じ表に置く。
数字はすべて stat6_within_stained.py の出力から取り、ここでは計算しない（割り算と書式だけ）。

入力: output_dir/stat6_within_stained/{populations.csv, ppv_npv_confusion.csv, stained_vs_unstained.csv}
出力: tables/{table S n}_stat6_separation.{csv,md}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.stat6_separation
"""
from __future__ import annotations

import math

import pandas as pd

from figs import VERSION, label
from figs.common import CONDITION_LABELS_JA, config, out_root, table_path
from utils.display import CONDITIONS_FIG3

NAME = "stat6_separation"
Z95 = 1.959963984540054
DASH = "—"
# populations.csv の population → 表の行の名前（例数は CSV から入れる）
# 2026-12-04: 院内は 1 行 = 1 枚の標本（同じ患者の再発の標本を含む）なので、「例」ではなく枚数と患者数で書く（患者数は populations.csv に列があるときだけ）
POPS = [("stained", "院内、STAT6 の記載がある標本: SFT（STAT6 核陽性）{p} 枚{pp} 対 髄膜腫（STAT6 記載あり、核陰性）{n} 枚{np}"),
        ("all", "院内、全標本: SFT {p} 枚{pp} 対 髄膜腫 {n} 枚{np}")]
REVERSE = "In-house → EBRAINS"   # ppv_npv_confusion.csv の direction（院内の平均で EBRAINS を判定）
REVERSE_JA = "逆向き（院内の平均で EBRAINS を判定）: SFT {p} 枚 対 髄膜腫 {n} 枚"
MEN_JA = "院内の髄膜腫: STAT6 記載あり {p} 枚{pp} 対 記載なし {n} 枚{np}（記載ありを陽性）"


def wilson(k: int, n: int) -> tuple[float, float]:
    p = k / n
    d = 1 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def frac(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def pts(r: pd.Series, col: str) -> str:
    """患者数の添え書き（列があるときだけ）。"""
    return f"（{int(r[col])} 患者）" if col in r.index and pd.notna(r[col]) else ""


def auc(v: float, lo: float, hi: float) -> str:
    if v > 1 - 1e-12 and hi - lo < 5e-4:   # 2 群が重ならないとき、ブートストラップの区間は 1 点に潰れて区間として読めない
        return "1.000（重なりなし）"
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    root = out_root(cfg) / "stat6_within_stained"
    pops = pd.read_csv(root / "populations.csv", float_precision="round_trip").set_index(["population", "condition"])
    conf = pd.read_csv(root / "ppv_npv_confusion.csv", float_precision="round_trip").set_index(["direction", "condition"])
    men = pd.read_csv(root / "stained_vs_unstained.csv", float_precision="round_trip").set_index("condition")
    conds = [c for c in CONDITIONS_FIG3 if c in men.index]

    cols = ["集団", "条件", "AUC [95% 区間]", "サブタイプで層別した AUC [95% 区間]", "感度", "特異度", "PPV", "NPV",
            "SFT を 1 枚も見逃さない閾値で髄膜腫側に置けた髄膜腫"]
    records = []
    for pop, ja in POPS:
        for c in conds:
            r = pops.loc[(pop, c)]
            tp, fn, tn, fp, n_men = (int(r[k]) for k in ("tp", "fn", "tn", "fp", "n_men"))
            assert tp + fn == int(r["n_sft"]) and tn + fp == n_men
            records.append({"集団": ja.format(p=int(r["n_sft"]), n=n_men, pp=pts(r, "n_sft_patients"), np=pts(r, "n_men_patients")),
                            "条件": CONDITION_LABELS_JA[c],
                            cols[2]: auc(r["auc"], r["auc_lo"], r["auc_hi"]), cols[3]: DASH,
                            "感度": frac(tp, tp + fn), "特異度": frac(tn, tn + fp),
                            "PPV": frac(tp, tp + fp), "NPV": frac(tn, tn + fn),
                            cols[8]: frac(int(r["men_below_thr_sens100"]), n_men)})
    for c in conds:
        r = conf.loc[(REVERSE, c)]
        tp, fn, tn, fp = (int(r[k]) for k in ("tp", "fn", "tn", "fp"))
        records.append({"集団": REVERSE_JA.format(p=tp + fn, n=tn + fp), "条件": CONDITION_LABELS_JA[c],
                        cols[2]: DASH, cols[3]: DASH, "感度": frac(tp, tp + fn), "特異度": frac(tn, tn + fp),
                        "PPV": frac(tp, tp + fp), "NPV": frac(tn, tn + fn), cols[8]: DASH})
    for c in conds:
        r = men.loc[c]
        records.append({"集団": MEN_JA.format(p=int(r["n_tested"]), n=int(r["n_untested"]), pp=pts(r, "n_tested_patients"),
                                              np=pts(r, "n_untested_patients")), "条件": CONDITION_LABELS_JA[c],
                        cols[2]: auc(r["auc"], r["auc_lo"], r["auc_hi"]),
                        cols[3]: auc(r["auc_stratified"], r["auc_stratified_lo"], r["auc_stratified_hi"]),
                        "感度": DASH, "特異度": DASH, "PPV": DASH, "NPV": DASH, cols[8]: DASH})
    table = pd.DataFrame(records, columns=cols)
    table.to_csv(table_path(cfg, NAME, ".csv"), index=False)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    prev = None
    for _, r in table.iterrows():
        cells = [str(r[c]) for c in cols]
        if VERSION == "paper1/v3" and cells[0] == prev:   # 模擬査読（v3）: 同じ集団の名前の繰り返しを空欄にする（csv はそのまま）
            cells[0] = ""
        else:
            prev = cells[0]
        lines.append("| " + " | ".join(cells) + " |")
    n_sub = int(men.loc[conds[0], "n_subtypes_used"])
    lines += ["", ": STAT6 の記載がある標本の中での SFT と髄膜腫の分離。"
              "院内の各スライドの値は、EBRAINS の髄膜腫の平均までの距離から SFT の平均までの距離を引いたもの（正なら SFT 側。Supplementary Table S3 と同じ値）。"
              "感度、特異度、PPV、NPV は SFT を陽性とし、値が正のスライドを SFT と判定したときの該当数 / 枚数 [Wilson の 95% 区間]。"
              "AUC の区間は患者を単位としたブートストラップ（1,000 回、群の中で患者を復元抽出）。"
              "最後の列は、SFT の値の最小値を閾値にしたとき（SFT を 1 枚も見逃さない）に髄膜腫側に置けた髄膜腫の数で、閾値を同じデータから選んでいるので楽観的な値である。"
              "逆向きは院内の SFT・髄膜腫の平均で EBRAINS のスライドを判定したもので、AUC は Supplementary Table S1 に示す。"
              "髄膜腫の 2 群の行は、STAT6 の記載がある髄膜腫と記載の無い髄膜腫を同じ値で見分けたときの AUC（0.5 で区別なし）。"
              f"サブタイプで層別した AUC は、同じサブタイプの中の（記載あり、記載なし）の組だけで数えた一致の割合で、両方の群に 1 枚以上あるサブタイプ（{n_sub}）を用いた"
              "（区間はサブタイプと群の中で患者を復元抽出）。 {#tbl:stat6_separation}"]
    path = table_path(cfg, NAME, ".md")
    path.write_text("\n".join(lines) + "\n")
    print(f"  saved: {table_path(cfg, NAME, '.csv')} / {path.name}")


if __name__ == "__main__":
    main()
