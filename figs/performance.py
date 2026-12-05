"""施設間の分類性能の表（訓練不要の最近傍重心法、点推定 [95% CI]）。

比率の指標（accuracy・感度・特異度）は n/N [Wilson score 95% CI]（confusion.csv の件数から計算。
患者単位 bootstrap の percentile 区間は 32/32 のような標本で [1.000, 1.000] に退化するため。ken 決定 2026-10-24）。
その他の指標（balanced accuracy・F1・AUC）は点推定 [患者単位 bootstrap 95% CI] のまま。
本文の表として出す版（paper1/v2 の Table 2）では、行の見出しを「基準 → 判定」とし（学習はしていない）、balanced accuracy の区間を
感度と特異度の Wilson の区間から組み立てる（ba_interval。bootstrap の percentile 区間は感度が 22/22 のとき感度の不確かさを含まない。
模擬査読 2026-12-04）。区間が 1 点に潰れた bootstrap の区間は点推定だけを出す。

入力: output_dir/nc/binary/{bootstrap,confusion}.csv  （nc.py）
出力: tables/{table n}_performance.{csv,md}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.performance
"""
from __future__ import annotations

import csv
import math

import pandas as pd

from figs import TABLES, V4_LAYOUT, label
from figs.common import CONDITION_LABELS_JA, CONDITIONS_FIG3, SITE_DISPLAY, config, order_conditions, out_root, table_path

NAME = "performance"
METRIC_JA = {
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced acc.",
    "sensitivity": "感度（SFT）", "specificity": "特異度", "f1_macro": "F1 macro",
    "roc_auc": "ROC AUC", "pr_auc": "PR AUC",
}
VARIANT_JA = CONDITION_LABELS_JA
# 比率として n/N [Wilson 95% CI] で出す指標（残りは点推定 [bootstrap 95% CI]）
PROPORTION_METRICS = ("accuracy", "sensitivity", "specificity")
# 本文の表として出すとき（NAME が figs.TABLES にある版。paper1/v2 の Table 2、2026-12-04）は列を絞り、混同行列から PPV・NPV を足す。
# Supplementary の表として出す版（paper0、paper1/v1）は全指標のまま。
MAIN_COLUMNS = ["Balanced acc.", "感度（SFT）", "特異度", "PPV", "NPV", "ROC AUC"]
# paper1/v4（2026-12-05、ken「table2はコンパクトにして」）: 本文の表は補正なしの 2 行（2 方向）だけ。列は、向きによる違い（特異度と PPV）が
# 一目で分かる最小限にする: 感度、特異度、PPV、balanced accuracy。NPV（感度が 1 なのでどちらも 1）と ROC AUC（どちらも 0.999）は本文の文に、
# 補正を掛けた 4 条件の行は Supplementary Table S1（figs/assignment_checks.py）に置く。
COMPACT_COLUMNS = {"感度（SFT）": "感度（SFT）", "特異度": "特異度", "PPV": "PPV", "Balanced acc.": "Balanced accuracy"}
HEAD_MAIN = "基準 → 判定"   # 平均ベクトルを求めたコホート → 割り当てたコホート（学習はしていない）
Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """二項比率 k/n の Wilson score 区間（連続性補正なし）。k = n でも上限は 1 のまま下限だけ縮む。"""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def proportion_counts(confusion: pd.DataFrame, keys: list[str]) -> dict[tuple, dict[str, tuple[int, int]]]:
    """confusion.csv（true, pred, n の長い形式）から、keys ごとの {metric: (k, N)} を作る。感度は SFT（true = 1）が陽性。"""
    out: dict[tuple, dict[str, tuple[int, int]]] = {}
    for key, g in confusion.groupby(keys, sort=False):
        cm = {(int(t), int(p)): int(n) for t, p, n in zip(g["true"], g["pred"], g["n"])}
        tp, fn = cm.get((1, 1), 0), cm.get((1, 0), 0)
        tn, fp = cm.get((0, 0), 0), cm.get((0, 1), 0)
        out[tuple(key) if isinstance(key, tuple) else (key,)] = {
            "accuracy": (tp + tn, tp + tn + fp + fn), "sensitivity": (tp, tp + fn), "specificity": (tn, tn + fp),
            "ppv": (tp, tp + fp), "npv": (tn, tn + fn)}
    return out


def ba_interval(sens: tuple[int, int], spec: tuple[int, int]) -> tuple[float, float, float]:
    """balanced accuracy と 95% 区間。2 つの独立な割合の和の区間を、成分の Wilson の区間から組み立てる（MOVER）:
    下限 = (p1 + p2 − sqrt((p1 − l1)^2 + (p2 − l2)^2)) / 2、上限 = (p1 + p2 + sqrt((u1 − p1)^2 + (u2 − p2)^2)) / 2。"""
    (k1, n1), (k2, n2) = sens, spec
    p1, p2 = k1 / n1, k2 / n2
    (l1, u1), (l2, u2) = wilson(k1, n1), wilson(k2, n2)
    lo = (p1 + p2 - math.sqrt((p1 - l1) ** 2 + (p2 - l2) ** 2)) / 2
    hi = (p1 + p2 + math.sqrt((u1 - p1) ** 2 + (u2 - p2) ** 2)) / 2
    return (p1 + p2) / 2, lo, min(1.0, hi)


def ba_cell(counts: dict[str, tuple[int, int]], value: float) -> str:
    ba, lo, hi = ba_interval(counts["sensitivity"], counts["specificity"])
    assert abs(ba - value) < 1e-9, (ba, value)
    return f"{ba:.3f} [{lo:.3f}, {hi:.3f}]"


def point_or_interval(r: pd.Series) -> str:
    """点推定 [bootstrap の区間]。区間が 1 点に潰れているときは点推定だけ（区間として読めないため）。"""
    if abs(r["ci_high"] - r["ci_low"]) < 5e-4:
        return f"{r['value']:.3f}"
    return f"{r['value']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"


def count_cell(k: int, n: int) -> str:
    """該当数 / 例数 [Wilson 95% CI]（bootstrap.csv に行の無い PPV・NPV 用）。"""
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{lo:.3f}, {hi:.3f}]"


def format_cell(r: pd.Series, counts: dict[str, tuple[int, int]] | None, revised: bool = False) -> str:
    """bootstrap.csv の 1 行を表のセルにする。比率の指標は n/N [Wilson]、それ以外は点推定 [bootstrap CI]。
    revised（paper1/v2）: balanced accuracy は ba_interval の区間、潰れた bootstrap の区間は点推定だけ。"""
    if counts is not None and r["metric"] in PROPORTION_METRICS:
        k, n = counts[r["metric"]]
        assert abs(k / n - r["value"]) < 1e-9, f"{r['metric']}: {k}/{n} != {r['value']}"
        lo, hi = wilson(k, n)
        return f"{k}/{n} [{lo:.3f}, {hi:.3f}]"
    if revised and counts is not None and r["metric"] == "balanced_accuracy":
        return ba_cell(counts, r["value"])
    if revised:
        return point_or_interval(r)
    return f"{r['value']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    main_table = NAME in TABLES
    compact = main_table and V4_LAYOUT
    bs = pd.read_csv(out_root(cfg) / "nc" / "binary" / "bootstrap.csv")
    counts = proportion_counts(pd.read_csv(out_root(cfg) / "nc" / "binary" / "confusion.csv"),
                               ["train_source", "test_source", "variant"])
    bs = bs[bs["variant"].isin(["original"] if compact else CONDITIONS_FIG3)]  # 本文の 4 条件 ＋ 色正規化（Macenko）。相似変換は Table S3 だけ
    src_rank = {s: i for i, s in enumerate(dict.fromkeys(bs["train_source"]))}
    var_rank = {v: i for i, v in enumerate(order_conditions(bs["variant"].unique()))}
    bs = bs.assign(_s=bs["train_source"].map(src_rank), _v=bs["variant"].map(var_rank)).sort_values(
        ["_s", "_v"], kind="stable").drop(columns=["_s", "_v"])
    n_boot = cfg.get("lp_bootstrap", {}).get("n_boot", 2000)
    head = HEAD_MAIN if main_table else "学習 → 評価"
    records = []
    for (train_src, test_src, variant), g in bs.groupby(["train_source", "test_source", "variant"], sort=False):
        rec = {head: f"{SITE_DISPLAY.get(train_src, train_src)} → {SITE_DISPLAY.get(test_src, test_src)}",
               "補正": VARIANT_JA.get(variant, variant)}
        for _, r in g.iterrows():
            rec[METRIC_JA[r["metric"]]] = format_cell(r, counts[(train_src, test_src, variant)], revised=main_table)
        if main_table:
            c = counts[(train_src, test_src, variant)]
            rec["PPV"], rec["NPV"] = count_cell(*c["ppv"]), count_cell(*c["npv"])
        records.append(rec)
    table = pd.DataFrame(records)
    if compact:
        table = table[[head] + list(COMPACT_COLUMNS)].rename(columns=COMPACT_COLUMNS)
        assert len(table) == 2, table
    elif main_table:
        table = table[[head, "補正"] + MAIN_COLUMNS]
    table.to_csv(table_path(cfg, NAME, ".csv"), index=False, quoting=csv.QUOTE_MINIMAL)

    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    prev = None
    for _, r in table.iterrows():
        cells = [str(r[c]) for c in cols]
        if cells[0] == prev:
            cells[0] = ""
        else:
            prev = cells[0]
        lines.append("| " + " | ".join(cells) + " |")
    if compact:
        lines += ["", ": 施設をまたぐ SFT と髄膜腫の割り当て（最近傍重心法、補正なし）。感度・特異度・PPV は 該当数/枚数 [Wilson score 95% CI]、"
                  "balanced accuracy の区間は感度と特異度の Wilson の区間から合成。補正を掛けた条件は Supplementary Table S1。 {#tbl:performance}"]
        path = table_path(cfg, NAME, ".md")
        path.write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print(f"  saved: {table_path(cfg, NAME, '.csv')} / {path.name}")
        return
    lines += ["", ": 施設間の分類性能（最近傍重心法: 学習施設の SFT・髄膜腫の平均ベクトルのうち近い方に割り当てる。訓練・閾値なし）。"
              + ("感度・特異度・PPV・NPV" if main_table else "accuracy・感度・特異度")
              + "は 該当数/枚数 [Wilson score 95% CI]（スライドを独立とした二項比率の区間）、"
              f"その他は点推定 [95% CI]（テスト側施設の患者単位 bootstrap、{n_boot} 回）。"
              "感度は SFT を陽性とした値。AUC のスコアは d(髄膜腫平均) − d(SFT 平均)。"
              "色正規化（Macenko）= 院内のパッチを Macenko 法で EBRAINS の染色に合わせてから埋め込みを作り直したもの"
              "（GAN と同じ画像レベルの補正）。 {#tbl:performance}"]
    path = table_path(cfg, NAME, ".md")
    path.write_text("\n".join(lines) + "\n")
    print(f"  saved: {table_path(cfg, NAME, '.csv')} / {path.name}")


if __name__ == "__main__":
    main()
