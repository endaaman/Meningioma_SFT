"""paper1/v3 の査読者役（NOA、3 回目）の指摘のうち、既存の出力から計算できる確認。

入力: out/review_noa_v3_checks/lr_intervals.csv（最近傍重心法の混同行列）、out/stat6/cases.csv、
      out/held_out_case/summary.csv、out/harmonization/{metrics,site_null}.csv、out/method_compare/summary.csv
出力: out/review_noa_v3b_checks/
  lr_unified.csv        陽性尤度比。0 のセルがあるとき 4 つのセルに 0.5 を足して、点推定と対数法の区間を同じ値から求める
                        （これまでは点推定だけ足さない値だった。足さない値も列に残す）
  stat6_gap.csv         SFT と、STAT6 の記載がある髄膜腫の距離の差の平均・標準偏差・最小・最大と、2 群の隔たり
                        （AUC が 1.000 で percentile 区間が作れないときの記述）
  excluded_patient.csv  除外した EBRAINS の 1 患者の 3 枚の距離の差（補正なし、2 つのコホートの平均）
  asw_residual.csv      施設の ASW の残存の割合（丸める前の値から。補正なしの条件の偶然のレベルを 0）
新しい解析はしない（既存の値の計算のし直しだけ）。
"""

import math
from pathlib import Path

import pandas as pd

OUT = Path("out/review_noa_v3b_checks")
Z95 = 1.959963984540054


def lr_pos_unified(tp: int, fn: int, fp: int, tn: int) -> dict:
    add = 0.5 if min(tp, fn, fp, tn) == 0 else 0.0
    a, b, c, d = tp + add, fn + add, fp + add, tn + add
    est = (a / (a + b)) / (c / (c + d))
    se = math.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    raw = (tp / (tp + fn)) / (fp / (fp + tn)) if fp else float("inf")
    return {"lr_pos": est, "lr_pos_lo": est * math.exp(-Z95 * se), "lr_pos_hi": est * math.exp(Z95 * se),
            "lr_pos_uncorrected": raw, "continuity_added": add}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    lr = pd.read_csv("out/review_noa_v3_checks/lr_intervals.csv")
    rows = []
    for r in lr.itertuples():
        u = lr_pos_unified(r.tp, r.fn, r.fp, r.tn)
        # 区間はこれまでの出力と同じ値になる（点推定だけが変わる）
        assert abs(u["lr_pos_lo"] - r.lr_pos_lo) < 1e-9 and abs(u["lr_pos_hi"] - r.lr_pos_hi) < 1e-9
        rows.append({"reference": r.reference, "test": r.test, "variant": r.variant,
                     "tp": r.tp, "fn": r.fn, "fp": r.fp, "tn": r.tn, **u})
    pd.DataFrame(rows).to_csv(OUT / "lr_unified.csv", index=False)

    c = pd.read_csv("out/stat6/cases.csv")
    c = c[(c.condition == "original") & (c.centroid_site == "ebrains")]
    g = c.groupby("group_text")["margin"].agg(["size", "mean", "std", "min", "max", "median"]).reset_index()
    sft, men = g[g.group_text == "SFT_STAT6pos"].iloc[0], g[g.group_text == "Men_STAT6tested"].iloc[0]
    g["gap_sft_min_minus_men_recorded_max"] = sft["min"] - men["max"]
    g["mean_diff_over_pooled_sd"] = (sft["mean"] - men["mean"]) / math.sqrt((sft["std"] ** 2 + men["std"] ** 2) / 2)
    g.to_csv(OUT / "stat6_gap.csv", index=False)

    h = pd.read_csv("out/held_out_case/summary.csv")
    h = h[(h.aggregator == "titan") & (h.condition == "original")][
        ["centroid_site", "diagnosis", "d_sft", "d_men", "margin", "assigned", "nearest_subtypes"]]
    h.to_csv(OUT / "excluded_patient.csv", index=False)  # スライドの ID は出さない

    null = pd.read_csv("out/harmonization/site_null.csv")
    chance = float(null[(null.state == "original") & (null.null == "within_subtype")
                        & (null.metric == "asw_batch")]["null_mean"].iloc[0])
    m = pd.read_csv("out/harmonization/metrics.csv").set_index("state")["asw_batch"].to_dict()
    mc = pd.read_csv("out/method_compare/summary.csv").set_index("variant")["asw_batch"].to_dict()
    m["macenko"] = mc["macenko"]
    base = m["original"]
    res = [{"state": k, "asw_site": v, "chance_original": chance, "residual": (v - chance) / (base - chance)}
           for k, v in m.items()]
    pd.DataFrame(res).to_csv(OUT / "asw_residual.csv", index=False)

    with open(OUT / "summary.md", "w") as f:
        f.write("# review_noa_v3b_checks（既存の出力からの計算のし直し）\n\n```\n")
        f.write(pd.DataFrame(rows).query("variant == 'original'").to_string(index=False) + "\n\n")
        f.write(g.to_string(index=False) + "\n\n")
        f.write(h.to_string(index=False) + "\n\n")
        f.write(pd.DataFrame(res).to_string(index=False) + "\n```\n")
    print(open(OUT / "summary.md").read())


if __name__ == "__main__":
    main()
