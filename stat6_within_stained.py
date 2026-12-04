"""stat6_within_stained.py — 院内で STAT6 を染めた症例（実際に鑑別が問題になった集団）の中で、埋め込みが SFT と髄膜腫を分けられるか。

出力を足すだけの解析（TITAN、2026-12-03）。群とスコアは既存の stat6_case.py の出力（out/stat6/cases.csv）をそのまま使う:
    群   = group_text（レポート文の読み）。SFT_STAT6pos（SFT、STAT6 核陽性）、Men_STAT6tested（STAT6 の記載がある髄膜腫）、
           Men_untested（記載が無い髄膜腫）、ほかに SFT_untested
    スコア = margin = d(EBRAINS の髄膜腫の重心) − d(EBRAINS の SFT の重心)（centroid_site = ebrains、院内のラベルを使わない）。> 0 で SFT
    条件 = 補正なし / Macenko / GAN / ComBat / 平行移動（stat6_case.py と同じ 5 つ）
最初に、点推定が既存の出力（out/stat6/summary.csv の SFT 割り当て n/N と、髄膜腫の 2 群の距離差の中央値）と一致することを確かめる。

出す数字:
1. 染めた集団（SFT 核陽性 対 記載のある髄膜腫。2026-12-05 から 49 枚。SFT の例数は cases.csv から。2026-12-04 から 21 = 報告書の記載 20 ＋ 標本の見直し 1）の ROC AUC と 95% 区間（患者単位のブートストラップ 1,000 回、群の中で患者を復元抽出、seed 42。
   患者は label.patho2.patient の対応表。2026-12-04 から。それまでは 1 標本 = 1 患者として抽出していた）
2. 最近傍重心の判定（margin > 0 で SFT）の感度・特異度・PPV・NPV と件数（Wilson 95% 区間）
3. 閾値を動かしたとき: SFT を 1 例も見逃さない最大の閾値（= SFT の最小の margin。margin ≥ 閾値で SFT）で髄膜腫側に置ける髄膜腫の数
   （= 感度 100% での特異度）、感度 95%（SFT の見逃しを floor(0.05 n) 例まで許す）でも同じ
4. 比較: 院内の全例（SFT 22 対 髄膜腫 559）、記載の無い髄膜腫 510 対 SFT 核陽性
5. 参考: 記載のある髄膜腫 49 対 記載の無い髄膜腫 510 を margin で見分ける AUC（記載ありを陽性、margin が大きいほど SFT 寄り）と区間。
   サブタイプで層別した AUC = 同じサブタイプの中の（記載あり, 記載なし）の組だけで数えた一致の割合
   = Σ_s n_t,s · n_u,s · AUC_s / Σ_s n_t,s · n_u,s（組の数で重み付けしたサブタイプごとの AUC の平均。記載あり・なしが両方 1 例以上いるサブタイプ）。
   区間はサブタイプ × 群の中で患者を復元抽出（1,000 回）
6. 既存の混同行列（out/nc/binary/confusion.csv = v3 Fig 6・Table S4 の元）から、条件 × 方向ごとの PPV・NPV（SFT を陽性、Wilson 区間）

出力: output_dir/stat6_within_stained/{populations.csv, stained_vs_unstained.csv, stained_vs_unstained_by_subtype.csv, ppv_npv_confusion.csv,
      summary.md}（症例番号は出さない）

Usage:
    uv run python stat6_within_stained.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lp_bootstrap import _load_patients
from utils.display import CONDITION_LABELS, CONDITIONS_FIG3
from utils.loader import load_config

N_BOOT = 1000
Z95 = 1.959963984540054
# 見出しの例数は cases.csv から入れる（{p} = SFT の例数、{n} = 髄膜腫の例数）。SFT_STAT6pos には、報告書に記載は無いが
# 診断時に染めた標本を著者が見直して核陽性を確かめた例（data/patho2/stat6_review.csv）を含む。
POPS = [("stained", "SFT STAT6+ ({p}) vs meningioma, STAT6 recorded ({n})", ["SFT_STAT6pos"], ["Men_STAT6tested"]),
        ("all", "All in-house: SFT ({p}) vs meningioma ({n})", ["SFT_STAT6pos", "SFT_untested", "SFT_STAT6neg"], ["Men_STAT6tested", "Men_untested"]),
        ("unstained", "SFT STAT6+ ({p}) vs meningioma, no STAT6 record ({n})", ["SFT_STAT6pos"], ["Men_untested"])]


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def frac(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]" if n else "—"


def by_patient(values: np.ndarray, patients: np.ndarray) -> list[np.ndarray]:
    """患者ごとの値の配列のリスト（患者を単位に復元抽出するため。院内は同じ患者の再発の標本を含む）。"""
    return [values[patients == p] for p in pd.unique(patients)]


def draw(clusters: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """患者を同数だけ復元抽出して、その患者の標本の値を全部つなぐ。"""
    return np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])


def boot_auc(pos: list[np.ndarray], neg: list[np.ndarray], rng: np.random.Generator) -> tuple[float, float]:
    """pos / neg は by_patient の出力。群の中で患者を復元抽出する。"""
    v = np.empty(N_BOOT)
    for b in range(N_BOOT):
        p, n = draw(pos, rng), draw(neg, rng)
        v[b] = roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def threshold_spec(pos: np.ndarray, neg: np.ndarray, miss: int) -> tuple[float, int]:
    """SFT（pos）の見逃しを miss 例まで許す最大の閾値（margin ≥ 閾値で SFT）と、そのとき髄膜腫側（margin < 閾値）に置ける髄膜腫の数。"""
    t = float(np.sort(pos)[miss])
    return t, int((neg < t).sum())


def main() -> None:
    cfg = load_config()
    out_root = Path(cfg["output_dir"])
    out = out_root / "stat6_within_stained"
    out.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(out_root / "stat6" / "cases.csv")
    c = c[c["centroid_site"] == "ebrains"].copy()
    # 患者（label.patho2.patient の対応表。無ければ 1 標本 = 1 患者）。区間は患者を単位に出す
    c["patient"] = _load_patients(cfg, cfg.get("stat6", {}).get("site", "patho2"), c["case_id"].astype(str)).to_numpy()
    summ = pd.read_csv(out_root / "stat6" / "summary.csv")
    summ = summ[(summ["grouping"] == "text") & (summ["centroid_site"] == "ebrains")].set_index(["group", "condition"])

    # 既存の出力との一致（SFT 割り当て n/N、髄膜腫 2 群の margin の中央値）
    for cond in CONDITIONS_FIG3:
        d = c[c["condition"] == cond]
        for g, r in summ.xs(cond, level="condition").iterrows():
            m = d.loc[d["group_text"] == g, "margin"]
            assert len(m) == r["n"] and int((m > 0).sum()) == r["n_sft_assigned"], (cond, g)
            assert np.isclose(m.median(), r["median"], atol=1e-9), (cond, g)
    o = summ.xs("original", level="condition")
    # 本文の「−4.9 対 −6.1」: 既存の値は −4.932 と −6.048（−6.048 は 2 桁で −6.05、それを 1 桁に丸めると −6.1。1 回で丸めると −6.0）
    assert abs(o.loc["Men_STAT6tested", "median"] + 4.9) < 0.05 and abs(o.loc["Men_untested", "median"] + 6.1) < 0.06
    print("  point check vs out/stat6/summary.csv: ok")

    rows = []
    for cond in CONDITIONS_FIG3:
        d = c[c["condition"] == cond]
        for key, label, pos_g, neg_g in POPS:
            dp, dn = d[d["group_text"].isin(pos_g)], d[d["group_text"].isin(neg_g)]
            pos, neg = dp["margin"].to_numpy(), dn["margin"].to_numpy()
            rng = np.random.default_rng(42)
            auc = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
            lo, hi = boot_auc(by_patient(pos, dp["patient"].to_numpy()), by_patient(neg, dn["patient"].to_numpy()), rng)
            # 患者単位: その患者の標本がすべて正しい側に割り当てられた患者の数
            sft_pt = dp.groupby("patient")["margin"].agg(lambda m: bool((m > 0).all()))
            men_pt = dn.groupby("patient")["margin"].agg(lambda m: bool((m <= 0).all()))
            tp, fn = int((pos > 0).sum()), int((pos <= 0).sum())
            tn, fp = int((neg <= 0).sum()), int((neg > 0).sum())
            t100, spec100 = threshold_spec(pos, neg, 0)
            miss95 = int(math.floor(0.05 * len(pos)))
            t95, spec95 = threshold_spec(pos, neg, miss95)
            rows.append({"condition": cond, "population": key, "label": label.format(p=len(pos), n=len(neg)), "n_sft": len(pos), "n_men": len(neg),
                         "n_sft_patients": len(sft_pt), "n_men_patients": len(men_pt),
                         "sft_patients_all_sft_side": int(sft_pt.sum()), "men_patients_all_men_side": int(men_pt.sum()),
                         "auc": auc, "auc_lo": lo, "auc_hi": hi, "tp": tp, "fn": fn, "tn": tn, "fp": fp,
                         "sensitivity": tp / len(pos), "specificity": tn / len(neg),
                         "ppv": tp / (tp + fp) if tp + fp else np.nan, "npv": tn / (tn + fn) if tn + fn else np.nan,
                         "thr_sens100": t100, "men_below_thr_sens100": spec100, "spec_at_sens100": spec100 / len(neg),
                         "sft_missed_allowed_sens95": miss95, "thr_sens95": t95, "men_below_thr_sens95": spec95,
                         "spec_at_sens95": spec95 / len(neg)})
    P = pd.DataFrame(rows)
    P.to_csv(out / "populations.csv", index=False)

    # 5. 記載のある髄膜腫 48 対 記載なし 507
    srows, brows = [], []
    for cond in CONDITIONS_FIG3:
        d = c[(c["condition"] == cond) & c["group_text"].isin(["Men_STAT6tested", "Men_untested"])].copy()
        d["y"] = (d["group_text"] == "Men_STAT6tested").astype(int)
        auc = roc_auc_score(d["y"], d["margin"])
        rng = np.random.default_rng(42)
        lo, hi = boot_auc(by_patient(d.loc[d["y"] == 1, "margin"].to_numpy(), d.loc[d["y"] == 1, "patient"].to_numpy()),
                          by_patient(d.loc[d["y"] == 0, "margin"].to_numpy(), d.loc[d["y"] == 0, "patient"].to_numpy()), rng)
        subs = [s for s, g in d.groupby("subtype") if g["y"].sum() >= 1 and (g["y"] == 0).sum() >= 1]

        def strat(dd: pd.DataFrame) -> float:
            num = den = 0.0
            for s in subs:
                g = dd[dd["subtype"] == s]
                nt, nu = int(g["y"].sum()), int((g["y"] == 0).sum())
                if nt and nu:
                    num += nt * nu * roc_auc_score(g["y"], g["margin"])
                    den += nt * nu
            return num / den
        sa = strat(d)
        groups = {(s, y): d[(d["subtype"] == s) & (d["y"] == y)] for s in subs for y in (0, 1)}
        # サブタイプ × 群の中で患者を復元抽出（clusters = 各層の、患者ごとの行の位置）
        clusters = [by_patient(np.arange(len(g)), g["patient"].to_numpy()) for g in groups.values()]
        v = np.empty(N_BOOT)
        rng = np.random.default_rng(42)
        for b in range(N_BOOT):
            v[b] = strat(pd.concat([g.iloc[draw(cl, rng)] for g, cl in zip(groups.values(), clusters)]))
        srows.append({"condition": cond, "n_tested": int(d["y"].sum()), "n_untested": int((d["y"] == 0).sum()),
                      "n_tested_patients": int(d.loc[d["y"] == 1, "patient"].nunique()),
                      "n_untested_patients": int(d.loc[d["y"] == 0, "patient"].nunique()), "auc": auc, "auc_lo": lo,
                      "auc_hi": hi, "auc_stratified": sa, "auc_stratified_lo": float(np.quantile(v, 0.025)),
                      "auc_stratified_hi": float(np.quantile(v, 0.975)), "n_subtypes_used": len(subs),
                      "n_tested_in_used_subtypes": int(d[d["subtype"].isin(subs)]["y"].sum())})
        for s in subs:
            g = d[d["subtype"] == s]
            brows.append({"condition": cond, "subtype": s, "n_tested": int(g["y"].sum()), "n_untested": int((g["y"] == 0).sum()),
                          "auc": roc_auc_score(g["y"], g["margin"])})
    S = pd.DataFrame(srows)
    S.to_csv(out / "stained_vs_unstained.csv", index=False)
    pd.DataFrame(brows).to_csv(out / "stained_vs_unstained_by_subtype.csv", index=False)

    # 6. 既存の混同行列の PPV・NPV
    cm = pd.read_csv(out_root / "nc" / "binary" / "confusion.csv")
    crows = []
    for (tr, te, v), g in cm.groupby(["train_source", "test_source", "variant"], sort=False):
        if v not in CONDITIONS_FIG3:
            continue
        m = {(int(t), int(p)): int(n) for t, p, n in zip(g["true"], g["pred"], g["n"])}
        tp, fn, tn, fp = m.get((1, 1), 0), m.get((1, 0), 0), m.get((0, 0), 0), m.get((0, 1), 0)
        crows.append({"direction": f"{'EBRAINS' if tr == 'ebrains' else 'In-house'} → {'EBRAINS' if te == 'ebrains' else 'In-house'}",
                      "condition": v, "tp": tp, "fn": fn, "tn": tn, "fp": fp, "ppv": tp / (tp + fp), "npv": tn / (tn + fn),
                      "ppv_ci": wilson(tp, tp + fp), "npv_ci": wilson(tn, tn + fn)})
    C = pd.DataFrame(crows)
    C["order"] = C["condition"].map({k: i for i, k in enumerate(CONDITIONS_FIG3)})
    C = C.sort_values(["direction", "order"]).drop(columns="order")
    C.to_csv(out / "ppv_npv_confusion.csv", index=False)

    # 見逃した SFT がどの群にいるか（症例番号は出さない）
    d0 = c[c["condition"] == "original"]
    missed = d0[d0["group_text"].str.startswith("SFT") & (d0["margin"] <= 0)]["group_text"].value_counts().to_dict()
    write_md(out, P, S, pd.DataFrame(brows), C, missed)
    print(P[P["condition"] == "original"].round(3).drop(columns=["label"]).to_string(index=False))
    print(S.round(3).to_string(index=False))
    print("missed SFT (original):", missed)
    print(f"saved: {out}")


def write_md(out: Path, P: pd.DataFrame, S: pd.DataFrame, B: pd.DataFrame, C: pd.DataFrame, missed: dict) -> None:
    L = ["# STAT6 を染めた症例の中での SFT 対 髄膜腫（stat6_within_stained.py）", "",
         "スコア = d(EBRAINS 髄膜腫重心) − d(EBRAINS SFT 重心)（> 0 で SFT）。群はレポート文の読み（group_text）。区間: AUC は症例単位のブートストラップ"
         " 1,000 回（seed 42）、比率は Wilson。", ""]
    for key, _, _, _ in POPS:
        L += [f"## {P[P['population'] == key]['label'].iloc[0]}", "", "| 条件 | AUC [95%] | 感度 | 特異度 | PPV | NPV | 感度 100% の閾値で髄膜腫側 | 感度 95% の閾値で髄膜腫側 |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in P[P["population"] == key].iterrows():
            L.append(f"| {CONDITION_LABELS[r.condition]} | {r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}] | {frac(r.tp, r.n_sft)} | {frac(r.tn, r.n_men)} | "
                     f"{frac(r.tp, r.tp + r.fp)} | {frac(r.tn, r.tn + r.fn)} | {frac(r.men_below_thr_sens100, r.n_men)} (閾値 {r.thr_sens100:.2f}) | "
                     f"{frac(r.men_below_thr_sens95, r.n_men)} (閾値 {r.thr_sens95:.2f}、見逃し {r.sft_missed_allowed_sens95} 例まで) |")
        L.append("")
    L += [f"## 参考: STAT6 の記載がある髄膜腫 {int(S['n_tested'].iloc[0])} 対 記載なし {int(S['n_untested'].iloc[0])}（margin が大きいほど SFT 寄り、記載ありを陽性）", "",
          "| 条件 | AUC [95%] | サブタイプで層別した AUC [95%] | 使ったサブタイプ | その中の記載あり |", "|---|---|---|---|---|"]
    for r in S.itertuples():
        L.append(f"| {CONDITION_LABELS[r.condition]} | {r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}] | {r.auc_stratified:.3f} [{r.auc_stratified_lo:.3f}, "
                 f"{r.auc_stratified_hi:.3f}] | {r.n_subtypes_used} | {r.n_tested_in_used_subtypes} |")
    L += ["", "層別した AUC = 同じサブタイプの中の（記載あり, 記載なし）の組だけで数えた一致の割合（= サブタイプごとの AUC を組の数 n_t·n_u で重み付けた平均）。"
          "区間はサブタイプ × 群の中で症例を復元抽出。", "", "サブタイプごと（補正なし）:", "", "| サブタイプ | 記載あり | 記載なし | AUC |", "|---|---|---|---|"]
    for r in B[B["condition"] == "original"].itertuples():
        L.append(f"| {r.subtype} | {r.n_tested} | {r.n_untested} | {r.auc:.3f} |")
    L += ["", "## 既存の混同行列（out/nc/binary/confusion.csv、SFT を陽性）の PPV・NPV", "", "| 方向 | 条件 | PPV | NPV |", "|---|---|---|---|"]
    for r in C.itertuples():
        L.append(f"| {r.direction} | {CONDITION_LABELS[r.condition]} | {frac(r.tp, r.tp + r.fp)} | {frac(r.tn, r.tn + r.fn)} |")
    L += ["", f"補正なしで髄膜腫側に判定された SFT の群: {missed}（症例番号は出さない）"]
    (out / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
