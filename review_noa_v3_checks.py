"""review_noa_v3_checks.py — paper1/v3 の模擬査読（Neuro-Oncology Advances 役 2 人、2026-12-04）の指摘のうち、
既存の埋め込みと出力だけで答えられる確認。新しい解析はここだけに置く（既存の out/ は書き換えない）。乱数は使わない。

(a) 判定の方法と「SFT 側に割り当てられた髄膜腫」（補正なし、2 方向）。
    最近傍重心法（out/nc/binary/.../original/predictions.csv）と k 近傍法（out/knn/binary/.../original/predictions.csv、k = 1・5・15）の
    スライドごとの割り当てを読み、SFT 側に割り当てられた髄膜腫の枚数と、そのうちの Anaplastic の枚数、サブタイプの内訳を数える。
(b) 患者を単位にした確認（補正なし、最近傍重心法、2 方向）。
    all        … 全標本（既存の値。out/nc の件数と一致することを assert）
    patient    … 患者単位（その患者の標本がすべて正しい側なら正解）
    first_test … 評価側を各患者 1 枚に絞る（基準側の平均は全標本）
    first_both … 基準側の平均も評価側も各患者 1 枚（各患者の最初の標本）
    各患者の最初の標本: 院内は採取日（paper の patho2_cases.xlsx）が最も早いもの、EBRAINS は日付が無いので ID の順で最初のもの。
(c) 尤度比の区間（out/nc/binary/confusion.csv の件数から。5 条件 × 2 方向）。
    対数法（Simel ら 1991）。0 のセルがあるとき（感度が 1 のとき fn = 0）は 4 つのセルに 0.5 を足して区間を求める（点推定は足さない値）。
(d) STAT6 の 2 群（髄膜腫の記載あり・記載なし）の患者の重なりと、患者を単位にした確認（out/stat6/cases.csv、補正なし、EBRAINS の平均）。
    両方の群に標本がある患者の数。各患者 1 枚（最初の標本）に絞ったとき、両方の群に入る患者を除いたときの AUC と Mann–Whitney の p。
(e) 院内の grade の記載の有無をサブタイプ別に（robustness_checks.parse_grade と同じ読み方）。
(f) Supplementary Fig S1d の選び方の母集団（報告書に STAT6 核陽性の記載がある SFT）の距離の差の中央値。

出力 (output_dir/review_noa_v3_checks/):
    sft_side_by_method.csv, patient_level.csv, lr_intervals.csv, stat6_patient_overlap.csv, grade_recorded_by_subtype.csv, misc.csv, summary.md

Usage:
    uv run python review_noa_v3_checks.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from lp_bootstrap import _load_patients
from robustness_checks import paper_root, parse_grade
from utils.loader import load_config, load_data

Z95 = 1.959963984540054


def is_sft(s: pd.Series) -> pd.Series:
    return s.str.contains("sft", case=False) | s.str.contains("solitary", case=False)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p, z = k / n, Z95
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def auc_mw(pos: np.ndarray, neg: np.ndarray) -> float:
    u = mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def lr_ci(tp: int, fn: int, fp: int, tn: int) -> dict:
    """陽性・陰性尤度比と対数法の 95% 区間。0 のセルがあれば 4 つのセルに 0.5 を足して区間を求める。"""
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    lrp = sens / (1 - spec) if spec < 1 else float("inf")
    lrn = (1 - sens) / spec
    add = 0.5 if min(tp, fn, fp, tn) == 0 else 0.0
    a, b, c, d = tp + add, fn + add, fp + add, tn + add
    lp = (a / (a + b)) / (c / (c + d))
    sp = math.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    ln = (b / (a + b)) / (d / (c + d))
    sn = math.sqrt(1 / b - 1 / (a + b) + 1 / d - 1 / (c + d))
    return {"lr_pos": lrp, "lr_pos_lo": lp * math.exp(-Z95 * sp), "lr_pos_hi": lp * math.exp(Z95 * sp),
            "lr_neg": lrn, "lr_neg_lo": ln * math.exp(-Z95 * sn), "lr_neg_hi": ln * math.exp(Z95 * sn),
            "continuity_added": add}


def nc_assign(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """最近傍重心法の距離の差（d(髄膜腫) − d(SFT)。正なら SFT 側）。"""
    Xtr = np.stack(train["embedding"].values)
    s = is_sft(train["subtype"]).to_numpy()
    mu_s, mu_m = Xtr[s].mean(0), Xtr[~s].mean(0)
    Xte = np.stack(test["embedding"].values)
    return np.linalg.norm(Xte - mu_m, axis=1) - np.linalg.norm(Xte - mu_s, axis=1)


def block(df: pd.DataFrame, index: bool = False) -> str:
    return "```\n" + df.to_string(index=index) + "\n```"


def confusion_wide(conf: pd.DataFrame) -> pd.DataFrame:
    """out/nc/binary/confusion.csv（train_source, test_source, variant, true, pred, n の縦持ち）を tp / fn / fp / tn の横持ちに。"""
    rows = []
    for (tr, te, v), g in conf.groupby(["train_source", "test_source", "variant"], sort=False):
        n = {(int(a), int(b)): int(c) for a, b, c in zip(g["true"], g["pred"], g["n"])}
        rows.append({"reference": tr, "test": te, "variant": v, "tp": n.get((1, 1), 0), "fn": n.get((1, 0), 0), "fp": n.get((0, 1), 0), "tn": n.get((0, 0), 0)})
    return pd.DataFrame(rows)


def counts(y: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(((y == 1) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    return tp, fn, fp, tn


def main() -> None:
    cfg = load_config()
    out_root = Path(cfg["output_dir"])
    out = out_root / "review_noa_v3_checks"
    out.mkdir(parents=True, exist_ok=True)
    ref = cfg["reference"]
    oth = next(k for k in cfg["embedding"] if k != ref)
    d0 = load_data(cfg, "original").reset_index(drop=True)
    d0["case_id"] = d0["case_id"].astype(str)
    d0["y"] = is_sft(d0["subtype"]).astype(int)
    d0["patient"] = ""
    for site in (ref, oth):
        m = d0["source"] == site
        d0.loc[m, "patient"] = _load_patients(cfg, site, d0.loc[m, "case_id"]).to_numpy()

    # 各患者の最初の標本
    cases = pd.read_excel(paper_root(cfg) / "patho2_cases.xlsx", dtype={"case_id": str}).set_index("case_id")
    date = pd.to_datetime(cases["採取日"], errors="coerce")
    d0["order"] = d0["case_id"]
    m = d0["source"] == oth
    d0.loc[m, "order"] = (d0.loc[m, "case_id"].map(date).dt.strftime("%Y%m%d").fillna("99999999") + "_" + d0.loc[m, "case_id"]).to_numpy()
    d0["first"] = False
    for site in (ref, oth):
        g = d0[d0["source"] == site].sort_values("order")
        d0.loc[g.groupby("patient").head(1).index, "first"] = True
    n_first = {s: int(d0[(d0["source"] == s) & d0["first"]].shape[0]) for s in (ref, oth)}
    print("  first specimens per patient:", n_first, " missing collection date (in-house):", int(d0.loc[m, "case_id"].map(date).isna().sum()))

    md = ["# review_noa_v3_checks", ""]

    # ── (a) 判定の方法と SFT 側に割り当てられた髄膜腫 ───────────────────────────────────────────
    rows = []
    for tr, te in ((ref, oth), (oth, ref)):
        lab = d0[d0["source"] == te].set_index("case_id")
        nc = pd.read_csv(out_root / "nc" / "binary" / f"trained_by_{tr}" / "original" / "predictions.csv", dtype={"case_id": str}).set_index("case_id")
        kn = pd.read_csv(out_root / "knn" / "binary" / f"trained_by_{tr}" / "original" / "predictions.csv", dtype={"case_id": str}).set_index("case_id")
        assert set(nc.index) == set(lab.index) == set(kn.index)
        for name, pred in (("nearest centroid", nc["pred"]), ("kNN k=1", kn["pred_k1"]), ("kNN k=5", kn["pred_k5"]), ("kNN k=15", kn["pred_k15"])):
            p = pred.reindex(lab.index).astype(int)
            men = lab["y"] == 0
            side = lab[men & (p == 1)]
            ana = lab["subtype"].str.contains("Anaplastic", case=False)
            rows.append({"reference": tr, "test": te, "method": name,
                         "sft_sensitivity": f"{int(((lab['y'] == 1) & (p == 1)).sum())}/{int((lab['y'] == 1).sum())}",
                         "n_meningioma": int(men.sum()), "n_sft_side": len(side),
                         "n_anaplastic": int((men & ana).sum()), "anaplastic_sft_side": int((men & ana & (p == 1)).sum()),
                         "other_sft_side": int((men & ~ana & (p == 1)).sum()),
                         "sft_side_patients": int(side["patient"].nunique()),
                         "subtypes": "; ".join(f"{k.replace(' meningioma', '')} {v}" for k, v in side["subtype"].value_counts().items())})
    A = pd.DataFrame(rows)
    A.to_csv(out / "sft_side_by_method.csv", index=False)
    print(A.to_string(index=False))
    md += ["## (a) SFT 側に割り当てられた髄膜腫（補正なし）", "", block(A), ""]

    # ── (b) 患者を単位にした確認 ─────────────────────────────────────────────────────────────────
    conf = confusion_wide(pd.read_csv(out_root / "nc" / "binary" / "confusion.csv"))
    rows = []
    for tr, te in ((ref, oth), (oth, ref)):
        dtr, dte = d0[d0["source"] == tr], d0[d0["source"] == te]
        variants = {"all": (dtr, dte), "first_test": (dtr, dte[dte["first"]]), "first_both": (dtr[dtr["first"]], dte[dte["first"]])}
        for name, (a, b) in variants.items():
            marg = nc_assign(a, b)
            pred = (marg > 0).astype(int)
            tp, fn, fp, tn = counts(b["y"].to_numpy(), pred)
            if name == "all":
                bb = b.assign(ok=(pred == b["y"].to_numpy()))
                pt = bb.groupby(["patient", "y"])["ok"].all().reset_index()
                assert pt.groupby("patient")["y"].nunique().max() == 1
                ptp, pfn = int(pt[(pt.y == 1) & pt.ok].shape[0]), int(pt[(pt.y == 1) & ~pt.ok].shape[0])
                ptn, pfp = int(pt[(pt.y == 0) & pt.ok].shape[0]), int(pt[(pt.y == 0) & ~pt.ok].shape[0])
                rows.append({"reference": tr, "test": te, "analysis": "patient (all specimens of the patient correct)", "n_train_sft": int(a["y"].sum()),
                             "n_train_men": int((a["y"] == 0).sum()), "tp": ptp, "fn": pfn, "fp": pfp, "tn": ptn})
            rows.append({"reference": tr, "test": te, "analysis": name, "n_train_sft": int(a["y"].sum()), "n_train_men": int((a["y"] == 0).sum()),
                         "tp": tp, "fn": fn, "fp": fp, "tn": tn})
    B = pd.DataFrame(rows)
    for c0, (k, n) in (("sens", ("tp", "fn")), ("spec", ("tn", "fp"))):
        B[c0] = B[k] / (B[k] + B[n])
        ci = [wilson(int(a), int(a + b)) for a, b in zip(B[k], B[n])]
        B[c0 + "_lo"], B[c0 + "_hi"] = [x[0] for x in ci], [x[1] for x in ci]
    B["balanced_accuracy"] = (B["sens"] + B["spec"]) / 2
    # 既存の値との一致
    for tr, te in ((ref, oth), (oth, ref)):
        r = B[(B["reference"] == tr) & (B["analysis"] == "all")].iloc[0]
        c = conf[(conf["reference"] == tr) & (conf["variant"] == "original")].iloc[0]
        assert (int(c["tp"]), int(c["fn"]), int(c["fp"]), int(c["tn"])) == (r.tp, r.fn, r.fp, r.tn), (tr, c.to_dict(), r.to_dict())
    B.to_csv(out / "patient_level.csv", index=False)
    print(B.to_string(index=False))
    md += ["## (b) 患者を単位にした確認（補正なし、最近傍重心法）", "", block(B), ""]

    # ── (c) 尤度比の区間 ─────────────────────────────────────────────────────────────────────────
    rows = []
    for _, c in conf.iterrows():
        rows.append({k: c[k] for k in conf.columns if k not in ("tp", "fn", "fp", "tn")} | {"tp": int(c.tp), "fn": int(c.fn), "fp": int(c.fp), "tn": int(c.tn)}
                    | lr_ci(int(c.tp), int(c.fn), int(c.fp), int(c.tn)))
    C = pd.DataFrame(rows)
    C.to_csv(out / "lr_intervals.csv", index=False)
    print(C.to_string(index=False))
    md += ["## (c) 尤度比の区間（対数法。0 のセルがあるとき 4 セルに 0.5 を足す）", "", block(C), ""]

    # ── (d) STAT6 の 2 群の患者の重なり ──────────────────────────────────────────────────────────
    s = pd.read_csv(out_root / "stat6" / "cases.csv", dtype={"case_id": str})
    s = s[(s["condition"] == "original") & (s["centroid_site"] == ref) & s["group_text"].isin(["Men_STAT6tested", "Men_untested"])].copy()
    info = d0[d0["source"] == oth].set_index("case_id")
    s["patient"] = s["case_id"].map(info["patient"])
    s["first"] = s["case_id"].map(info["first"])
    s["order"] = s["case_id"].map(info["order"])
    s["y"] = (s["group_text"] == "Men_STAT6tested").astype(int)
    assert len(s) == int((info["y"] == 0).sum()) and s["patient"].notna().all()   # 院内の髄膜腫の全部（2026-12-05 に 555 → 559。決め打ちにしない）
    both = s.groupby("patient")["y"].nunique()
    both_pat = set(both[both > 1].index)

    def cmp(dd: pd.DataFrame, name: str) -> dict:
        pos, neg = dd.loc[dd.y == 1, "margin"].to_numpy(), dd.loc[dd.y == 0, "margin"].to_numpy()
        return {"analysis": name, "n_recorded": len(pos), "n_not_recorded": len(neg),
                "patients_recorded": int(dd.loc[dd.y == 1, "patient"].nunique()), "patients_not_recorded": int(dd.loc[dd.y == 0, "patient"].nunique()),
                "median_recorded": float(np.median(pos)), "median_not_recorded": float(np.median(neg)),
                "auc": auc_mw(pos, neg), "mannwhitney_p": float(mannwhitneyu(pos, neg, alternative="two-sided").pvalue)}

    first_men = s.sort_values("order").groupby("patient").head(1)       # 髄膜腫の中での各患者の最初の標本
    D = pd.DataFrame([cmp(s, "all specimens"),
                      cmp(s[~s["patient"].isin(both_pat)], "excluding patients with specimens in both groups"),
                      cmp(first_men, "first specimen per patient")])
    D["patients_in_both_groups"] = len(both_pat)
    D["specimens_of_those_patients"] = int(s["patient"].isin(both_pat).sum())
    D.to_csv(out / "stat6_patient_overlap.csv", index=False)
    print(D.to_string(index=False))
    md += ["## (d) STAT6 の記載あり・なしの髄膜腫の患者の重なり", "", block(D), ""]

    # ── (e) 院内の grade の記載をサブタイプ別に ──────────────────────────────────────────────────
    g = d0[(d0["source"] == oth) & (d0["y"] == 0)].copy()
    g["grade"] = g["case_id"].map(cases["病理組織診断"].map(parse_grade))
    assert g["grade"].notna().all()
    E = g.groupby(["subtype", "grade"]).size().unstack(fill_value=0)
    E["n"] = E.sum(axis=1)
    E = E.sort_values("n", ascending=False)
    E.to_csv(out / "grade_recorded_by_subtype.csv")
    print(E.to_string())
    md += ["## (e) 院内の髄膜腫の grade の記載（サブタイプ別、枚数）", "", block(E, index=True), ""]

    # ── (f) そのほか ─────────────────────────────────────────────────────────────────────────────
    sc = pd.read_csv(out_root / "stat6" / "cases.csv", dtype={"case_id": str})
    sc = sc[(sc["condition"] == "original") & (sc["centroid_site"] == ref)]
    rep = sc[(sc["group_text"] == "SFT_STAT6pos") & (sc["stat6_source"] == "report")]
    assert len(rep) == 20, len(rep)
    allpos = sc[sc["group_text"] == "SFT_STAT6pos"]
    F = pd.DataFrame([{"item": "SFT STAT6 nuclear positive (all), n", "value": len(allpos)},
                      {"item": "SFT STAT6 nuclear positive (all), median margin", "value": float(allpos["margin"].median())},
                      {"item": "SFT STAT6 nuclear positive (report only), n", "value": len(rep)},
                      {"item": "SFT STAT6 nuclear positive (report only), median margin", "value": float(rep["margin"].median())},
                      {"item": "stat6_source values", "value": str(sc["stat6_source"].value_counts(dropna=False).to_dict()) if "stat6_source" in sc.columns else "n/a"}])
    F.to_csv(out / "misc.csv", index=False)
    print(F.to_string(index=False))
    md += ["## (f) そのほか", "", block(F), ""]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
