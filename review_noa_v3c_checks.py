"""paper1/v3 の査読者役（NOA）が繰り返し挙げた指摘への確認（2026-12-04）。図表（figs/）はここの出力を読むだけ。

1. 除外した EBRAINS の 1 患者（SFT 2 枚と Atypical meningioma 1 枚）をコホートに含めた場合の最近傍重心法（補正なし、2 方向）
     院内 → EBRAINS: 院内の平均はそのまま。評価する EBRAINS に 3 枚を足す
     EBRAINS → 院内: EBRAINS の SFT・髄膜腫の平均を 3 枚を含めて求め直し、院内を判定する
   3 枚の埋め込みは held_out_case.py と同じ読み方（original の h5 から直接。NFS は読むだけ）。
2. パッチ埋め込みの単純平均（meanpool.py。nc.py --aggregator mean の出力）で SFT 側に割り当てられた髄膜腫の数と Anaplastic の数、
   TITAN で SFT 側に割り当てられた髄膜腫との重なり（補正なしと平行移動）。判定は nc.py の出力そのまま（ここでは数えるだけ）。
3. コホートの流れ図（figs/cohort_flow.py）の箱の数。EBRAINS は公開の注釈と除外の記録、院内は脳腫瘍の診断記録の一覧（WSI のある検体）と
   コホートのラベル、患者の対応表、STAT6 の群から数える。
4. 院内の症例の集め方の記述に使う数（依頼元の施設の数、採取の方法、診断の年）。paper1/patho2_cases.xlsx（Sync、git 外）から数だけを出す
   （施設名・症例番号は出力しない）。
5. 尤度比（2026-12-05、4 回目の査読者役 B の指摘）。最近傍重心法の混同行列（out/nc/binary/confusion.csv）から、
     陽性尤度比 = 感度 / (1 − 特異度): 0.5 を足さない点推定と対数法の 95% 区間。偽陽性が 0 でなければ有限なので補正は要らない
       （0 なのは偽陰性で、標準誤差 √(1/TP − 1/(TP+FN) + 1/FP − 1/(FP+TN)) もそのまま計算できる）。
       偽陽性か真陽性が 0 の行は値を出さない。
     陰性尤度比 = (1 − 感度) / 特異度: 偽陰性が 0 のとき点推定は 0。区間は 4 つのセルに 0.5 を足した対数法の 95% 区間。
   これまで: review_noa_v3_checks.py（区間だけ 0.5 を足す）→ review_noa_v3b_checks.py（点推定も 0.5 を足す）。原稿が引くのはここの値。

出力: out/review_noa_v3c_checks/
  excluded_patient_included.csv   方向ごとの tp / fn / fp / tn（除外した患者を含めない値 = いまのコホートの値も並べる）
  meanpool_sft_side.csv           集約の方法 × 方向 × 条件の混同行列、SFT 側の髄膜腫（うち Anaplastic）、TITAN との重なり
  cohort_flow.csv                 site, step, key, n_slides, n_patients
  inhouse_collection.csv          item, value
  likelihood_ratios.csv           方向 × 条件の tp / fn / fp / tn、陽性尤度比（補正なし）と区間、陰性尤度比と区間（0 のセルがあれば 0.5 を足す）
  summary.md

Usage:
    uv run python review_noa_v3c_checks.py
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from held_out_case import held_out_cases, load_held_out
from utils.loader import load_config, load_data

OUT = Path("out/review_noa_v3c_checks")
COND = "original"


def _is_sft(s: pd.Series) -> np.ndarray:
    return s.str.contains("sft", case=False).to_numpy()


def _assign(Z_ref: np.ndarray, y_ref: np.ndarray, Z_te: np.ndarray) -> np.ndarray:
    """最近傍重心法（nc.py と同じ）: 距離の差 d(髄膜腫) − d(SFT)。正なら SFT 側。"""
    c_men, c_sft = Z_ref[y_ref == 0].mean(0), Z_ref[y_ref == 1].mean(0)
    return np.linalg.norm(Z_te - c_men, axis=1) - np.linalg.norm(Z_te - c_sft, axis=1)


def _confusion(y: np.ndarray, margin: np.ndarray, subtype: np.ndarray | None = None) -> dict:
    p = margin > 0
    out = {"tp": int((p & (y == 1)).sum()), "fn": int((~p & (y == 1)).sum()), "fp": int((p & (y == 0)).sum()), "tn": int((~p & (y == 0)).sum())}
    if subtype is not None:   # SFT 側に割り当てられた髄膜腫のサブタイプ別の数
        out["fp_subtypes"] = "; ".join(f"{k} {n}" for k, n in pd.Series(subtype[p & (y == 0)]).value_counts().items())
    return out


def excluded_patient_included(cfg: dict) -> pd.DataFrame:
    ref = cfg["reference"]
    oth = next(s for s in cfg["embedding"] if s != ref)
    d = load_data(cfg, COND).sort_values(["source", "case_id"]).reset_index(drop=True)
    Z = np.stack(d["embedding"].values).astype(np.float64)
    y = _is_sft(d["subtype"]).astype(int)
    src = d["source"].to_numpy()
    sub = d["subtype"].to_numpy()
    held = load_held_out(cfg, held_out_cases(cfg), "titan")
    assert len(held) == 3 and set(held["site"]) == {ref}, "除外した 1 患者の 3 枚が読めない"
    H = np.stack(held["embedding"].values).astype(np.float64)
    yh = _is_sft(held["diagnosis"]).astype(int)
    assert yh.sum() == 2
    rows = []
    for name, (Zr, yr_, Zt, yt, st) in {
        f"{ref} -> {oth}": (Z[src == ref], y[src == ref], Z[src == oth], y[src == oth], sub[src == oth]),
        f"{oth} -> {ref}": (Z[src == oth], y[src == oth], Z[src == ref], y[src == ref], sub[src == ref]),
    }.items():
        rows.append({"direction": name, "cohort": "as analysed", "n_ref": len(Zr), "n_test": len(Zt), **_confusion(yt, _assign(Zr, yr_, Zt), st)})
    # EBRAINS → 院内: 平均を 3 枚込みで求め直す
    Zr, yr_ = np.vstack([Z[src == ref], H]), np.concatenate([y[src == ref], yh])
    m = _assign(Zr, yr_, Z[src == oth])
    base = _assign(Z[src == ref], y[src == ref], Z[src == oth])
    rows.append({"direction": f"{ref} -> {oth}", "cohort": "excluded patient included", "n_ref": len(Zr), "n_test": int((src == oth).sum()),
                 **_confusion(y[src == oth], m, sub[src == oth]), "n_assignment_changed": int(((m > 0) != (base > 0)).sum()),
                 "max_abs_margin_change": float(np.abs(m - base).max())})
    # 院内 → EBRAINS: 評価側に 3 枚を足す
    Zt, yt = np.vstack([Z[src == ref], H]), np.concatenate([y[src == ref], yh])
    st = np.concatenate([sub[src == ref], held["diagnosis"].to_numpy()])
    m = _assign(Z[src == oth], y[src == oth], Zt)
    rows.append({"direction": f"{oth} -> {ref}", "cohort": "excluded patient included", "n_ref": int((src == oth).sum()), "n_test": len(Zt),
                 **_confusion(yt, m, st), "n_assignment_changed": 0, "max_abs_margin_change": 0.0})
    out = pd.DataFrame(rows)
    # いまのコホートの値は nc.py の出力と一致する
    cm = pd.read_csv(Path(cfg["output_dir"]) / "nc" / "binary" / "confusion.csv")
    for r in out[out["cohort"] == "as analysed"].itertuples():
        tr, te = r.direction.split(" -> ")
        c = cm[(cm.train_source == tr) & (cm.test_source == te) & (cm.variant == COND)].set_index(["true", "pred"])["n"]
        assert (r.tp, r.fn, r.fp, r.tn) == (c[(1, 1)], c[(1, 0)], c[(0, 1)], c[(0, 0)]), r
    return out


def meanpool_sft_side(cfg: dict) -> pd.DataFrame:
    root = Path(cfg["output_dir"])
    sub = {s: pd.read_csv(cfg["label"][s]["subtype"], dtype={"case_id": str}).set_index("case_id")["subtype"] for s in cfg["embedding"]}
    sites = list(cfg["embedding"])
    rows = []
    for tr in sites:
        te = next(s for s in sites if s != tr)
        for v in ("original", "centroid"):
            t = pd.read_csv(root / "nc" / "binary" / f"trained_by_{tr}" / v / "predictions.csv", dtype={"case_id": str})
            m = pd.read_csv(root / "meanpool" / "nc" / "binary" / f"trained_by_{tr}" / v / "predictions.csv", dtype={"case_id": str})
            assert set(t.case_id) == set(m.case_id) == set(sub[te].index), "パッチ平均の判定がいまのコホートと合わない（nc.py --aggregator mean を流し直す）"
            for agg, p in (("titan", t), ("mean", m)):
                fp = p[(p.true == 0) & (p.pred == 1)]
                rows.append({"aggregator": agg, "direction": f"{tr} -> {te}", "condition": v,
                             "tp": int(((p.true == 1) & (p.pred == 1)).sum()), "fn": int(((p.true == 1) & (p.pred == 0)).sum()),
                             "fp": len(fp), "tn": int(((p.true == 0) & (p.pred == 0)).sum()),
                             "fp_anaplastic": int(fp.case_id.map(sub[te]).str.contains("Anaplastic", case=False).sum()),
                             "fp_subtypes": "; ".join(f"{k} {n}" for k, n in fp.case_id.map(sub[te]).value_counts().items()),
                             "fp_shared_with_titan": len(set(fp.case_id) & set(t[(t.true == 0) & (t.pred == 1)].case_id)),
                             "fn_shared_with_titan": len(set(p[(p.true == 1) & (p.pred == 0)].case_id) & set(t[(t.true == 1) & (t.pred == 0)].case_id))})
    return pd.DataFrame(rows)


def cohort_flow(cfg: dict) -> pd.DataFrame:
    ref = cfg["reference"]
    oth = next(s for s in cfg["embedding"] if s != ref)
    rows = []

    def add(site, step, key, n, p):
        rows.append({"site": site, "step": step, "key": key, "n_slides": int(n), "n_patients": (int(p) if p is not None else "")})

    lab = {s: pd.read_csv(cfg["label"][s]["subtype"], dtype=str).merge(pd.read_csv(cfg["label"][s]["patient"], dtype=str), on="case_id", how="left")
           for s in cfg["embedding"]}
    for s in lab:
        assert lab[s]["patient_id"].notna().all()
        lab[s]["sft"] = _is_sft(lab[s]["subtype"])
    # EBRAINS: 公開の注釈の髄膜腫と Haemangiopericytoma
    ann = pd.read_csv(cfg["paper_patches"]["wsi_index"][ref]["csv"], dtype=str)
    m = ann[ann["diagnosis"].str.contains("meningioma|haemangiopericytoma", case=False)].copy()
    m["uuid"] = m["uuid"].str[:8]   # コホートの case_id は uuid の先頭 8 文字
    assert m["uuid"].is_unique
    held = held_out_cases(cfg)
    held = held[held["site"] == ref]
    in_cohort = set(lab[ref]["case_id"])
    unread = m[~m["uuid"].isin(in_cohort | set(held["case_id"]))]
    add(ref, 1, "listed", len(m), m["pat_id"].nunique())
    add(ref, 2, "excluded_unreadable_file", len(unread), unread["pat_id"].nunique())
    add(ref, 2, "excluded_conflicting_diagnoses", len(held), m[m["uuid"].isin(held["case_id"])]["pat_id"].nunique())
    add(ref, 3, "cohort", len(lab[ref]), lab[ref]["patient_id"].nunique())
    add(ref, 4, "sft", lab[ref]["sft"].sum(), lab[ref][lab[ref]["sft"]]["patient_id"].nunique())
    add(ref, 4, "meningioma", (~lab[ref]["sft"]).sum(), lab[ref][~lab[ref]["sft"]]["patient_id"].nunique())
    assert len(m) - len(unread) - len(held) == len(lab[ref])
    # 院内: WSI のある脳腫瘍の検体の一覧（stat6.source = all_cases_updated_n1721.csv、読むだけ）
    allc = pd.read_csv(cfg["stat6"]["source"], dtype=str, usecols=["case_id"])
    assert set(lab[oth]["case_id"]) <= set(allc["case_id"])
    add(oth, 1, "listed", len(allc), None)
    add(oth, 2, "not_selected", len(allc) - len(lab[oth]), None)
    add(oth, 3, "cohort", len(lab[oth]), lab[oth]["patient_id"].nunique())
    add(oth, 4, "sft", lab[oth]["sft"].sum(), lab[oth][lab[oth]["sft"]]["patient_id"].nunique())
    add(oth, 4, "meningioma", (~lab[oth]["sft"]).sum(), lab[oth][~lab[oth]["sft"]]["patient_id"].nunique())
    cases = pd.read_csv(Path(cfg["output_dir"]) / "stat6" / "cases.csv", dtype={"case_id": str})
    cases = cases[(cases["condition"] == COND) & (cases["centroid_site"] == ref)].merge(lab[oth][["case_id", "patient_id"]], on="case_id")
    for g, key in (("SFT_STAT6pos", "sft_stat6_nuclear_positive"), ("Men_STAT6tested", "meningioma_stat6_recorded"), ("Men_untested", "meningioma_stat6_not_recorded")):
        c = cases[cases["group_text"] == g]
        add(oth, 5, key, len(c), c["patient_id"].nunique())
    assert sum(r["n_slides"] for r in rows if r["site"] == oth and r["step"] == 5) == len(lab[oth])
    rev = pd.read_csv(cfg["stat6"]["review_csv"], dtype=str)
    for srcname, n in rev["source"].value_counts().items():
        add(oth, 6, f"sft_stat6_by_{srcname.replace(' ', '_')}", n, None)
    add(oth, 6, "sft_stat6_by_report", int(lab[oth]["sft"].sum()) - len(rev), None)
    return pd.DataFrame(rows)


def inhouse_collection(cfg: dict) -> pd.DataFrame:
    """院内の症例の一覧（paper1/patho2_cases.xlsx）から、数だけを出す。施設名・症例番号は出力しない。"""
    oth = next(s for s in cfg["embedding"] if s != cfg["reference"])
    path = Path(cfg.get("paper", {}).get("dir", "paper1")) / "patho2_cases.xlsx"
    x = pd.read_excel(path, dtype=str)
    lab = pd.read_csv(cfg["label"][oth]["subtype"], dtype=str)
    assert set(x["case_id"]) == set(lab["case_id"]) and len(x) == len(lab)
    inst = x["施設名"].dropna()
    how = x["採取方法"].fillna("")
    yr = pd.to_datetime(x["診断年月日"], errors="coerce")
    by_case = x["case_id"].map(lambda c: 2000 + int(re.match(r"N?(\d\d)-", c).group(1)))
    pt = pd.read_csv(cfg["label"][oth]["patient"], dtype=str)
    per = pt.groupby("patient_id").size()
    items = {
        "specimens": len(x),
        "referring_institutions (distinct, recorded)": inst.nunique(),
        "specimens with institution recorded": len(inst),
        "specimens from the largest 5 institutions": int(inst.value_counts().head(5).sum()),
        "sampling recorded": int((how != "").sum()),
        "sampling = surgery": int((how == "手術").sum()),
        "sampling = biopsy": int((how == "生検").sum()),
        "diagnosis date recorded": int(yr.notna().sum()),
        "first diagnosis month": yr.min().strftime("%Y-%m"),
        "last diagnosis month": yr.max().strftime("%Y-%m"),
        "accession year min": int(by_case.min()),
        "accession year max": int(by_case.max()),
        "patients": int(per.size),
        "patients with >= 2 specimens": int((per >= 2).sum()),
        "specimens of patients with >= 2 specimens": int(per[per >= 2].sum()),
    }
    for y, n in by_case.value_counts().sort_index().items():
        items[f"specimens with accession year {y}"] = int(n)
    return pd.DataFrame({"item": list(items), "value": list(items.values())})


def likelihood_ratios(cfg: dict) -> pd.DataFrame:
    z = 1.959963984540054
    conf = pd.read_csv(Path(cfg["output_dir"]) / "nc" / "binary" / "confusion.csv")
    rows = []
    for (tr, te, v), g in conf.groupby(["train_source", "test_source", "variant"], sort=False):
        n = {(int(r.true), int(r.pred)): int(r.n) for r in g.itertuples()}
        tp, fn, fp, tn = n.get((1, 1), 0), n.get((1, 0), 0), n.get((0, 1), 0), n.get((0, 0), 0)
        row = {"reference": tr, "test": te, "variant": v, "tp": tp, "fn": fn, "fp": fp, "tn": tn}
        if tp and fp:   # 補正なし。sens = 1 でも有限
            lrp = (tp / (tp + fn)) / (fp / (fp + tn))
            se = math.sqrt(1 / tp - 1 / (tp + fn) + 1 / fp - 1 / (fp + tn))
            row |= {"lr_pos": lrp, "lr_pos_lo": lrp * math.exp(-z * se), "lr_pos_hi": lrp * math.exp(z * se)}
        add = 0.5 if min(tp, fn, fp, tn) == 0 else 0.0
        a, b, c, d = tp + add, fn + add, fp + add, tn + add
        lrn_c = (b / (a + b)) / (d / (c + d))
        se_n = math.sqrt(1 / b - 1 / (a + b) + 1 / d - 1 / (c + d))
        row |= {"lr_neg": (fn / (tp + fn)) / (tn / (fp + tn)), "lr_neg_lo": lrn_c * math.exp(-z * se_n), "lr_neg_hi": lrn_c * math.exp(z * se_n),
                "lr_neg_continuity_added": add}
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    parts = {
        "excluded_patient_included": excluded_patient_included(cfg),
        "meanpool_sft_side": meanpool_sft_side(cfg),
        "cohort_flow": cohort_flow(cfg),
        "inhouse_collection": inhouse_collection(cfg),
        "likelihood_ratios": likelihood_ratios(cfg),
    }
    md = ["# review_noa_v3c_checks（繰り返し挙がった指摘への確認）", ""]
    for name, df in parts.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        md += [f"## {name}", "", "```", df.to_string(index=False), "```", ""]
        print(f"[{name}]\n{df.to_string(index=False)}\n")
    (OUT / "summary.md").write_text("\n".join(md))
    print(f"saved: {OUT}/")


if __name__ == "__main__":
    main()
