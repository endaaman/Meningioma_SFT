"""SFT 対 髄膜腫の割り当ての確認の表（Supplementary）: 倍率での層別、髄膜腫の平均の重み、STAT6 の記載の解析の層別。

robustness_checks.py の出力を並べるだけ（ここでは計算しない。割り算と書式だけ）。補正なしの値を示す（ほかの条件は出力の CSV）。
    1. 院内を対物の倍率で分けたとき（EBRAINS の平均で判定）の感度・特異度・AUC
    2. 院内の SFT・髄膜腫の平均を、その倍率の症例だけで作って EBRAINS を判定したとき
    3. 髄膜腫の平均を、サブタイプごとの平均の平均（サブタイプを等しい重み）にしたとき（両方向）
    4. STAT6 の記載がある髄膜腫と無い髄膜腫を距離の差で見分ける AUC（診断年の区分 / 倍率 / サブタイプとの組み合わせで層別。層別なしとサブタイプだけの層別は stat6_separation の表）

    5. 患者を単位にした確認（paper1/v3 から。review_noa_v3_checks.py の出力があるとき）: その患者の標本がすべて正しい側の患者の数、
       各患者の最初の標本 1 枚に絞った評価、STAT6 の 2 群の両方に標本がある患者を除いた・各患者 1 枚に絞った AUC

paper1/v4（2026-12-05）: 本文の Table 2 を補正なしの 2 行に絞ったので、補正を掛けた 4 条件（Macenko 法・GAN・ComBat・平行移動）× 2 方向の
    最近傍重心法の行を、各方向の先頭に足す（V4_LAYOUT。v3 の出力は変えない）。
paper1/v3（2026-12-04、Supplementary の表を 4 つに整理）: この表が「割り当ての確認」の 1 枚になる（main_v3）。
    k 近傍法（補正なしの 2 方向 × k = 1・5・15。knn.py の出力）を足し、Table 2 の補正なしの行と同じ値の行（全標本、全スライドの平均）を落とし、
    STAT6 の 2 群の AUC の行は figs/stat6_recorded.py の表へ移し、列に「SFT 側の髄膜腫（うち Anaplastic）」を足す。ほかの版の出力は変えない。
    2026-12-04（査読者役が繰り返し挙げた指摘）: 2 つの確認を足した。パッチ埋め込みの単純平均をスライド埋め込みに用いた最近傍重心法
    （nc.py --aggregator mean の出力）と、除外した EBRAINS の 1 患者の 3 枚をコホートに含めた場合（review_noa_v3c_checks.py の出力）。

入力: output_dir/robustness_checks/{magnification.csv, magnification_reverse.csv, equal_weight.csv, stat6_adjusted.csv}
      output_dir/knn/binary/{bootstrap,confusion}.csv と trained_by_*/original/predictions.csv、output_dir/stat6/cases.csv、
      output_dir/acquisition/slide_metadata.csv、output_dir/robustness_checks/equal_weight_by_subtype.csv（paper1/v3 だけ）
      output_dir/review_noa_v3_checks/{patient_level.csv, stat6_patient_overlap.csv}（paper1/v3 だけ）
      output_dir/meanpool/nc/binary/{bootstrap,confusion}.csv、output_dir/review_noa_v3c_checks/{meanpool_sft_side,excluded_patient_included}.csv（paper1/v3 だけ）
出力: tables/{table S n}_assignment_checks.{csv,md}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.assignment_checks
"""
from __future__ import annotations

import math

import pandas as pd

from figs import V3_LAYOUT, V4_LAYOUT, label
from figs.common import CONDITION_LABELS_JA, CONDITIONS_FIG3, SITE_DISPLAY, config, out_root, table_path

NAME = "assignment_checks"
Z95 = 1.959963984540054
DASH = "—"
COND = "original"
STRATA_JA = {"none": "層別なし", "subtype": "サブタイプ", "year band": "診断年の区分（2017–2019、2020–2021、2022–2024）", "objective": "対物の倍率",
             "subtype × year band": "サブタイプ × 診断年の区分", "subtype × year band × objective": "サブタイプ × 診断年の区分 × 倍率"}


def frac(k: int, n: int) -> str:
    p = k / n
    d = 1 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / d
    return f"{k}/{n} [{max(0.0, c - h):.3f}, {min(1.0, c + h):.3f}]"


def auc(v: float, lo: float, hi: float) -> str:
    if v > 1 - 1e-12 and hi - lo < 5e-4:   # 2 群が重ならないとき、ブートストラップの区間は 1 点に潰れて区間として読めない
        return "1.000（重なりなし）"
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def main_v3(cfg: dict) -> None:
    """paper1/v3 の「割り当ての確認（補正なし）」。既存の出力を並べるだけ（数えるのは SFT 側の髄膜腫とそのうちの Anaplastic だけ）。"""
    from figs.performance import HEAD_MAIN, point_or_interval, proportion_counts
    root, knn, v3 = out_root(cfg) / "robustness_checks", out_root(cfg) / "knn" / "binary", out_root(cfg) / "review_noa_v3_checks"
    ref = cfg["reference"]
    oth = next(s for s in cfg["embedding"] if s != ref)
    E, P = SITE_DISPLAY[ref], SITE_DISPLAY[oth]
    last = "SFT 側の髄膜腫（うち Anaplastic）"
    cols = [HEAD_MAIN, "確認", "設定", "SFT / 髄膜腫", "感度", "特異度", "Balanced accuracy", "ROC AUC [95% 区間]", last]
    sub = {s: pd.read_csv(cfg["label"][s]["subtype"], dtype={"case_id": str}).set_index("case_id")["subtype"] for s in cfg["embedding"]}
    is_ana = lambda site, ids: int(ids.map(sub[site]).str.contains("Anaplastic", case=False).sum())   # noqa: E731

    def row(direction, check, setting, n_sft, n_men, tp, tn, ba, auc_cell, side) -> dict:
        return {HEAD_MAIN: direction, "確認": check, "設定": setting, "SFT / 髄膜腫": f"{n_sft} / {n_men}", "感度": frac(tp, n_sft),
                "特異度": frac(tn, n_men), "Balanced accuracy": f"{ba:.3f}", cols[7]: auc_cell, last: side}

    # k 近傍法（補正なし）。割合は confusion.csv、AUC は bootstrap.csv（knn.py）、SFT 側の髄膜腫は predictions.csv から数える
    bs = pd.read_csv(knn / "bootstrap.csv")
    counts = proportion_counts(pd.read_csv(knn / "confusion.csv"), ["train_source", "test_source", "variant", "k"])
    knn_rows = {}
    for train, test in ((ref, oth), (oth, ref)):
        pr = pd.read_csv(knn / f"trained_by_{train}" / COND / "predictions.csv", dtype={"case_id": str})
        for k in sorted(bs["k"].unique()):
            c = counts[(train, test, COND, k)]
            (tp, n_sft), (tn, n_men) = c["sensitivity"], c["specificity"]
            b = bs[(bs["train_source"] == train) & (bs["test_source"] == test) & (bs["variant"] == COND) & (bs["k"] == k)].set_index("metric")
            fp = pr[(pr["true"] == 0) & (pr[f"pred_k{int(k)}"] == 1)]
            assert len(fp) == n_men - tn
            knn_rows.setdefault(train, []).append(row("", "k 近傍法", f"k = {int(k)}", n_sft, n_men, tp, tn, b.loc["balanced_accuracy", "value"],
                                                      point_or_interval(b.loc["roc_auc"]), f"{len(fp)}（{is_ana(test, fp['case_id'])}）"))

    # 最近傍重心法で SFT 側に割り当てられた院内の髄膜腫（補正なし、EBRAINS の平均）と、その標本の対物の倍率
    cases = pd.read_csv(out_root(cfg) / "stat6" / "cases.csv", dtype={"case_id": str})
    cases = cases[(cases["condition"] == COND) & (cases["centroid_site"] == ref)]
    meta = pd.read_csv(out_root(cfg) / "acquisition" / "slide_metadata.csv", dtype={"slide_id": str})
    obj = meta[meta["site"] == oth].set_index("slide_id")["objective"].round().astype(int)
    fp_in = cases[(cases["diagnosis"] != "SFT") & (cases["assigned"] == "SFT")].assign(objective=lambda d: d["case_id"].map(obj))
    assert fp_in["objective"].notna().all()

    # パッチ埋め込みの単純平均（TITAN を使わない集約。最近傍重心法、補正なし）。割合は confusion.csv、AUC は bootstrap.csv（nc.py --aggregator mean）
    v3c = out_root(cfg) / "review_noa_v3c_checks"
    mp = out_root(cfg) / "meanpool" / "nc" / "binary"
    mp_bs = pd.read_csv(mp / "bootstrap.csv")
    mp_counts = proportion_counts(pd.read_csv(mp / "confusion.csv"), ["train_source", "test_source", "variant"])
    mp_side = pd.read_csv(v3c / "meanpool_sft_side.csv")
    inc = pd.read_csv(v3c / "excluded_patient_included.csv")

    def meanpool(direction: str, train: str, test: str) -> dict:
        (tp, n_sft), (tn, n_men) = (mp_counts[(train, test, COND)][k] for k in ("sensitivity", "specificity"))
        b = mp_bs[(mp_bs["train_source"] == train) & (mp_bs["test_source"] == test) & (mp_bs["variant"] == COND)].set_index("metric")
        s = mp_side[(mp_side["aggregator"] == "mean") & (mp_side["direction"] == f"{train} -> {test}") & (mp_side["condition"] == COND)].iloc[0]
        assert (int(s.tp), int(s.fp)) == (tp, n_men - tn) and int(b.loc["roc_auc", "n"]) == n_sft + n_men, (train, test)
        return row(direction, "集約の方法", "パッチ埋め込みの単純平均をスライド埋め込みに用いる（最近傍重心法）", n_sft, n_men, tp, tn,
                   b.loc["balanced_accuracy", "value"], point_or_interval(b.loc["roc_auc"]), f"{int(s.fp)}（{int(s.fp_anaplastic)}）")

    def included(direction: str, train: str, test: str, setting: str) -> dict:
        r = inc[(inc["direction"] == f"{train} -> {test}") & (inc["cohort"] == "excluded patient included")].iloc[0]
        tp, fn, fp, tn = int(r.tp), int(r.fn), int(r.fp), int(r.tn)
        ana = sum(int(x.rsplit(" ", 1)[1]) for x in str(r.fp_subtypes).split("; ") if "Anaplastic" in x)
        return row(direction, "除外した 1 患者", setting, tp + fn, fp + tn, tp, tn, (tp / (tp + fn) + tn / (fp + tn)) / 2, DASH, f"{fp}（{ana}）")

    # paper1/v4（2026-12-05）: 本文の Table 2 を補正なしの 2 行にしたので、補正を掛けた 4 条件の行をここに置く（最近傍重心法。
    # 割合は nc の confusion.csv、AUC は bootstrap.csv、SFT 側の髄膜腫は predictions.csv から数える）
    nc = out_root(cfg) / "nc" / "binary"
    nc_bs = pd.read_csv(nc / "bootstrap.csv")
    nc_counts = proportion_counts(pd.read_csv(nc / "confusion.csv"), ["train_source", "test_source", "variant"])

    def corrected(direction: str, train: str, test: str) -> list[dict]:
        if not V4_LAYOUT:
            return []
        out = []
        for v in [c for c in CONDITIONS_FIG3 if c != COND]:
            (tp, n_sft), (tn, n_men) = (nc_counts[(train, test, v)][k] for k in ("sensitivity", "specificity"))
            b = nc_bs[(nc_bs["train_source"] == train) & (nc_bs["test_source"] == test) & (nc_bs["variant"] == v)].set_index("metric")
            pr = pd.read_csv(nc / f"trained_by_{train}" / v / "predictions.csv", dtype={"case_id": str})
            fp = pr[(pr["true"] == 0) & (pr["pred"] == 1)]
            assert len(fp) == n_men - tn and int((pr["true"] == 1).sum()) == n_sft, (train, test, v)
            out.append(row(direction, "施設差の補正（最近傍重心法）", CONDITION_LABELS_JA[v], n_sft, n_men, tp, tn, b.loc["balanced_accuracy", "value"],
                           point_or_interval(b.loc["roc_auc"]), f"{len(fp)}（{is_ana(test, fp['case_id'])}）"))
        return out

    rec = []
    # ── EBRAINS の平均で院内を判定
    d1 = f"{E} → {P}"
    rec += corrected(d1, ref, oth)
    rec += [dict(r, **{HEAD_MAIN: d1}) for r in knn_rows[ref]]
    rec.append(meanpool(d1, ref, oth))
    mag = pd.read_csv(root / "magnification.csv")
    for r in mag[(mag["condition"] == COND) & (mag["objective"] != "all")].itertuples():
        g = fp_in[fp_in["objective"] == int(r.objective.rstrip("x"))]
        assert len(g) == int(r.fp), (r.objective, len(g), r.fp)
        rec.append(row(d1, "撮像の倍率", f"対物 {r.objective.rstrip('x')} 倍で撮った標本だけを判定", int(r.n_sft), int(r.n_men), int(r.tp), int(r.tn),
                       r.balanced_accuracy, auc(r.auc, r.auc_lo, r.auc_hi), f"{len(g)}（{is_ana(oth, g['case_id'])}）"))
    ew = pd.read_csv(root / "equal_weight.csv")
    ews = pd.read_csv(root / "equal_weight_by_subtype.csv")
    ews = ews[ews["meningioma_mean"] != "all slides"]

    def equal_weight(direction: str, train: str, test: str) -> dict:
        r = ew[(ew["condition"] == COND) & (ew["train"] == train) & (ew["meningioma_mean"] != "all slides")].iloc[0]
        g = ews[ews["test"] == test]
        side, ana = int(g["n_sft_side"].sum()), int(g.loc[g["subtype"].str.contains("Anaplastic", case=False), "n_sft_side"].sum())
        assert side == int(r.fp), (side, r.fp)
        return row(direction, "髄膜腫の平均の重み", "サブタイプごとの平均の平均（サブタイプを等しい重み）", int(r.n_sft), int(r.n_men), int(r.tp), int(r.tn),
                   r.balanced_accuracy, auc(r.auc, r.auc_lo, r.auc_hi), f"{side}（{ana}）")

    rec.append(equal_weight(d1, ref, oth))
    pl = pd.read_csv(v3 / "patient_level.csv")
    ja = {"patient (all specimens of the patient correct)": "患者の数（その患者の標本がすべて正しい側）",
          "first_both": "各患者の最初の標本 1 枚（基準側の平均も各患者 1 枚）"}

    def patients(direction: str, reference: str) -> list[dict]:
        out = []
        for key, name in ja.items():
            r = pl[(pl["reference"] == reference) & (pl["analysis"] == key)].iloc[0]
            out.append(row(direction, "患者を単位にした確認", name, int(r.tp + r.fn), int(r.tn + r.fp), int(r.tp), int(r.tn), r.balanced_accuracy, DASH, DASH))
        return out

    rec += patients(d1, ref)
    rec.append(included(d1, ref, oth, f"{E} の平均を、除外した 1 患者の 3 枚（SFT 2 枚、Atypical meningioma 1 枚）を含めて求める"))
    # ── 院内の平均で EBRAINS を判定
    d2 = f"{P} → {E}"
    rec += corrected(d2, oth, ref)
    rec += [dict(r, **{HEAD_MAIN: d2}) for r in knn_rows[oth]]
    rec.append(meanpool(d2, oth, ref))
    rev = pd.read_csv(root / "magnification_reverse.csv")
    for r in rev[(rev["condition"] == COND) & (rev["train_objective"] != "all")].itertuples():
        rec.append(row(d2, "撮像の倍率", f"院内の平均を対物 {r.train_objective.rstrip('x')} 倍の標本だけから求める（SFT {r.n_train_sft} 枚、髄膜腫 {r.n_train_men} 枚）",
                       int(r.n_sft), int(r.n_men), int(r.tp), int(r.tn), r.balanced_accuracy, auc(r.auc, r.auc_lo, r.auc_hi),
                       f"{int(r.fp)}（{int(r.anaplastic_sft_side)}）"))
    rec.append(equal_weight(d2, oth, ref))
    rec += patients(d2, oth)
    rec.append(included(d2, oth, ref, "除外した 1 患者の 3 枚（SFT 2 枚、Atypical meningioma 1 枚）も判定する"))

    table = pd.DataFrame(rec, columns=cols)
    if V4_LAYOUT:
        # paper1/v4（2026-12-05、ken「サプリのtableも多すぎる」）: 本文が引く行と列だけにする。
        #   行: 施設差の補正 4 条件、k 近傍法（k = 5）、パッチ埋め込みの単純平均、撮像の倍率（院内を判定する向きだけ）、各患者の最初の標本 1 枚、
        #       除外した 1 患者（その 3 枚を判定に加える向きだけ）。
        #   外した行: k = 1・15、髄膜腫の平均をサブタイプで等しい重みにした場合、患者の数（本文に数がある）、院内の平均を倍率別に作った場合、
        #       除外した 1 患者を EBRAINS の平均に含めた場合。列は ROC AUC と SFT / 髄膜腫（分母は感度・特異度の分母で読める）を外した。
        keep = ((table["確認"] == "施設差の補正（最近傍重心法）") | ((table["確認"] == "k 近傍法") & (table["設定"] == "k = 5"))
                | (table["確認"] == "集約の方法") | ((table["確認"] == "撮像の倍率") & (table[HEAD_MAIN] == d1))
                | ((table["確認"] == "患者を単位にした確認") & table["設定"].str.startswith("各患者の最初の標本 1 枚"))
                | ((table["確認"] == "除外した 1 患者") & (table[HEAD_MAIN] == d2)))
        cols = [HEAD_MAIN, "確認", "設定", "感度", "特異度", "Balanced accuracy", last]
        table = table.loc[keep, cols].reset_index(drop=True)
        table["確認"] = table["確認"].replace({"施設差の補正（最近傍重心法）": "施設差の補正", "集約の方法": "パッチ埋め込みの単純平均", "患者を単位にした確認": "各患者の最初の標本 1 枚"})
        table["設定"] = table["設定"].replace({"パッチ埋め込みの単純平均をスライド埋め込みに用いる（最近傍重心法）": "TITAN の代わりにスライド埋め込みに用いる",
                                              "各患者の最初の標本 1 枚（基準側の平均も各患者 1 枚）": "基準側の平均も各患者 1 枚",
                                              "除外した 1 患者の 3 枚（SFT 2 枚、Atypical meningioma 1 枚）も判定する": "3 枚（SFT 2 枚、Atypical meningioma 1 枚）も判定する"})
        assert len(table) == 17, len(table)
    table.to_csv(table_path(cfg, NAME, ".csv"), index=False)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    prev = [None, None]
    for _, r in table.iterrows():
        cells = [str(r[c]) for c in cols]
        key = [cells[0], cells[1]]
        if key[0] == prev[0]:
            cells[0] = ""
            if key[1] == prev[1]:
                cells[1] = ""
        prev = key
        lines.append("| " + " | ".join(cells) + " |")
    path = table_path(cfg, NAME, ".md")
    path.write_text("\n".join(lines) + "\n")
    print(table.to_string(index=False))
    print(f"  saved: {table_path(cfg, NAME, '.csv')} / {path.name}")


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    if V3_LAYOUT:
        return main_v3(cfg)
    root = out_root(cfg) / "robustness_checks"
    ref = cfg["reference"]
    oth = next(s for s in cfg["embedding"] if s != ref)
    E, P = SITE_DISPLAY[ref], SITE_DISPLAY[oth]
    cols = ["確認", "設定", "SFT / 髄膜腫", "感度", "特異度", "Balanced accuracy", "AUC [95% 区間]"]
    rec = []

    def binary(check: str, setting: str, r: pd.Series) -> None:
        rec.append({"確認": check, "設定": setting, "SFT / 髄膜腫": f"{int(r.n_sft)} / {int(r.n_men)}",
                    "感度": frac(int(r.tp), int(r.n_sft)), "特異度": frac(int(r.tn), int(r.n_men)),
                    "Balanced accuracy": f"{r.balanced_accuracy:.3f}", "AUC [95% 区間]": auc(r.auc, r.auc_lo, r.auc_hi)})

    mag = pd.read_csv(root / "magnification.csv")
    for r in mag[mag["condition"] == COND].itertuples():
        name = "全標本" if r.objective == "all" else f"対物 {r.objective.rstrip('x')} 倍で撮った標本"
        binary(f"倍率での層別（{E} の平均で{'院内' if P == 'In-house' else P}を判定）", name, r)
    rev = pd.read_csv(root / "magnification_reverse.csv")
    for r in rev[rev["condition"] == COND].itertuples():
        name = "院内の全標本の平均" if r.train_objective == "all" else f"対物 {r.train_objective.rstrip('x')} 倍の標本だけの平均（SFT {r.n_train_sft} 枚、髄膜腫 {r.n_train_men} 枚）"
        binary(f"基準の平均を倍率別に作った場合（院内の平均で {E} を判定）" if V3_LAYOUT else f"倍率での層別（院内の平均で {E} を判定）", name, r)
    ew = pd.read_csv(root / "equal_weight.csv")
    for r in ew[ew["condition"] == COND].itertuples():
        d = f"{E} の平均で院内を判定" if r.train == ref else f"院内の平均で {E} を判定"
        binary(f"髄膜腫の平均の重み（{d}）", "全スライドの平均" if r.meningioma_mean == "all slides" else "サブタイプごとの平均の平均", r)
    st = pd.read_csv(root / "stat6_adjusted.csv")
    # 層別なしとサブタイプだけの層別は stat6_separation の表（stat6_within_stained.py の出力）にあるので、ここには出さない（同じ量の区間が 2 通りにならないように）
    for r in st[(st["condition"] == COND) & ~st["stratified_by"].isin(["none", "subtype"])].itertuples():
        rec.append({"確認": "STAT6 の記載がある髄膜腫 対 記載の無い髄膜腫（院内、記載ありを陽性）",
                    "設定": f"{STRATA_JA[r.stratified_by]}（{int(r.n_strata_used)} 層、記載あり {int(r.n_recorded_used)} 枚）",
                    "SFT / 髄膜腫": DASH, "感度": DASH, "特異度": DASH, "Balanced accuracy": DASH, "AUC [95% 区間]": auc(r.auc, r.auc_lo, r.auc_hi)})
    v3 = out_root(cfg) / "review_noa_v3_checks"
    if V3_LAYOUT and (v3 / "patient_level.csv").exists():
        # 模擬査読（v3、2026-12-04）: 患者を単位にした確認（review_noa_v3_checks.py。補正なし）
        pl = pd.read_csv(v3 / "patient_level.csv")
        ja = {"patient (all specimens of the patient correct)": "患者の数（その患者の標本がすべて正しい側）",
              "first_test": "各患者の最初の標本 1 枚（基準側の平均は全標本）",
              "first_both": "各患者の最初の標本 1 枚（基準側の平均も各患者 1 枚）"}
        for r in pl[pl["analysis"].isin(ja)].itertuples():
            d = f"{E} の平均で院内を判定" if r.reference == ref else f"院内の平均で {E} を判定"
            rec.append({"確認": f"患者を単位にした確認（{d}）", "設定": ja[r.analysis], "SFT / 髄膜腫": f"{int(r.tp + r.fn)} / {int(r.tn + r.fp)}",
                        "感度": frac(int(r.tp), int(r.tp + r.fn)), "特異度": frac(int(r.tn), int(r.tn + r.fp)),
                        "Balanced accuracy": f"{r.balanced_accuracy:.3f}", "AUC [95% 区間]": DASH})
        ov = pd.read_csv(v3 / "stat6_patient_overlap.csv")
        ja2 = {"excluding patients with specimens in both groups": "両方の群に標本がある {k} 患者を除く", "first specimen per patient": "各患者の最初の標本 1 枚"}
        for r in ov[ov["analysis"].isin(ja2)].itertuples():
            rec.append({"確認": "STAT6 の記載がある髄膜腫 対 記載の無い髄膜腫（院内、記載ありを陽性）",
                        "設定": ja2[r.analysis].format(k=int(r.patients_in_both_groups)) + f"（記載あり {int(r.n_recorded)} 枚、記載なし {int(r.n_not_recorded)} 枚）",
                        "SFT / 髄膜腫": DASH, "感度": DASH, "特異度": DASH, "Balanced accuracy": DASH, "AUC [95% 区間]": f"{r.auc:.3f}"})
    table = pd.DataFrame(rec, columns=cols)
    table.to_csv(table_path(cfg, NAME, ".csv"), index=False)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in table.iterrows()]
    path = table_path(cfg, NAME, ".md")
    path.write_text("\n".join(lines) + "\n")
    print(f"  saved: {table_path(cfg, NAME, '.csv')} / {path.name}")


if __name__ == "__main__":
    main()
