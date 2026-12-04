"""SFT 対 髄膜腫の割り当ての確認の表（Supplementary）: 倍率での層別、髄膜腫の平均の重み、STAT6 の記載の解析の層別。

robustness_checks.py の出力を並べるだけ（ここでは計算しない。割り算と書式だけ）。補正なしの値を示す（ほかの条件は出力の CSV）。
    1. 院内を対物の倍率で分けたとき（EBRAINS の平均で判定）の感度・特異度・AUC
    2. 院内の SFT・髄膜腫の平均を、その倍率の症例だけで作って EBRAINS を判定したとき
    3. 髄膜腫の平均を、サブタイプごとの平均の平均（サブタイプを等しい重み）にしたとき（両方向）
    4. STAT6 の記載がある髄膜腫と無い髄膜腫を距離の差で見分ける AUC（診断年の区分 / 倍率 / サブタイプとの組み合わせで層別。層別なしとサブタイプだけの層別は stat6_separation の表）

    5. 患者を単位にした確認（paper1/v3 から。review_noa_v3_checks.py の出力があるとき）: その患者の標本がすべて正しい側の患者の数、
       各患者の最初の標本 1 枚に絞った評価、STAT6 の 2 群の両方に標本がある患者を除いた・各患者 1 枚に絞った AUC

入力: output_dir/robustness_checks/{magnification.csv, magnification_reverse.csv, equal_weight.csv, stat6_adjusted.csv}
      output_dir/review_noa_v3_checks/{patient_level.csv, stat6_patient_overlap.csv}（paper1/v3 だけ）
出力: tables/{table S n}_assignment_checks.{csv,md}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.assignment_checks
"""
from __future__ import annotations

import math

import pandas as pd

from figs import VERSION, label
from figs.common import SITE_DISPLAY, config, out_root, table_path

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


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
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
        binary(f"基準の平均を倍率別に作った場合（院内の平均で {E} を判定）" if VERSION == "paper1/v3" else f"倍率での層別（院内の平均で {E} を判定）", name, r)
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
    if VERSION == "paper1/v3" and (v3 / "patient_level.csv").exists():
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
