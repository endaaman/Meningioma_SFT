"""STAT6 の記載で分けた院内の標本の表（Supplementary。paper1/v3 で stat6_separation と stat6_groups を 1 つにまとめたもの、2026-12-04）。

既存の出力を並べるだけ（ここでは計算しない。書式だけ）。補正なしの値を示す。
    上段: 群ごと（SFT / 髄膜腫 STAT6 記載あり / 記載なし）の枚数と患者数、SFT 側に割り当てられた数、距離の差の中央値 [四分位範囲]
    下段: 2 群を距離の差で見分ける値
        SFT 対 STAT6 の記載がある髄膜腫（核陰性）: AUC、感度、特異度（5 条件で同じ値であることを assert）
        髄膜腫の記載あり 対 記載なし: AUC（層別なし、同じサブタイプの中、診断年の区分・倍率・その組み合わせで層別、
        両方の群に標本がある患者を除く、各患者の最初の標本 1 枚）
外したもの（stat6_separation にあった）: 院内の全標本と逆向きの段（Table 2 と同じ値）、SFT を 1 枚も見逃さない閾値の列（同じ標本で選んだ楽観的な値）、
補正を掛けた 4 条件の行（Supplementary Results の文に）。

入力: output_dir/stat6/summary.csv（stat6_case.py）
      output_dir/stat6_within_stained/{populations.csv, stained_vs_unstained.csv}（stat6_within_stained.py）
      output_dir/robustness_checks/stat6_adjusted.csv（robustness_checks.py）
      output_dir/review_noa_v3_checks/stat6_patient_overlap.csv（review_noa_v3_checks.py）
出力: tables/{table S n}_stat6_recorded.{csv,md}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.stat6_recorded
"""
from __future__ import annotations

import pandas as pd

from figs import label
from figs.common import config, out_root, table_path
from figs.stat6_separation import DASH, auc, wilson
from utils.display import CONDITIONS_FIG3

NAME = "stat6_recorded"
COND = "original"
GROUPING = "text"   # stat6_groups と同じ（レポート本文の読み）
STRATA_JA = {"year band": "診断年の区分（2017–2019、2020–2021、2022–2024）で層別", "objective": "対物の倍率で層別",
             "subtype × year band": "サブタイプ × 診断年の区分で層別", "subtype × year band × objective": "サブタイプ × 診断年の区分 × 倍率で層別"}


def frac(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{lo:.3f}, {hi:.3f}]"


def minus(x: str) -> str:
    return x.replace("-", "−")


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    root = out_root(cfg)
    ref = cfg["reference"]
    cols = ["区分", "項目", "枚数（患者）", "SFT 側に割り当てられた数／感度・特異度", "距離の差の中央値 [四分位範囲]", "AUC [95% 区間]"]
    rec = []

    # ── 上段: 群ごと（補正なし、EBRAINS の平均）
    s = pd.read_csv(root / "stat6" / "summary.csv")
    s = s[(s["grouping"] == GROUPING) & (s["centroid_site"] == ref) & (s["condition"] == COND)].set_index("group")
    pops = pd.read_csv(root / "stat6_within_stained" / "populations.csv", float_precision="round_trip").set_index(["population", "condition"])
    men = pd.read_csv(root / "stat6_within_stained" / "stained_vs_unstained.csv", float_precision="round_trip").set_index("condition")
    st, mn = pops.loc[("stained", COND)], men.loc[COND]
    assert not ({"SFT_untested", "SFT_STAT6neg"} & {g for g in s.index if int(s.loc[g, "n"]) > 0}), "院内の SFT は 1 群のはず"
    groups = [("SFT_STAT6pos", "SFT", int(st["n_sft_patients"])),
              ("Men_STAT6tested", "髄膜腫、STAT6 の記載あり（核陰性）", int(mn["n_tested_patients"])),
              ("Men_untested", "髄膜腫、STAT6 の記載なし", int(mn["n_untested_patients"]))]
    assert int(s.loc["SFT_STAT6pos", "n"]) == int(st["n_sft"]) and int(s.loc["Men_STAT6tested", "n"]) == int(mn["n_tested"]) == int(st["n_men"])
    assert int(s.loc["Men_untested", "n"]) == int(mn["n_untested"])
    for g, ja, n_pat in groups:
        r = s.loc[g]
        rec.append({cols[0]: "群ごとの割り当てと距離の差", cols[1]: ja, cols[2]: f"{int(r['n'])}（{n_pat}）",
                    cols[3]: f"{int(r['n_sft_assigned'])}/{int(r['n'])}", cols[4]: minus(f"{r['median']:.2f} [{r['q25']:.2f}, {r['q75']:.2f}]"), cols[5]: DASH})

    # ── 下段: 2 群を距離の差で見分ける値
    conds = [c for c in CONDITIONS_FIG3 if ("stained", c) in pops.index]
    key = ["tp", "fn", "tn", "fp"]
    assert all((pops.loc[("stained", c), key].astype(int) == st[key].astype(int)).all() and pops.loc[("stained", c), "auc"] > 1 - 1e-12 for c in conds), \
        "SFT 対 STAT6 の記載がある髄膜腫の分離が 5 条件で同じでない（表の注を直す）"
    tp, fn, tn, fp = (int(st[k]) for k in key)
    rec.append({cols[0]: "SFT 対 STAT6 の記載がある髄膜腫（SFT を陽性）", cols[1]: "距離の差が正の標本を SFT と判定",
                cols[2]: f"{tp + fn} 対 {tn + fp}", cols[3]: f"感度 {frac(tp, tp + fn)}、特異度 {frac(tn, tn + fp)}", cols[4]: DASH,
                cols[5]: auc(st["auc"], st["auc_lo"], st["auc_hi"])})
    head = "髄膜腫の STAT6 の記載あり 対 記載なし（記載ありを陽性）"
    both = f"{int(mn['n_tested'])} 対 {int(mn['n_untested'])}"
    rec.append({cols[0]: head, cols[1]: "層別なし", cols[2]: both, cols[3]: DASH, cols[4]: DASH, cols[5]: auc(mn["auc"], mn["auc_lo"], mn["auc_hi"])})
    # サブタイプで層別した AUC に入るのは、両方の群に 1 枚以上あるサブタイプの標本だけ（記載ありが 0 枚のサブタイプの標本は入らない）。
    # 枚数は層に入った数を書く（全体の枚数を書くと、入っていない標本まで数えたことになる。査読者役 B、2026-12-05）
    by = pd.read_csv(root / "stat6_within_stained" / "stained_vs_unstained_by_subtype.csv")
    by = by[(by["condition"] == COND) & (by["n_tested"] > 0) & (by["n_untested"] > 0)]
    assert len(by) == int(mn["n_subtypes_used"]) and int(by["n_tested"].sum()) == int(mn["n_tested_in_used_subtypes"])
    rec.append({cols[0]: head, cols[1]: f"同じサブタイプの中（{int(mn['n_subtypes_used'])} サブタイプ）",
                cols[2]: f"{int(by['n_tested'].sum())} 対 {int(by['n_untested'].sum())}", cols[3]: DASH, cols[4]: DASH,
                cols[5]: auc(mn["auc_stratified"], mn["auc_stratified_lo"], mn["auc_stratified_hi"])})
    adj = pd.read_csv(root / "robustness_checks" / "stat6_adjusted.csv")
    adj = adj[adj["condition"] == COND].set_index("stratified_by")
    for k, ja in STRATA_JA.items():
        r = adj.loc[k]
        rec.append({cols[0]: head, cols[1]: f"{ja}（{int(r['n_strata_used'])} 層）", cols[2]: f"記載あり {int(r['n_recorded_used'])}", cols[3]: DASH, cols[4]: DASH,
                    cols[5]: auc(r["auc"], r["auc_lo"], r["auc_hi"])})
    ov = pd.read_csv(root / "review_noa_v3_checks" / "stat6_patient_overlap.csv").set_index("analysis")
    for k, ja in (("excluding patients with specimens in both groups", "両方の群に標本がある {k} 患者を除く"), ("first specimen per patient", "各患者の最初の標本 1 枚")):
        r = ov.loc[k]
        rec.append({cols[0]: head, cols[1]: ja.format(k=int(r["patients_in_both_groups"])), cols[2]: f"{int(r['n_recorded'])} 対 {int(r['n_not_recorded'])}",
                    cols[3]: DASH, cols[4]: DASH, cols[5]: f"{r['auc']:.3f}"})

    table = pd.DataFrame(rec, columns=cols)
    table.to_csv(table_path(cfg, NAME, ".csv"), index=False)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    prev = None
    for _, r in table.iterrows():
        cells = [str(r[c]) for c in cols]
        if cells[0] == prev:
            cells[0] = ""
        else:
            prev = cells[0]
        lines.append("| " + " | ".join(cells) + " |")
    path = table_path(cfg, NAME, ".md")
    path.write_text("\n".join(lines) + "\n")
    print(table.to_string(index=False))
    print(f"  saved: {table_path(cfg, NAME, '.csv')} / {path.name}")


if __name__ == "__main__":
    main()
