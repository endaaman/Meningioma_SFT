"""サブタイプの構造の確認の表（Supplementary。2026-12-04、模擬査読の指摘への確認）。

review_noa_checks.py の出力を並べるだけ（ここでは計算しない）。
    1. コホートの中のサブタイプ間の距離の行列の、2 コホートの一致（Mantel。平行移動で値が変わらない指標）
    2. 最も近い群が同じサブタイプの別の施設であった数（26 群）と、サブタイプのラベルを並べ替えたときの偶然の水準
    3. 推定と評価を分けた平行移動（患者を半分に分け、片方で推定して、もう片方で数える）

入力: output_dir/review_noa_checks/{mantel,nearest_same_subtype,split_half}.csv
出力: tables/{table S n}_subtype_structure_checks.{csv,md}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.subtype_structure_checks
"""
from __future__ import annotations

import pandas as pd

from figs import label
from figs.common import CONDITION_LABELS_JA, CONDITIONS_FIG3, config, out_root, table_path

NAME = "subtype_structure_checks"
DASH = "—"
SET_JA = {"meningioma subtypes in both cohorts": "髄膜腫の 12 サブタイプ",
          "excluding groups with < 5 slides in either cohort": "5 枚未満の 3 群を除く 9 サブタイプ"}
SPLIT_JA = {"none": "補正なし", "translation estimated on the other half": "平行移動（もう片方の半分で推定）",
            "translation estimated on the same half": "平行移動（同じ半分で推定）"}


def pval(p: float, n_perm: int) -> str:
    return f"< {1 / n_perm:.3g}".replace("0.0001", "0.0001") if p <= 1 / n_perm + 1e-12 else f"{p:.3f}"


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    root = out_root(cfg) / "review_noa_checks"
    cols = ["確認", "設定", "値", "偶然の水準 / 比較", "p"]
    rec = []

    A = pd.read_csv(root / "mantel.csv")
    A = A[A["condition"] == "original"].set_index("set")
    for key, name in SET_JA.items():
        r = A.loc[key]
        assert int(r["n_groups"]) == (12 if "12" in name else 9), (name, r["n_groups"])
        rec.append({cols[0]: "コホートの中のサブタイプ間の距離の、2 コホートの一致（相関）", cols[1]: f"{name}（{int(r['n_pairs'])} 組）",
                    cols[2]: f"Pearson r = {r['pearson_r']:.3f}、Spearman ρ = {r['spearman_r']:.3f}", cols[3]: "並べ替えでは 0 前後",
                    cols[4]: f"{pval(r['p_pearson'], int(r['n_perm']))}、{pval(r['p_spearman'], int(r['n_perm']))}"})

    B = pd.read_csv(root / "nearest_same_subtype.csv")
    B = B[B["null"] == "slide"].set_index("condition")
    for v in CONDITIONS_FIG3:
        r = B.loc[v]
        rec.append({cols[0]: f"最も近い群が同じサブタイプの別の施設であった数（{int(r['n_groups'])} 群中）", cols[1]: CONDITION_LABELS_JA[v],
                    cols[2]: f"{int(r['observed'])}", cols[3]: f"{r['null_mean']:.1f} [{r['null_q025']:.0f}–{r['null_q975']:.0f}]",
                    cols[4]: pval(r["p"], int(r["n_perm"]))})

    C = pd.read_csv(root / "split_half.csv").set_index("correction")
    for key, name in SPLIT_JA.items():
        r = C.loc[key]
        diff = DASH
        if key == "translation estimated on the other half":
            diff = f"同じ半分で推定した場合との差 {r['diff_vs_same_half_median']:.0f} [{r['diff_vs_same_half_q025']:.0f}–{r['diff_vs_same_half_q975']:.0f}]".replace("-", "−").replace("–", "–")
        rec.append({cols[0]: f"推定と評価を分けた平行移動（患者を半分に分ける {int(r['n_draws']) // 2} 通りの分け方、両方の半分で評価。群は {int(r['n_groups_min'])}–{int(r['n_groups_max'])}、中央値 {int(r['n_groups_median'])}）",
                    cols[1]: name, cols[2]: f"{r['count_median']:.0f} [{r['count_q025']:.0f}–{r['count_q975']:.0f}]", cols[3]: diff, cols[4]: DASH})
    table = pd.DataFrame(rec)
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
