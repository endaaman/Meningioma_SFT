"""施設をまたいだサブタイプの対応の表（Supplementary。paper1/v3 で dendrogram_sensitivity と subtype_structure_checks の中段を 1 つにまとめたもの、2026-12-04）。

既存の出力を並べるだけ（ここでは計算しない）。数は髄膜腫の群について示す（SFT は樹形図に含め、数からは除く）。
    行 1〜8: 樹形図で同じサブタイプの 2 施設が隣り合った数と、最初に互いと併合された数 × 群の集合（全群 / 5 枚未満の群を除く /
             Atypical・Anaplastic を除く / その両方を除く）
    行 9:    26 の群（13 群 × 2 施設）のうち、最も近い群が同じサブタイプの別の施設であった数。括弧内は、各コホートの中でスライドの
             サブタイプのラベルを並べ替えたときの平均（偶然の水準）
    列: 5 条件（補正なし、Macenko 法、GAN、ComBat、平行移動）
paper1/v4: 全群の 3 行（隣り合った数、最初に互いと併合された数、最も近い群の数）× 5 条件だけ（V4_LAYOUT。v3 の出力は変えない）。
セルは「点推定 [95% 区間]」。区間は患者単位の復元抽出 1,000 回（dendrogram_bootstrap.py の pairs_bootstrap.csv。数え方は同じで、
点推定がこの表の値と一致することを assert する）。
外したもの（subtype_structure_checks にあった）: コホートの中のサブタイプ間の距離の相関（Mantel）と、患者を半分に分けた確認
（本文と Supplementary Results の文にある）。

入力: output_dir/robustness_checks/dendrogram_sensitivity.csv、output_dir/review_noa_checks/nearest_same_subtype.csv、
      output_dir/dendrogram/pairs_bootstrap.csv（paper1/v4 の区間）
出力: tables/{table S n}_subtype_correspondence.{csv,md}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.subtype_correspondence
"""
from __future__ import annotations

import pandas as pd

from figs import V4_LAYOUT, label
from figs.common import CONDITION_LABELS_JA, CONDITIONS_FIG3, config, out_root, table_path
from figs.dendrogram_sensitivity import SETS_JA

NAME = "subtype_correspondence"


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    root = out_root(cfg)
    d = pd.read_csv(root / "robustness_checks" / "dendrogram_sensitivity.csv")
    conds = [c for c in CONDITIONS_FIG3 if c in set(d["condition"])]
    cols = ["数え方", "群の集合", "髄膜腫の群の数"] + [CONDITION_LABELS_JA[c] for c in conds]
    rec = []
    for col, name in (("adjacent_pairs_meningioma", "樹形図で 2 施設が隣り合った数"), ("sister_pairs_meningioma", "樹形図で 2 施設が最初に互いと併合された数")):
        for key, ja in SETS_JA.items():
            g = d[d["set"] == key].set_index("condition")
            rec.append({"数え方": name, "群の集合": ja, "髄膜腫の群の数": int(g["n_meningioma_groups"].iloc[0]),
                        **{CONDITION_LABELS_JA[c]: str(int(g.loc[c, col])) for c in conds}})
    B = pd.read_csv(root / "review_noa_checks" / "nearest_same_subtype.csv")
    B = B[B["null"] == "slide"].set_index("condition")
    n_groups = int(B["n_groups"].iloc[0])
    rec.append({"数え方": f"最も近い群が同じサブタイプの別の施設であった数（{n_groups} 群中。括弧内は並べ替えでの平均）",
                "群の集合": "両コホートにある全群と SFT（13 群 × 2 施設）", "髄膜腫の群の数": "—",
                **{CONDITION_LABELS_JA[c]: f"{int(B.loc[c, 'observed'])}（{B.loc[c, 'null_mean']:.1f}）" for c in conds}})
    table = pd.DataFrame(rec, columns=cols)
    if V4_LAYOUT:
        # paper1/v4（2026-12-05、ken「サプリのtableも多すぎる」）: 両コホートにある全群の 3 行（隣り合った数、最初に互いと併合された数、
        # 最も近い群が同じサブタイプの別の施設であった数）× 5 条件だけにする。群を除いて作り直した樹形図の行と、並べ替えでの平均は外す。
        table = table[table["群の集合"].str.startswith("両コホートにある全群")].copy()
        table["数え方"] = ["樹形図で 2 施設が隣り合った数（髄膜腫の 12 群中）", "樹形図で 2 施設が最初に互いと併合された数（髄膜腫の 12 群中）",
                         f"最も近い群が同じサブタイプの別の施設であった数（SFT を含む {n_groups} 群中）"]
        assert list(table["髄膜腫の群の数"]) == [12, 12, "—"], table["髄膜腫の群の数"].tolist()
        boot = pd.read_csv(root / "dendrogram" / "pairs_bootstrap.csv").set_index("condition")
        for c in conds:
            point = table[CONDITION_LABELS_JA[c]].str.replace(r"（.*）$", "", regex=True)
            cells = []
            for p, k in zip(point, ("adjacent_pairs_meningioma", "sister_pairs_meningioma", "nn_any_same_other")):
                assert int(p) == int(boot.loc[c, f"{k}_point"]), (c, k, p, boot.loc[c, f"{k}_point"])
                cells.append(f"{p} [{boot.loc[c, f'{k}_q025']:.0f}–{boot.loc[c, f'{k}_q975']:.0f}]")
            table[CONDITION_LABELS_JA[c]] = cells
        cols = ["数え方"] + [CONDITION_LABELS_JA[c] for c in conds]
        table = table[cols].reset_index(drop=True)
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
