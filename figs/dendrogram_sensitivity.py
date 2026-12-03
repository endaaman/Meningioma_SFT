"""樹形図の感度分析の表（Supplementary）: 例数の少ない群と、grade を規定する群（Atypical・Anaplastic）を除いて樹形図を作り直したときの組の数。

robustness_checks.py の出力を並べるだけ（ここでは計算しない）。数は髄膜腫の群について示す（SFT は樹形図に含め、数からは除く）。
    行: 群の集合（両コホートにある全群 / どちらかで 5 枚未満の群を除く / Atypical・Anaplastic を除く / その両方を除く）
    列: 条件ごとの「隣り合う組（葉の並び）」と「最初に互いと併合された組」

入力: output_dir/robustness_checks/dendrogram_sensitivity.csv
出力: tables/{table S n}_dendrogram_sensitivity.{csv,md}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.dendrogram_sensitivity
"""
from __future__ import annotations

import pandas as pd

from figs import label
from figs.common import CONDITION_LABELS_JA, CONDITIONS_FIG3, config, out_root, table_path

NAME = "dendrogram_sensitivity"
SETS_JA = {"all groups in both cohorts": "両コホートにある全群",
           "excluding groups with < 5 slides in either cohort": "どちらかのコホートで 5 枚未満の群（Metaplastic、Chordoid、Rhabdoid）を除く",
           "excluding Atypical / Anaplastic": "Atypical と Anaplastic を除く",
           "excluding groups with < 5 slides and Atypical / Anaplastic": "5 枚未満の群と Atypical、Anaplastic を除く"}


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    d = pd.read_csv(out_root(cfg) / "robustness_checks" / "dendrogram_sensitivity.csv")
    conds = [c for c in CONDITIONS_FIG3 if c in set(d["condition"])]
    cols = ["群の集合", "髄膜腫の群の数", "数え方"] + [CONDITION_LABELS_JA[c] for c in conds]
    rec = []
    for key, ja in SETS_JA.items():
        g = d[d["set"] == key].set_index("condition")
        n = int(g["n_meningioma_groups"].iloc[0])
        for col, name in (("adjacent_pairs_meningioma", "隣り合う組"), ("sister_pairs_meningioma", "最初に互いと併合された組")):
            rec.append({"群の集合": ja, "髄膜腫の群の数": n, "数え方": name, **{CONDITION_LABELS_JA[c]: int(g.loc[c, col]) for c in conds}})
    table = pd.DataFrame(rec, columns=cols)
    table.to_csv(table_path(cfg, NAME, ".csv"), index=False)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in table.iterrows()]
    path = table_path(cfg, NAME, ".md")
    path.write_text("\n".join(lines) + "\n")
    print(f"  saved: {table_path(cfg, NAME, '.csv')} / {path.name}")


if __name__ == "__main__":
    main()
