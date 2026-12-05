"""データセットの表（Table 1）に grade の内訳を足したもの（paper1/v2 以降）。

figs/cohort.py と同じ内容（施設ごとのスライド数・患者数・SFT / 髄膜腫・年齢性別・サブタイプの内訳）の下に、記録にある grade の内訳を並べる。
grade は robustness_checks.py の出力（EBRAINS = 公開の注釈の grade（WHO 2016）、院内 = 病理報告書の記載にある grade の語）。
paper1/v4 以降（V4_LAYOUT）は、院内の髄膜腫で記載の無い標本を診断名から補った内訳（grade_counts_filled.csv。規則は utils/grade.py。
ken 2026-12-05: 補わない理由が無い）を使い、見出しは "WHO grade"、決まらない標本の行は "Unknown"。
paper1/v3 以前は記載のまま（grade_counts.csv。記載の無い例・1 つの記載に違う grade が複数ある例もそのまま数える）。列の見出しは施設の表示名。

入力: output_dir/dataset/table1.csv（dataset.py）、output_dir/robustness_checks/{grade_counts.csv, grade_counts_filled.csv}（robustness_checks.py）
出力: tables/{table n}_cohort_grades.{csv,md}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.cohort_grades
"""
from __future__ import annotations

import pandas as pd

from figs import V4_LAYOUT, label
from figs.common import SITE_DISPLAY, config, out_root, table_path

NAME = "cohort_grades"
GRADES = [("1", "Grade 1"), ("2", "Grade 2"), ("3", "Grade 3"), ("multiple", "More than one grade stated"),
          ("not recorded", "Unknown" if V4_LAYOUT else "Not recorded")]


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    table = pd.read_csv(out_root(cfg) / "dataset" / "table1.csv", dtype=str, keep_default_na=False)
    sites = [c for c in table.columns if c != "item"]
    g = pd.read_csv(out_root(cfg) / "robustness_checks" / ("grade_counts_filled.csv" if V4_LAYOUT else "grade_counts.csv"), dtype={"grade": str})
    n_slides = table.set_index("item").loc["Slides", sites].astype(int)
    assert (g.groupby("site")["n"].sum().loc[sites] == n_slides).all()

    rows = table.to_dict("records")
    for dx in ("Meningioma", "SFT"):
        rows.append({"item": f"{dx}, WHO grade (slides)" if V4_LAYOUT else f"{dx}, WHO grade as recorded (slides)", **{s: "" for s in sites}})
        d = g[g["diagnosis"] == dx].set_index(["grade", "site"])["n"]
        for key, name in GRADES:
            counts = {s: int(d.get((key, s), 0)) for s in sites}
            if any(counts.values()):
                rows.append({"item": f"  {name}", **{s: str(v) for s, v in counts.items()}})
    out = pd.DataFrame(rows, columns=["item"] + sites)
    out.to_csv(table_path(cfg, NAME, ".csv"), index=False)

    lines = ["| | " + " | ".join(SITE_DISPLAY.get(s, s) for s in sites) + " |", "|---|" + "---|" * len(sites)]
    for r in rows:
        item = f"&emsp;{r['item'].strip()}" if r["item"].startswith("  ") else r["item"]
        lines.append(f"| {item} | " + " | ".join(r[s] for s in sites) + " |")
    path = table_path(cfg, NAME, ".md")
    path.write_text("\n".join(lines) + "\n")
    print(f"  saved: {table_path(cfg, NAME, '.csv')} / {path.name}")


if __name__ == "__main__":
    main()
