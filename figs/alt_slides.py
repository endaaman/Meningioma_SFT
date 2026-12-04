"""同じ検体の別の HE 標本での距離の差と割り当ての表（Supplementary。2026-12-04）。

alt_slides.py の出力のうち、3 検体 13 枚（診断と反対側に割り当てられた院内の髄膜腫 2 検体と、比較のための SFT 1 検体の、
症例フォルダにある HE 標本すべて）を並べるだけ（ここでは計算しない）。距離の差は補正なし、EBRAINS の平均。症例番号は出さない。
    検体の呼び名: 診断名と、誤判定例の組織像の図（misassigned_cases）にある検体はその図の番号と段の記号。
        比較のための SFT は、その図の SFT とは別の検体なので、図の記号を付けない。
    解析に用いる標本を対応表（config の slide_override.table）で指定している症例は、この表に出さない
        （out/alt_slides/slides.csv には残る。ken の決定 2026-12-04）。
    解析に用いた標本の距離の差は、コホートの値（stat6_case.py の出力。図と同じ値）を載せる。ほかの標本は alt_slides.py が同じ手順で
    埋め込み直した値（解析に用いた標本を埋め込み直した値との差は 0.002 未満。alt_slides.py の repro.csv）。

入力: output_dir/alt_slides/slides.csv、output_dir/stat6/cases.csv、output_dir/misassigned_cases/cases.csv、config の slide_override.table
出力: tables/{table S n}_alt_slides.{csv,md}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.alt_slides
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from figs import MAIN, SUPP, label
from figs.common import config, out_root, table_path
from figs.misassigned_cases import rows as misassigned_rows

NAME = "alt_slides"
CONDITION = "original"
BLOCK_JA = {"2_recut": "2（再薄切）"}
SIDE_JA = {"SFT": "SFT 側", "Meningioma": "髄膜腫側"}


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    root = out_root(cfg)
    d = pd.read_csv(root / "alt_slides" / "slides.csv", dtype={"case_id": str, "block": str})
    cohort = pd.read_csv(root / "stat6" / "cases.csv", dtype={"case_id": str})
    cohort = cohort[(cohort["condition"] == CONDITION) & (cohort["centroid_site"] == cfg["reference"])].set_index("case_id")
    over = pd.read_csv(cfg["slide_override"]["table"], dtype={"case_id": str})
    over_slide = {r.case_id: Path(r.wsi_path).name for r in over.itertuples()}
    mis = pd.read_csv(root / "misassigned_cases" / "cases.csv", dtype={"case_id": str})
    fig = label("misassigned_cases") if "misassigned_cases" in MAIN + SUPP else None
    letter = {mis[(mis["role"] == role) & (mis["order"] == order)]["case_id"].iloc[0]: "abcdefgh"[i]
              for i, (role, order) in enumerate(misassigned_rows(mis))}

    # 解析に用いる標本を対応表で指定している症例は、この表に出さない（ken の決定 2026-12-04）
    d = d[~d["case_id"].isin(over_slide)].copy()
    d["used"] = d["adopted"].astype(bool)
    assert (d.groupby("case_id")["used"].sum() == 1).all(), "解析に用いた標本が症例ごとに 1 枚でない"

    def case_name(case: str) -> str:
        c = cohort.loc[case]
        dx = "SFT" if c["diagnosis"] == "SFT" else c["subtype"]
        tag = f"（Supplementary {fig}{letter[case]}）" if fig and case in letter else ""
        return f"{dx}{tag}"

    # 並び: 図の段の順（a, b, c）→ 図に無い検体（比較のための SFT）
    def case_key(case: str) -> tuple:
        return (0, letter[case]) if case in letter else (1, 0)

    rec = []
    n_other = 0
    for case in sorted(d["case_id"].unique(), key=case_key):
        g = d[d["case_id"] == case]
        name = case_name(case)
        if case not in letter:   # 図に無い検体（比較のための SFT）は、STAT6 の記載と役で区別する。誤判定例の図の SFT（d）とは別の検体
            n_other += 1
            stat6 = {"SFT_STAT6pos": "STAT6 核陽性", "SFT_untested": "STAT6 記載なし"}[cohort.loc[case, "group_text"]]
            ref = ["abcdefgh"[i] for i, (role_, _) in enumerate(misassigned_rows(mis)) if role_ == "reference_sft"]   # 図の SFT の段
            role = "比較のための検体" + (f"。Supplementary {fig}{ref[0]} とは別の検体" if fig and fig.startswith("Fig S") and ref else "")
            name = f"{name}（{stat6}、{role}）"
        for r in g.itertuples():
            margin = r.margin
            if r.used:
                assert abs(cohort.loc[case, "margin"] - r.margin) < 0.01, (name, cohort.loc[case, "margin"], r.margin)
                margin = cohort.loc[case, "margin"]
            assert (margin > 0) == (r.assigned == "SFT")
            rec.append({"検体": name, "標本（ブロック）": BLOCK_JA.get(r.block, r.block), "解析に使用": "○" if r.used else "",
                        "パッチ数": f"{int(r.n_patches):,}", "距離の差": f"{margin:+.2f}".replace("-", "−"), "割り当て": SIDE_JA[r.assigned]})
    table = pd.DataFrame(rec)
    assert len(table) == 13 and table["検体"].nunique() == 3 and n_other == 1, (len(table), table["検体"].nunique(), n_other)
    table.to_csv(table_path(cfg, NAME, ".csv"), index=False)
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in table.iterrows()]
    path = table_path(cfg, NAME, ".md")
    path.write_text("\n".join(lines) + "\n")
    print(table.to_string(index=False))
    print(f"  saved: {table_path(cfg, NAME, '.csv')} / {path.name}")


if __name__ == "__main__":
    main()
