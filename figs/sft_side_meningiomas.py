"""SFT 側に割り当てられた髄膜腫の内訳の表（Supplementary）: サブタイプ別、grade 別、Anaplastic 対 ほかの髄膜腫。

robustness_checks.py の出力を並べるだけ（補正なし。ここでは計算しない。割り算と書式だけ）。
    行: 髄膜腫のサブタイプ（config の表示順）、Anaplastic とほかの髄膜腫（割合の Wilson の区間と、距離の差で見分ける AUC）、
        記録にある grade（EBRAINS は公開の注釈、院内は病理報告書の記載）、SFT の grade 別
    列: 院内（EBRAINS の平均で判定）と EBRAINS（院内の平均で判定）の SFT 側の数 / 数、髄膜腫の平均をサブタイプで等しい重みにした場合の数

入力: output_dir/robustness_checks/{by_subtype.csv, equal_weight_by_subtype.csv, anaplastic.csv, by_grade.csv}
出力: tables/{table S n}_sft_side_meningiomas.{csv,md}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.sft_side_meningiomas
"""
from __future__ import annotations

import math

import pandas as pd

from figs import VERSION, label
from figs.common import SITE_DISPLAY, config, out_root, table_path

NAME = "sft_side_meningiomas"
Z95 = 1.959963984540054
DASH = "—"
COND = "original"
GRADE_JA = {"1": "grade 1", "2": "grade 2", "3": "grade 3", "multiple": "grade の記載が複数", "not recorded": "grade の記載なし"}


def wil(k: int, n: int) -> str:
    p = k / n
    d = 1 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / d
    return f"{k}/{n} [{max(0.0, c - h):.3f}, {min(1.0, c + h):.3f}]"


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    root = out_root(cfg) / "robustness_checks"
    ref = cfg["reference"]
    oth = next(s for s in cfg["embedding"] if s != ref)
    E = SITE_DISPLAY[ref]
    c_in, c_eb = f"院内（{E} の平均で判定）", f"{E}（院内の平均で判定）"
    cols = ["群", c_in, c_eb, f"{c_in}、サブタイプを等しい重み", f"{c_eb}、サブタイプを等しい重み"]
    sub = pd.read_csv(root / "by_subtype.csv")
    ew = pd.read_csv(root / "equal_weight_by_subtype.csv")
    ew = ew[ew["meningioma_mean"] != "all slides"].set_index(["test", "subtype"])
    an = pd.read_csv(root / "anaplastic.csv")
    an = an[an["condition"] == COND].set_index("test")
    gr = pd.read_csv(root / "by_grade.csv", dtype={"grade": str})
    rec = [{"群": "髄膜腫のサブタイプ（SFT 側の数 / 数）", **{c: "" for c in cols[1:]}}]
    order = list(dict.fromkeys(sub["subtype"]))
    cell = lambda d, key: f"{int(d.loc[key, 'n_sft_side'])}/{int(d.loc[key, 'n'])}" if key in d.index else DASH   # noqa: E731
    s_idx = sub.set_index(["test", "subtype"])
    for s in order:
        rec.append({"群": f"  {s}", c_in: cell(s_idx, (oth, s)), c_eb: cell(s_idx, (ref, s)),
                    cols[3]: cell(ew, (oth, s)), cols[4]: cell(ew, (ref, s))})
    rec.append({"群": "Anaplastic とほかの髄膜腫（SFT 側の数 / 数 [Wilson の 95% 区間]）", **{c: "" for c in cols[1:]}})
    rec.append({"群": "  Anaplastic", c_in: wil(int(an.loc[oth, "anaplastic_sft_side"]), int(an.loc[oth, "n_anaplastic"])),
                c_eb: wil(int(an.loc[ref, "anaplastic_sft_side"]), int(an.loc[ref, "n_anaplastic"])), cols[3]: DASH, cols[4]: DASH})
    rec.append({"群": "  ほかの髄膜腫", c_in: wil(int(an.loc[oth, "other_sft_side"]), int(an.loc[oth, "n_other"])),
                c_eb: wil(int(an.loc[ref, "other_sft_side"]), int(an.loc[ref, "n_other"])), cols[3]: DASH, cols[4]: DASH})
    a = lambda t: f"{an.loc[t, 'auc_anaplastic_vs_other']:.3f} [{an.loc[t, 'auc_lo']:.3f}, {an.loc[t, 'auc_hi']:.3f}]"   # noqa: E731
    rec.append({"群": "  距離の差で Anaplastic とほかの髄膜腫を見分ける AUC [95% 区間]", c_in: a(oth), c_eb: a(ref), cols[3]: DASH, cols[4]: DASH})
    g_idx = gr.set_index(["test", "diagnosis", "grade"])
    for dx, ja in (("Meningioma", "髄膜腫"), ("SFT", "SFT")):
        rec.append({"群": f"{ja}、記録にある grade 別（SFT 側の数 / 数）", **{c: "" for c in cols[1:]}})
        for key, name in GRADE_JA.items():
            if (oth, dx, key) in g_idx.index or (ref, dx, key) in g_idx.index:
                rec.append({"群": f"  {name}", c_in: cell(g_idx, (oth, dx, key)), c_eb: cell(g_idx, (ref, dx, key)), cols[3]: DASH, cols[4]: DASH})
    table = pd.DataFrame(rec, columns=cols)
    if VERSION == "paper1/v3":
        # Supplementary の表の整理（2026-12-04）: 等しい重みの 2 列（合計は assignment_checks の表、内訳は Supplementary Results の文）と、
        # すべて SFT 側だった SFT の grade 別の行（Table 1 と Table 2 から読める）を落とす。
        cols = cols[:3]
        i = table.index[table["群"].str.startswith("SFT、記録にある grade 別")][0]
        assert all(k == n for k, n in (c.split("/") for c in table.loc[i + 1:, cols[1:]].to_numpy().ravel() if c not in (DASH, ""))), "SFT の grade 別に SFT 側でない標本がある"
        table = table.loc[:i - 1, cols]
    table.to_csv(table_path(cfg, NAME, ".csv"), index=False)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in table.iterrows():
        item = f"&emsp;{r['群'].strip()}" if r["群"].startswith("  ") else r["群"]
        if VERSION == "paper1/v3":   # 模擬査読（v3）: 行名が折り返して行がずれて見えたので、サブタイプの行名の " meningioma" を省く（md だけ。csv はそのまま）
            item = item.replace(" meningioma", "")
        lines.append(f"| {item} | " + " | ".join(str(r[c]) for c in cols[1:]) + " |")
    path = table_path(cfg, NAME, ".md")
    path.write_text("\n".join(lines) + "\n")
    print(f"  saved: {table_path(cfg, NAME, '.csv')} / {path.name}")


if __name__ == "__main__":
    main()
