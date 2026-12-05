"""figs.sft_side_histology — SFT 側に割り当てられた院内の髄膜腫の組織像（本文用の小さい図）。

figs.misassigned_cases（Supplementary。診断と反対側に割り当てられた標本と比べる相手の SFT、各 4 パッチ）と同じ材料・同じ描き方で、
SFT 側に割り当てられた髄膜腫の行だけを、弱拡大 1 枚 ＋ 強拡大のパッチ 3 枚（候補の順位 1〜3。Supplementary の図の左 3 枚と同じ）で並べる。
パネル記号は Supplementary の図の同じ行と一致する（a, b。figs.sft_separation が b の白抜きの丸に付ける記号もこれ）。
新しい選び方・新しい計算は無い。症例番号は図に出さない。
STAT6 免疫染色の標本の像を足すときは、各行の右に列を足す（figs.misassigned_cases.draw の列を増やす。いまは HE だけ）。

入力: output_dir/misassigned_cases/{cases.csv, candidates.csv, patches/, thumbnails/}（misassigned_cases.py）
出力: fig/{番号}_sft_side_histology.{png,pdf}

Usage:
    uv run python -m figs.sft_side_histology
"""
from __future__ import annotations

import pandas as pd

from figs import label
from figs.common import config
from figs.misassigned_cases import draw, load, rows

NAME = "sft_side_histology"
ROLE = "sft_side_meningioma"
PICKS = [1, 2, 3]   # 候補の順位（Supplementary の図の左 3 枚）


def _title(r: pd.Series, recorded: bool = True) -> str:
    """見出し（診断、記載のある grade、距離の差）。Supplementary の図の見出しを短くしたもの。"""
    grade = (f", CNS WHO grade {int(r.grade)}" if pd.notna(r.grade) else "") if recorded else ", grade not recorded"
    diff = f"{r.margin:+.2f}".replace("-", "−")
    return f"{r.subtype}{grade} — assigned to the SFT side (distance difference {diff})"


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    _, cases, _ = load(cfg)
    all_rows = rows(cases)
    keys = [k for k in all_rows if k[0] == ROLE]
    # パネル記号が Supplementary の図（全行）と同じになるのは、SFT 側の髄膜腫が先頭に並ぶときだけ
    assert keys and all_rows[:len(keys)] == keys, "SFT 側の髄膜腫が misassigned_cases の図の先頭の行でない（パネル記号がずれる）"
    assert all(cases.loc[k, "diagnosis"] == "Meningioma" and cases.loc[k, "assigned"] == "SFT" for k in keys)
    draw(cfg, NAME, row_keys=keys, pick_default=PICKS, title=_title)


if __name__ == "__main__":
    main()
