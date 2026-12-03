"""コホートから除外した EBRAINS の 1 患者の 3 枚を UMAP に写した図（Supplementary。paper1/v2 以降）。

描画は figs/umap_held_out.py の build をそのまま使う（a 補正なし / b 平行移動、3 枚の近くの拡大 ＋ 全体の inset）。
paper0/v3 と paper1/v1 では本文の図（pathology_checks の a–b）だったものを、2026-12-03 に Supplementary へ分けた。

入力: output_dir/umap/{original,centroid}/{coords,heldout_coords}.csv（umap_plot.py）
出力: fig/{fig S n}_excluded_patient.{png,pdf}（番号は figs/__init__.py）

Usage:
    uv run python -m figs.excluded_patient
"""
from __future__ import annotations

from figs import label
from figs.common import config, save
from figs.umap_held_out import build

NAME = "excluded_patient"


def main() -> None:
    print(f"[{label(NAME)}] {NAME}")
    cfg = config()
    save(build(cfg), cfg, NAME)


if __name__ == "__main__":
    main()
