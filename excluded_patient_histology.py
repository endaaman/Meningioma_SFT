"""excluded_patient_histology.py — コホートから除外した EBRAINS の 1 患者の 3 枚の組織像（弱拡大と代表パッチ）を切り出す。

3 枚は config の held_out（held_out_case.py と同じ）。並びと呼び名は figs/umap_held_out.py の ORDER（1 SFT 初発 / 2 Atypical meningioma /
3 SFT 再発）。新しい分類はしない: 距離の差は held_out_case.py の出力（TITAN、補正なし、EBRAINS の平均）をそのまま写す。

パッチの選び方は misassigned_cases.py と同じ規則（select_patches）: スライドのパッチ埋め込み（CONCH v1.5）の平均にユークリッド距離で
近い順に、白画素率 ≤ paper_patches.max_white_ratio、既に選んだパッチから MIN_SPACING パッチ分以上離れたものを N_CANDIDATES 枚。
機械的に選ぶだけで、病理医は選んでいない。弱拡大はスライド全体のサムネイル（元 WSI を openslide で読む。NFS は読むだけ）。

出力:
    out/excluded_patient/slides.csv        order, case_id, label, diagnosis, d_sft, d_men, margin, assigned, thumb_scale, wsi_mpp, patch_mpp, patch_size, n_patches,
                                           level_used, coord_downsample（パッチの座標 x, y は level_used の画素。level 0 へはこれを掛ける）
    out/excluded_patient/candidates.csv    case_id, rank, patch_index, x, y, distance, white_ratio
    out/excluded_patient/patches/{case}/rank{k}.png、thumbnails/{case}.png
    out/excluded_patient/candidate_sheets/slide{n}.png   候補の一覧（内部用。差し替えを選ぶため）

Usage:
    uv run python excluded_patient_histology.py
"""
from __future__ import annotations

from pathlib import Path

import h5py
import openslide
import pandas as pd
from PIL import Image

from figs.umap_held_out import ORDER
from misassigned_cases import contact_sheet, select_patches, thumbnail
from paper_patches import load_wsi_index
from utils.loader import load_config

CONDITION = "original"
AGGREGATOR = "titan"


def main() -> None:
    cfg = load_config()
    site = cfg["reference"]
    held = set(cfg["held_out"][site])
    assert {c for c, _ in ORDER} == held, f"figs/umap_held_out.ORDER と config の held_out が合わない: {held}"
    out = Path(cfg["output_dir"]) / "excluded_patient"
    for sub in ("thumbnails", "candidate_sheets"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    wsi_index = load_wsi_index(cfg, site)
    s = pd.read_csv(Path(cfg["output_dir"]) / "held_out_case" / "summary.csv")
    s = s[(s.aggregator == AGGREGATOR) & (s.condition == CONDITION) & (s.centroid_site == site)].set_index("case_id")
    tile_model = cfg["embedding"][site]["tile_model"]

    rows, cand_rows = [], []
    for n, (case, text) in enumerate(ORDER, start=1):
        wsi = wsi_index[case]
        picked = select_patches(cfg, case, wsi, site=site)
        pdir = out / "patches" / case
        pdir.mkdir(parents=True, exist_ok=True)
        for p in picked:
            Image.fromarray(p["img"]).save(pdir / f"rank{p['rank']}.png")
            cand_rows.append({k: v for k, v in p.items() if k != "img"})
        thumb, scale, mpp0 = thumbnail(wsi)
        thumb.save(out / "thumbnails" / f"{case}.png")
        with h5py.File(Path(cfg["embedding"][site]["original"]) / f"{case}.h5", "r") as f:
            a = f[tile_model].attrs
            level = int(a["level_used"])
            meta = {"thumb_scale": scale, "wsi_mpp": mpp0, "patch_mpp": float(a["mpp"]), "patch_size": int(a["patch_size"]),
                    "n_patches": int(a["patch_count"]), "level_used": level}
        with openslide.OpenSlide(wsi) as slide:   # パッチの座標は level_used の画素の単位（EBRAINS は level 1）。level 0 に直す倍率
            meta["coord_downsample"] = float(slide.level_downsamples[level])
        r = s.loc[case]
        rows.append({"order": n, "case_id": case, "label": text, "diagnosis": r.diagnosis, "d_sft": r.d_sft, "d_men": r.d_men,
                     "margin": r.margin, "assigned": r.assigned, **meta})
        contact_sheet(picked, f"{n} {text}  margin {r.margin:+.2f}", out / "candidate_sheets" / f"slide{n}.png")
        print(f"  {n} {text:46} margin {r.margin:+.3f}  {r.assigned:10} patches {meta['n_patches']}  candidates {len(picked)}")
    pd.DataFrame(rows).to_csv(out / "slides.csv", index=False)
    pd.DataFrame(cand_rows).to_csv(out / "candidates.csv", index=False)
    print(f"saved: {out}/")


if __name__ == "__main__":
    main()
