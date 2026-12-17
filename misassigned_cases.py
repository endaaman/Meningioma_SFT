"""misassigned_cases.py — SFT 対 髄膜腫で反対側に割り当てられた院内の症例の組織像（弱拡大と代表パッチ）を切り出す。

対象は、補正なし・EBRAINS の平均で判定したとき（stat6_case.py の出力 out/stat6/cases.csv、condition = original、
centroid_site = ebrains）に診断と反対側に割り当てられた院内の症例。新しい分類はしない（割り当てと距離の差は既存の出力のまま）。
比べる相手として、正しく割り当てられた SFT（報告書に STAT6 核陽性の記載がある例）のうち、距離の差がその群の中央値に最も近い 1 例を規則で選ぶ。
（髄膜腫の側の比べる相手は置かない。SFT 側に入った髄膜腫で最も多いサブタイプ = Anaplastic の、距離の差が中央値に最も近い 1 例を
同じ規則で出したところ、候補のパッチ 8 枚がどれも脳実質のように見え、比べる相手にならなかったため。Claude の目視で、病理医の確認はまだ。2026-12-03）

パッチの選び方（paper_patches.py と同じ流儀を 1 枚のスライドの中に当てる）:
    スライドのパッチ埋め込み（CONCH v1.5、original h5 の {tile_model}/features）の平均を中心とし、中心にユークリッド距離で
    近い順に、白画素率（wsi-toolbox の ptp 法）≤ paper_patches.max_white_ratio、かつ既に選んだパッチから MIN_SPACING パッチ分
    以上離れたものを N_CANDIDATES 枚選ぶ（隣り合う似たパッチが並ばないようにするため）。図は上位から使う（figs/misassigned_cases.py の PICK）。
弱拡大はスライド全体のサムネイル（元 WSI を openslide で読む。NFS は読むだけ）。

あわせて、逆向き（院内の平均で EBRAINS を判定、nc.py の predictions.csv）で SFT 側に入った EBRAINS の髄膜腫を
サブタイプ別に数える（条件ごと。既存の予測を数えるだけ）。

出力:
    out/misassigned_cases/cases.csv            role, case_id, diagnosis, subtype, grade, recurrence, stat6, margin, assigned, …（症例番号を含む。内部用）
    out/misassigned_cases/candidates.csv       case_id, rank, patch_index, x, y, distance, white_ratio
    out/misassigned_cases/patches/{case}/rank{k}.png、thumbnails/{case}.png
    out/misassigned_cases/false_sft_by_subtype.csv   施設 × 条件 × サブタイプ: SFT 側に入った髄膜腫の数 / そのサブタイプの数
    {paper.dir}/{version}/patch_candidates_misassigned/{role}.png   候補の一覧（ken が差し替えを選ぶため。本文には使わない）

Usage:
    uv run python misassigned_cases.py
"""
from __future__ import annotations

import re
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import openslide
import pandas as pd
from PIL import Image

from paper_patches import load_wsi_index, read_patches, white_ratio
from utils.display import CONDITIONS_FIG3
from utils.grade import GRADE_SET_BY_DIAGNOSIS, grade_by_diagnosis
from utils.loader import load_config, paper_dir

N_CANDIDATES = 8      # 症例ごとの候補数
MIN_SPACING = 4.0     # 既に選んだパッチからの最小の距離（パッチの辺の長さを 1 として）
THUMB_LONG = 2000     # サムネイルの長辺（px）
CONDITION = "original"
SITE = "patho2"


def _grade(subtype: str, text: str) -> str:
    """CNS WHO grade。Atypical = 2・Anaplastic = 3 は診断名から（報告書の記載によらない。規則は utils/grade.py）。
    ほかは診断の記載に grade があればそれ。"""
    if subtype in GRADE_SET_BY_DIAGNOSIS:
        return grade_by_diagnosis(subtype)
    m = re.search(r"grade\s*([1-4]|I{1,3}V?)\b", text, flags=re.I)
    if m:
        g = m.group(1).upper()
        return {"I": "1", "II": "2", "III": "3", "IV": "4"}.get(g, g)
    return ""


def _stat6(group_text: str) -> str:
    return {"SFT_STAT6pos": "nuclear positive", "SFT_untested": "not recorded",
            "Men_STAT6tested": "nuclear negative", "Men_untested": "not recorded"}[group_text]


def pick_cases(cfg: dict) -> pd.DataFrame:
    d = pd.read_csv(Path(cfg["output_dir"]) / "stat6" / "cases.csv")
    o = d[(d.condition == CONDITION) & (d.centroid_site == cfg["reference"])].copy()
    mis = o[o.assigned != o.diagnosis]
    sft_miss = mis[mis.diagnosis == "SFT"].sort_values("margin")
    men_miss = mis[mis.diagnosis == "Meningioma"].sort_values("margin", ascending=False)
    rows = [("missed_sft", r) for r in sft_miss.itertuples()] + [("sft_side_meningioma", r) for r in men_miss.itertuples()]

    def median_case(sub: pd.DataFrame) -> pd.Series:
        ok = sub[sub.assigned == sub.diagnosis]
        return ok.iloc[(ok.margin - sub.margin.median()).abs().argsort(kind="stable").iloc[0]]

    # 比べる相手は、報告書に STAT6 核陽性の記載がある SFT から選ぶ（標本の見直しで核陽性を確かめた例 = stat6_source が
    # "slide review" の例は、この選択には入れない。2026-12-04 に見直しの 1 例が群に加わっても、選ばれる症例が変わらないようにするため）。
    rep = o[(o.group_text == "SFT_STAT6pos") & (o.stat6_source == "report")] if "stat6_source" in o else o[o.group_text == "SFT_STAT6pos"]
    refs = [("reference_sft", median_case(rep))]

    src = pd.read_csv(cfg["stat6"]["source"], usecols=["case_id", "original_diagnosis"]).drop_duplicates("case_id")
    text = dict(zip(src.case_id, src.original_diagnosis.fillna("").astype(str)))
    out = []
    counter: dict[str, int] = {}
    for role, r in rows + [(k, v) for k, v in refs]:
        counter[role] = counter.get(role, 0) + 1
        t = text.get(r.case_id, "")
        out.append({"role": role, "order": counter[role], "case_id": r.case_id, "diagnosis": r.diagnosis, "subtype": r.subtype,
                    "grade": _grade(r.subtype, t), "recurrence": bool(re.search(r"recurren", t, flags=re.I)),
                    "stat6": _stat6(r.group_text), "d_sft": r.d_sft, "d_men": r.d_men, "margin": r.margin,
                    "assigned": r.assigned})
    return pd.DataFrame(out)


def select_patches(cfg: dict, case: str, wsi: str | None, site: str = SITE) -> list[dict]:
    emb = Path(cfg["embedding"][site]["original"]) / f"{case}.h5"
    tile_model = cfg["embedding"][site]["tile_model"]
    size = cfg["gan"]["patch_size"]
    max_white = cfg["paper_patches"].get("max_white_ratio", 0.10)
    with h5py.File(emb, "r") as f:
        feats = f[f"{tile_model}/{cfg['keys']['tile_features']}"][:]
        coords = f[f"{tile_model}/coordinates"][:]
        psize = int(f[tile_model].attrs["patch_size"])
    dist = np.linalg.norm(feats - feats.mean(axis=0), axis=1)
    picked: list[dict] = []
    for i in np.argsort(dist, kind="stable"):
        xy = coords[i].astype(float)
        if any(np.linalg.norm(xy - np.array([p["x"], p["y"]])) < MIN_SPACING * psize for p in picked):
            continue
        img = read_patches(emb, [int(i)], tile_model, size, wsi)[0]
        wr = white_ratio(img)
        if wr > max_white:
            continue
        picked.append({"case_id": case, "rank": len(picked) + 1, "patch_index": int(i), "x": int(xy[0]), "y": int(xy[1]),
                       "distance": float(dist[i]), "white_ratio": float(wr), "img": img})
        if len(picked) == N_CANDIDATES:
            break
    return picked


def thumbnail(wsi: str) -> tuple[Image.Image, float, float]:
    """(サムネイル, level 0 の 1 px がサムネイルの何 px か, level 0 の mpp)。"""
    slide = openslide.OpenSlide(wsi)
    w, h = slide.dimensions
    scale = THUMB_LONG / max(w, h)
    img = slide.get_thumbnail((round(w * scale), round(h * scale))).convert("RGB")
    mpp = float(slide.properties[openslide.PROPERTY_NAME_MPP_X])
    slide.close()
    return img, img.size[0] / w, mpp


def false_sft_by_subtype(cfg: dict) -> pd.DataFrame:
    """SFT 側に入った髄膜腫をサブタイプ別に数える（既存のスライドごとの出力を数えるだけ）。"""
    root = Path(cfg["output_dir"])
    ref = cfg["reference"]
    rows = []
    # 院内（EBRAINS の平均で判定）: out/stat6/cases.csv
    d = pd.read_csv(root / "stat6" / "cases.csv")
    d = d[(d.centroid_site == ref) & (d.diagnosis == "Meningioma")]
    for cond, g in d.groupby("condition"):
        for st, s in g.groupby("subtype"):
            rows.append({"evaluated_site": SITE, "condition": cond, "subtype": st, "n": len(s), "n_sft_side": int((s.assigned == "SFT").sum())})
    # EBRAINS（院内の平均で判定）: out/nc/binary/trained_by_patho2/{条件}/predictions.csv（true / pred は 0 = 髄膜腫、1 = SFT）
    lab = pd.read_csv(cfg["label"][ref]["subtype"])
    col = next(c for c in cfg.get("subtype_cols", ["subtype"]) if c in lab.columns)
    for cond in CONDITIONS_FIG3:
        p = root / "nc" / "binary" / f"trained_by_{SITE}" / cond / "predictions.csv"
        if not p.exists():
            continue
        m = pd.read_csv(p).merge(lab[["case_id", col]], on="case_id", validate="one_to_one")
        m = m[m.true == 0]
        for st, s in m.groupby(col):
            rows.append({"evaluated_site": ref, "condition": cond, "subtype": st, "n": len(s), "n_sft_side": int((s.pred == 1).sum())})
    return pd.DataFrame(rows)


def contact_sheet(picked: list[dict], title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, len(picked), figsize=(2.2 * len(picked), 2.7), squeeze=False)
    for ax, p in zip(axes.flat, picked):
        ax.imshow(p["img"])
        ax.set_title(f"#{p['rank']}  d={p['distance']:.2f}  white={p['white_ratio']:.0%}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    out = Path(cfg["output_dir"]) / "misassigned_cases"
    (out / "thumbnails").mkdir(parents=True, exist_ok=True)
    sheets = paper_dir(cfg) / "patch_candidates_misassigned"
    sheets.mkdir(parents=True, exist_ok=True)
    wsi_index = load_wsi_index(cfg, SITE)

    cases = pick_cases(cfg)
    cand_rows, meta = [], []
    for r in cases.itertuples():
        wsi = wsi_index[r.case_id]
        picked = select_patches(cfg, r.case_id, wsi)
        pdir = out / "patches" / r.case_id
        pdir.mkdir(parents=True, exist_ok=True)
        for p in picked:
            Image.fromarray(p["img"]).save(pdir / f"rank{p['rank']}.png")
            cand_rows.append({k: v for k, v in p.items() if k != "img"})
        thumb, scale, mpp0 = thumbnail(wsi)
        thumb.save(out / "thumbnails" / f"{r.case_id}.png")
        with h5py.File(Path(cfg["embedding"][SITE]["original"]) / f"{r.case_id}.h5", "r") as f:
            a = f[cfg["embedding"][SITE]["tile_model"]].attrs
            meta.append({"thumb_scale": scale, "wsi_mpp": mpp0, "patch_mpp": float(a["mpp"]), "patch_size": int(a["patch_size"]),
                         "n_patches": int(a["patch_count"])})
        contact_sheet(picked, f"{r.role} {r.order}: {r.case_id}  {r.subtype}  margin {r.margin:+.2f}", sheets / f"{r.role}_{r.order}.png")
        print(f"  {r.role:22} {r.order}  {r.subtype:24} grade {r.grade or '-':2} STAT6 {r.stat6:17} margin {r.margin:+.3f}  "
              f"patches {len(picked)}")
    cases = pd.concat([cases, pd.DataFrame(meta)], axis=1)
    cases.to_csv(out / "cases.csv", index=False)
    pd.DataFrame(cand_rows).to_csv(out / "candidates.csv", index=False)

    fs = false_sft_by_subtype(cfg)
    fs.to_csv(out / "false_sft_by_subtype.csv", index=False)
    for site, g in fs[fs.condition == CONDITION].groupby("evaluated_site"):
        hit = g[g.n_sft_side > 0].sort_values("n_sft_side", ascending=False)
        print(f"  SFT-side meningiomas, {site} ({CONDITION}): total {int(g.n_sft_side.sum())} — "
              + ", ".join(f"{s.subtype} {s.n_sft_side}/{s.n}" for s in hit.itertuples()))
    print(f"saved: {out}/ and {sheets}/")


if __name__ == "__main__":
    main()
