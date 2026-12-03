"""alt_slides.py — 反対側に割り当てられた院内の症例（out/misassigned_cases/cases.csv の 5 例）の、採用スライド以外の HE を埋め込んで割り当てを見る。

コホートは 1 症例 1 枚で、採用スライドは annotation.csv（config の paper_patches.wsi_index.patho2）の wsi_path が決めている（ほとんどが
症例フォルダの #1_HE）。同じ症例フォルダ（/mnt/server41/脳腫瘍レビュー/<年>/<症例>/）には別ブロックの HE もあるので、それを全部
（ファイル名で HE と判定したもの = patho2_gliomas_extract.classify。recut HE も含む）コホートと同じ流れで埋め込み、
コホートと同じ計算で割り当てる。

埋め込み（コホートの original h5 と同じ設定。h5 の属性で確かめてから使う）:
    wsi-toolbox 0.7.0 の FeatureExtractionCommand(model = preset = "conch15_768")。旧名の preset で、CONCH v1.5 の proj
    （attn-pool 射影 768 次元、TITAN の入力）を conch15_768/features に書く（コホートの h5 と同じ置き場）。パッチ 512 px、
    target_mpp 0.5（native の level のうち 0.5 に最も近いものをそのまま読み、拡大縮小しない）、白の判定は ptp 法（既定）。
    続けて titan_batch.encode_file（titan.py と同じ計算）で conch15_768/aggregates/titan/feature を書く。
割り当て（out/stat6/cases.csv の主解析 = condition original、centroid_site ebrains と同じ）:
    stat6_case.assign をそのまま使う。コホート（load_data(cfg, "original")）に新しいスライドを院内の行として足して呼び、
    EBRAINS の重心（SFT / 髄膜腫の平均）への距離の行だけを取る。EBRAINS の重心は EBRAINS の行だけで決まるので、足した行に影響されない
    （院内の leave-one-out の行は捨てる）。margin = d_men − d_sft、> 0 で SFT。既存のコホートの行が out/stat6/cases.csv と一致することを確かめる。
再現確認（採用スライド）:
    採用スライドを同じ流れで埋め込み直し、既存の h5（data/patho2/embedding、NFS、読むだけ）と比べる: パッチの座標の一致、
    同じ座標のパッチ埋め込みの cos、既存のパッチ埋め込みに TITAN を当て直した値と既存の TITAN の cos（TITAN だけの再現）、
    埋め込み直した TITAN と既存の TITAN の cos、margin の差。
図（症例番号を描かない・ファイル名に入れない。対応は slides.csv）:
    thumbnails/<role>_<order>_block<ブロック>.jpg   全体像（misassigned_cases.thumbnail、長辺 THUMB_LONG px に縮める）
    patches/<role>_<order>_block<ブロック>.jpg      misassigned_cases.select_patches（スライドのパッチ埋め込みの平均に近い順、
                                                      白画素率 ≤ paper_patches.max_white_ratio、互いに 4 パッチ分以上離す）の 8 枚

出力（output_dir/alt_slides/ だけ。NFS には書かない）:
    h5/<case_id>/<元ファイル名>.h5   埋め込み（中間物）
    h5_check/<case_id>.h5            既存のパッチ埋め込みの写し（TITAN だけの再現確認用）
    slides.csv      case_id, role, order, slide, block, adopted, n_patches, d_sft, d_men, margin, assigned, repro_cos, …（症例番号を含む。内部用）
    repro.csv       採用スライドの再現確認
    candidates.csv  選んだパッチ（slide, rank, patch_index, x, y, distance, white_ratio）

Usage:
    uv run python -u alt_slides.py --cases N23-193 23-2056 --adopted-only   # 再現確認だけ先に
    uv run python -u alt_slides.py                                          # 5 例の HE 全部
"""
from __future__ import annotations

import argparse
import copy
import re
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

from misassigned_cases import CONDITION, SITE, contact_sheet, select_patches, thumbnail
from paper_patches import load_wsi_index
from patho2_gliomas_extract import classify
from stat6_case import assign
from titan_batch import encode_file, load_titan, resolve_device
from utils.loader import load_config, load_data

PRESET = "conch15_768"   # wsi-toolbox 0.7.0 の旧名 preset（CONCH v1.5 の proj → conch15_768/features）
THUMB_LONG = 1600        # サムネイルの長辺（px）
STATUS_COLS = ["case_id", "diagnosis", "subtype", "group", "group_text", "stat6_nuclear", "stat6_cytoplasmic", "stat6_nuclear_text"]


def cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def original_h5(cfg: dict, case: str) -> Path:
    return Path(cfg["embedding"][SITE]["original"]) / f"{case}.h5"


def original_settings(cfg: dict, cases: list[str]) -> dict:
    """コホートの original h5 の抽出設定（patch_size / target_mpp / level_used）。5 例で揃っていることを確かめる。"""
    tile_model = cfg["embedding"][SITE]["tile_model"]
    seen = set()
    for c in cases:
        with h5py.File(original_h5(cfg, c), "r") as f:
            a = f[tile_model].attrs
            seen.add((int(a["patch_size"]), float(a["target_mpp"]), int(a["level_used"])))
    if len(seen) != 1:
        raise SystemExit(f"original h5 の設定が症例で揃っていない: {seen}")
    ps, mpp, lv = seen.pop()
    return {"tile_model": tile_model, "patch_size": ps, "target_mpp": mpp, "level_used": lv}


def block_label(stem: str, recut: bool) -> str:
    m = re.search(r"#(\d+)", stem)
    return (m.group(1) if m else "x") + ("_recut" if recut else "")


def list_slides(cfg: dict, cases: pd.DataFrame, out: Path) -> pd.DataFrame:
    """症例フォルダの HE（ファイル名で判定）を全部。採用スライド（annotation.csv の wsi_path）に印を付ける。"""
    wsi_index = load_wsi_index(cfg, SITE)
    rows = []
    for r in cases.itertuples():
        adopted = Path(wsi_index[r.case_id])
        for ndpi in sorted(adopted.parent.glob("*.ndpi")):
            stain, is_he, recut = classify(ndpi.stem)
            if not is_he:
                continue
            block = block_label(ndpi.stem, recut)
            rows.append({"case_id": r.case_id, "role": r.role, "order": r.order, "diagnosis": r.diagnosis, "subtype": r.subtype,
                         "slide": ndpi.name, "block": block, "stain": stain, "adopted": ndpi.name == adopted.name,
                         "wsi": str(ndpi), "h5": str(out / "h5" / r.case_id / f"{ndpi.stem}.h5"),
                         "tag": f"{r.role}_{r.order}_block{block}"})
        if not any(x["case_id"] == r.case_id and x["adopted"] for x in rows):
            raise SystemExit(f"{r.case_id}: 採用スライド {adopted.name} が症例フォルダの HE に無い")
    df = pd.DataFrame(rows)
    if df["tag"].duplicated().any():
        raise SystemExit(f"ファイル名の tag が重複: {df.loc[df.tag.duplicated(keep=False), 'slide'].tolist()}")
    return df


def h5_done(path: Path, keys: dict) -> bool:
    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as f:
            g = f.get(PRESET)
            return g is not None and keys["tile_features"] in g and keys["slide_feature"] in g
    except OSError:
        return False


def embed(slides: pd.DataFrame, cfg: dict, settings: dict, overwrite: bool) -> None:
    import wsi_toolbox as wt
    wt.set_default_progress("none")
    keys = cfg["keys"]
    device = resolve_device(cfg["titan"].get("device", "auto"))
    todo = [r for r in slides.itertuples() if overwrite or not h5_done(Path(r.h5), keys)]
    print(f"embed: {len(todo)} / {len(slides)} slides (device {device}, preset {PRESET}, "
          f"patch {settings['patch_size']} px, target_mpp {settings['target_mpp']})")
    if not todo:
        return
    extract = wt.FeatureExtractionCommand(model=PRESET, preset=PRESET, device=device, batch_size=256, overwrite=True,
                                          patch_size=settings["patch_size"], target_mpp=settings["target_mpp"])
    titan = load_titan(device)
    for i, r in enumerate(todo, 1):
        h5 = Path(r.h5)
        if not h5.resolve().is_relative_to(Path(cfg["output_dir"]).resolve()):
            raise SystemExit(f"output_dir の外に書こうとした: {h5}")
        h5.parent.mkdir(parents=True, exist_ok=True)
        if h5.exists():
            h5.unlink()   # 自分の出力（out/alt_slides/h5）だけ
        t0 = time.time()
        extract(str(h5), wsi_path=r.wsi)
        status, n = encode_file(titan, h5, PRESET, keys, device, overwrite=True)
        print(f"  [{i}/{len(todo)}] {status} N={n:5d} {time.time() - t0:5.1f}s  {r.tag}")
    del titan
    import torch
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def read_h5(path: Path, tile_model: str, keys: dict) -> dict:
    with h5py.File(path, "r") as f:
        g = f[tile_model]
        return {"features": g[keys["tile_features"]][:], "coords": g[keys["tile_coords"]][:],
                "titan": g[keys["slide_feature"]][:], "attrs": dict(g.attrs)}


def reproduce(slides: pd.DataFrame, cfg: dict, settings: dict, out: Path) -> pd.DataFrame:
    """採用スライドを埋め込み直した結果を既存の h5 と比べる。"""
    keys, tm = cfg["keys"], settings["tile_model"]
    device = resolve_device(cfg["titan"].get("device", "auto"))
    titan = None
    rows = []
    for r in slides[slides.adopted].itertuples():
        old = read_h5(original_h5(cfg, r.case_id), tm, keys)
        new = read_h5(Path(r.h5), PRESET, keys)
        # TITAN だけの再現: 既存のパッチ埋め込みの写しに encode_file を当てる（既存の h5 には書かない）
        chk = out / "h5_check" / f"{r.case_id}.h5"
        chk.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(chk, "w") as f:
            g = f.create_group(tm)
            g.create_dataset(keys["tile_features"], data=old["features"])
            g.create_dataset(keys["tile_coords"], data=old["coords"])
            g.attrs["patch_size"] = old["attrs"]["patch_size"]
        if titan is None:
            titan = load_titan(device)
        encode_file(titan, chk, tm, keys, device, overwrite=True)
        with h5py.File(chk, "r") as f:
            titan_on_old = f[f"{tm}/{keys['slide_feature']}"][:]
        oi = {tuple(c): i for i, c in enumerate(old["coords"].tolist())}
        pairs = [(oi[tuple(c)], j) for j, c in enumerate(new["coords"].tolist()) if tuple(c) in oi]
        pc = np.array([cos(old["features"][i], new["features"][j]) for i, j in pairs]) if pairs else np.array([np.nan])
        rows.append({"case_id": r.case_id, "role": r.role, "order": r.order, "slide": r.slide,
                     "n_old": len(old["coords"]), "n_new": len(new["coords"]), "n_common": len(pairs),
                     "old_mpp": float(old["attrs"]["mpp"]), "new_mpp": float(new["attrs"]["mpp"]),
                     "old_level": int(old["attrs"]["level_used"]), "new_level": int(new["attrs"]["level_used"]),
                     "patch_cos_median": float(np.median(pc)), "patch_cos_p01": float(np.quantile(pc, 0.01)),
                     "patch_cos_min": float(pc.min()),
                     "titan_on_old_features_cos": cos(titan_on_old, old["titan"]),
                     "titan_cos": cos(new["titan"], old["titan"]),
                     "titan_l2": float(np.linalg.norm(new["titan"].astype(np.float64) - old["titan"]))})
    if titan is not None:
        del titan
    return pd.DataFrame(rows)


def distances(slides: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """stat6_case.assign（out/stat6/cases.csv を作った関数）で EBRAINS の重心への距離と割り当てを出す。"""
    keys = cfg["keys"]
    cohort = load_data(cfg, "original")
    new = []
    for r in slides.itertuples():
        with h5py.File(r.h5, "r") as f:
            new.append({"case_id": f"{r.case_id}|{r.slide}", "embedding": f[f"{PRESET}/{keys['slide_feature']}"][:],
                        "subtype": r.subtype, "source": SITE})
    allrows = pd.concat([cohort, pd.DataFrame(new)], ignore_index=True)
    res = assign(allrows, pd.DataFrame(columns=STATUS_COLS), cfg, CONDITION)
    res = res[res.centroid_site == cfg["reference"]]
    # 既存のコホートの行が out/stat6/cases.csv と一致すること（同じ関数・同じ入力）
    ref = pd.read_csv(Path(cfg["output_dir"]) / "stat6" / "cases.csv")
    ref = ref[(ref.condition == CONDITION) & (ref.centroid_site == cfg["reference"])]
    m = ref.merge(res, on="case_id", suffixes=("", "_new"), validate="one_to_one")
    diff = float(np.abs(m[["d_sft", "d_men", "margin"]].to_numpy() - m[["d_sft_new", "d_men_new", "margin_new"]].to_numpy()).max())
    if len(m) != len(ref) or diff > 1e-9 or (m.assigned != m.assigned_new).any():
        raise SystemExit(f"既存のコホートの行が out/stat6/cases.csv と合わない（n {len(m)}/{len(ref)}、最大差 {diff:g}）")
    print(f"assign: cohort rows reproduce out/stat6/cases.csv ({len(m)} slides, max |diff| {diff:.1e})")
    res = res[res.case_id.str.contains("|", regex=False)].copy()
    res[["case_id", "slide"]] = res.case_id.str.split("|", n=1, expand=True)
    return res[["case_id", "slide", "d_sft", "d_men", "margin", "assigned"]]


def images(slides: pd.DataFrame, cfg: dict, out: Path) -> pd.DataFrame:
    (out / "thumbnails").mkdir(parents=True, exist_ok=True)
    (out / "patches").mkdir(parents=True, exist_ok=True)
    cand = []
    for r in slides.itertuples():
        thumb, _, _ = thumbnail(r.wsi)
        thumb.thumbnail((THUMB_LONG, THUMB_LONG), Image.LANCZOS)
        thumb.save(out / "thumbnails" / f"{r.tag}.jpg", quality=90)
        c = copy.deepcopy(cfg)
        c["embedding"][SITE]["original"] = str(Path(r.h5).parent)
        c["embedding"][SITE]["tile_model"] = PRESET
        picked = select_patches(c, Path(r.h5).stem, r.wsi)
        adopted = "adopted" if r.adopted else "other block"
        contact_sheet(picked, f"{r.role} {r.order}  block {r.block} ({adopted})  margin {r.margin:+.2f} -> {r.assigned}  "
                              f"patches {r.n_patches}", out / "patches" / f"{r.tag}.jpg")
        for p in picked:
            cand.append({"case_id": r.case_id, "slide": r.slide, "tag": r.tag,
                         **{k: v for k, v in p.items() if k not in ("img", "case_id")}})
        print(f"  images: {r.tag}  {len(picked)} patches")
    return pd.DataFrame(cand)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", default=None, help="症例を絞る（既定: out/misassigned_cases/cases.csv の全部）")
    ap.add_argument("--adopted-only", action="store_true", help="採用スライドだけ（再現確認）")
    ap.add_argument("--overwrite", action="store_true", help="out/alt_slides/h5 を作り直す")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    out = Path(cfg["output_dir"]) / "alt_slides"
    out.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(Path(cfg["output_dir"]) / "misassigned_cases" / "cases.csv")
    if args.cases:
        cases = cases[cases.case_id.isin(args.cases)]
    settings = original_settings(cfg, cases.case_id.tolist())
    print(f"original h5: {settings}")
    if settings["level_used"] != 0 or settings["tile_model"] != PRESET:
        raise SystemExit("original h5 の設定がこのスクリプトの前提（level 0 の conch15_768）と違う")

    slides = list_slides(cfg, cases, out)
    if args.adopted_only:
        slides = slides[slides.adopted]
    print(slides[["role", "order", "block", "adopted", "slide"]].to_string(index=False))

    embed(slides, cfg, settings, args.overwrite)
    rep = reproduce(slides, cfg, settings, out)
    dist = distances(slides, cfg)

    df = slides.merge(dist, on=["case_id", "slide"], validate="one_to_one")
    meta = []
    for r in df.itertuples():
        with h5py.File(r.h5, "r") as f:
            a = f[PRESET].attrs
            meta.append({"n_patches": int(a["patch_count"]), "mpp": float(a["mpp"]), "level_used": int(a["level_used"])})
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(meta)], axis=1)
    old = cases.set_index("case_id")
    df["existing_margin"] = np.where(df.adopted, df.case_id.map(old["margin"]), np.nan)
    df["margin_diff_vs_existing"] = df["margin"] - df["existing_margin"]
    df["repro_cos"] = df.case_id.map(rep.set_index("case_id")["titan_cos"]).where(df.adopted)
    df["thumbnail"] = "thumbnails/" + df["tag"] + ".jpg"
    df["patch_sheet"] = "patches/" + df["tag"] + ".jpg"

    if not args.no_images:
        cand = images(df, cfg, out)
        cand.to_csv(out / "candidates.csv", index=False)

    cols = ["case_id", "role", "order", "slide", "block", "adopted", "n_patches", "d_sft", "d_men", "margin", "assigned",
            "repro_cos", "existing_margin", "margin_diff_vs_existing", "mpp", "level_used", "thumbnail", "patch_sheet"]
    df = df.sort_values(["role", "order", "adopted", "block"], ascending=[True, True, False, True])
    df[cols].to_csv(out / "slides.csv", index=False)
    rep.to_csv(out / "repro.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nrepro:\n" + rep.drop(columns=["slide"]).to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nslides:\n" + df[["role", "order", "block", "adopted", "n_patches", "d_sft", "d_men", "margin", "assigned",
                              "repro_cos"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nsaved: {out}/{{slides.csv,repro.csv,candidates.csv,thumbnails/,patches/}}")


if __name__ == "__main__":
    main()
