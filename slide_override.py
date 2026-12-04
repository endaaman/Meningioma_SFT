"""slide_override.py — コホートの採用スライドの指定（1 症例 1 枚のうち、別のスライドを使う症例と、学生の h5 が無い症例）。

コホートは 1 症例 1 枚で、学生が作った original h5（data/{site}/embedding = NFS への symlink、<case_id>.h5）と、WSI の対応表
（config の paper_patches.wsi_index.{site}、NFS の annotation.csv）が採用スライドを決めている。ほとんどが症例フォルダの 1 番目の HE で、
腫瘍がほとんど載っていない標本が混じる。差し替える症例は **対応表 1 つ**（config の slide_override.table、Sync 側の CSV:
case_id, wsi_path, note）に書き、このスクリプトが差し替え先の original h5 を作る。**NFS には書かない。**

対応表には、source_dir に h5 が無い症例も書ける（2026-12-05。学生のコホートに入っていなかった標本を足すとき）。その症例は対応表の
スライドから作った h5 だけが original になる。ラベル（config の label.{site}）・患者の対応表・年齢と性別の表にも同じ症例の行が要る
（Sync 側。足した 4 検体の経緯は paper1/decisions.md）。

仕組み:
    解析が読む original のディレクトリ（config の embedding.{site}.original）を、Sync 側の cohort_dir（既定 data/{site}/embedding_cohort）にする。
    cohort_dir は symlink の集まりで、差し替えない症例は source_dir（NFS の original h5）の同名ファイルへ、差し替えた症例は
    このスクリプトが作った h5 へ向ける。h5 を読むスクリプト（load_data、gan.py、macenko.py、titan.py、meanpool.py、paper_color.py、
    paper_patches.py、misassigned_cases.py、figs/tissue.py …）は変更なしでこの集合を読む。WSI のパスは utils.loader.slide_overrides を
    通して paper_patches.load_wsi_index が差し替える。

差し替え先の h5（original と同じ構成。学生の h5 と同じ値になることを既存のスライドで確かめてから作る）:
    {tile_model}/features・coordinates   wsi-toolbox 0.7.0 の FeatureExtractionCommand（旧名 preset conch15_768 = CONCH v1.5 の proj、
                                         512 px、target_mpp 0.5、ptp 法の白の判定）。alt_slides.py と同じ呼び方（採用スライドで再現確認済み）
    {tile_model}/aggregates/titan/feature   titan_batch.encode_file（titan.py と同じ計算）
    cache/{size}/coordinates・patches    同じ座標のパッチ画素（WSI の level_used を openslide で読む。gzip 4、1 パッチ 1 チャンク）
    cache/{size}/gan/patches             GAN（S-murakami1/wsi_gan の ResidualGenerator、config の gan_checkpoint / gan_generator）で変換した画素。
                                         値の作り方は wsi_gan の transform_h5_patches_gan.py と同じ（[-1, 1] に正規化 → G → clamp → 丸め）
    パッチ画素を含む h5（数 GB）は h5_dir（既定は Sync の外、このマシンのローカル）に置く。Sync 側には埋め込みだけの写し
    （slim_dir、数十 MB）も置き、h5_dir の実体が無いマシンでは cohort_dir をそちらへ向ける（埋め込みの解析は動く。画素を読む工程は動かない）。

確認（build の中で毎回）:
    パッチ画素: source_dir の既存の h5 を 1 枚選び、cache/{size}/patches の数枚を WSI から読み直して画素が完全に一致すること
    GAN: 同じ h5 の cache/{size}/gan/patches を、gan_checkpoint の gan_generator で作り直して平均絶対差が GAN_TOL 未満であること
        （学生の h5 を再現する重みと向きであることの確認。向きを取り違えると 20 前後の差になる）

差し替えたあとに作り直すもの（このスクリプトは消すところまで。作るのは各スクリプト）:
    `derived` が、差し替えた症例のスライド単位の生成物（gan / macenko / meanpool の original・gan・macenko）を消す。そのあと
    gan.py → macenko.py run → titan.py（original / gan）→ titan.py --variants macenko → centroid.py 以降を README の順に流す
    （overwrite: false の工程は消した 1 枚だけ作る）。色の統計は paper_color.py --cases / macenko.py color --cases でその症例だけ更新する。

Usage:
    uv run python -u slide_override.py build      # 差し替え先の h5 を作る（既にあればスキップ、--overwrite で作り直す）
    uv run python -u slide_override.py link       # cohort_dir の symlink を張り直す（冪等）
    uv run python -u slide_override.py derived    # 差し替えた症例のスライド単位の生成物を消す（--dry-run で一覧だけ）
    uv run python -u slide_override.py check      # cohort_dir の中身（枚数、差し替えの向き先、TITAN の有無）
"""
from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
import time
import types
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from utils.loader import load_config, slide_override_table

PRESET = "conch15_768"   # wsi-toolbox 0.7.0 の旧名 preset（alt_slides.py と同じ）
GAN_TOL = 0.05           # 既存の GAN パッチの再現: 平均絶対差（0–255）の上限。同じ重み・向きなら 0.002 程度（GPU の丸め）
N_CHECK = 8              # 再現確認に使うパッチ数


def _so(cfg: dict) -> dict:
    so = cfg.get("slide_override")
    if not so:
        raise SystemExit("config に slide_override が無い（config.example.yaml を見る）")
    return so


def _paths(cfg: dict) -> dict:
    so = _so(cfg)
    return {k: Path(so[k]).expanduser() for k in ("source_dir", "cohort_dir", "h5_dir", "slim_dir")}


def _not_nfs(p: Path) -> None:
    if str(p.resolve()).startswith("/mnt/"):
        raise SystemExit(f"NFS には書かない: {p}")


# ── 既存の h5 の再現確認 ───────────────────────────────────────────────────────

def _load_generator(cfg: dict, device: str):
    import torch
    so = _so(cfg)
    code = Path(so["gan_code"]).expanduser() / "generator.py"
    if "loguru" not in sys.modules:   # wsi_gan の generator.py は loguru を import するだけ（この環境には無い）
        stub = types.ModuleType("loguru")
        stub.logger = logging.getLogger("wsi_gan")
        sys.modules["loguru"] = stub
    spec = importlib.util.spec_from_file_location("wsi_gan_generator", code)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ckpt = torch.load(so["gan_checkpoint"], map_location=device, weights_only=False)
    G = mod.ResidualGenerator().to(device)
    G.load_state_dict(ckpt[so["gan_generator"]])
    G.eval()
    return G


def _gan_apply(G, patches: np.ndarray, device: str) -> np.ndarray:
    """wsi_gan の transform_h5_patches_gan.py と同じ変換（uint8 NHWC → [-1, 1] → G → clamp → 丸め → uint8 NHWC）。"""
    import torch
    with torch.no_grad():
        x = (torch.from_numpy(patches).permute(0, 3, 1, 2).float() / 255.0) * 2.0 - 1.0
        y = G(x.to(device)).detach().float().cpu().clamp(-1.0, 1.0)
        return ((y + 1.0) * 0.5 * 255.0).round().byte().permute(0, 2, 3, 1).numpy()


def _read_wsi(wsi: str, coords: np.ndarray, level: int, psize: int) -> np.ndarray:
    import openslide
    slide = openslide.OpenSlide(wsi)
    ds = slide.level_downsamples[level]
    return np.stack([np.asarray(slide.read_region((int(x * ds), int(y * ds)), level, (psize, psize)).convert("RGB"))
                     for x, y in coords])


def verify_existing(cfg: dict, site: str, G, device: str, skip: set[str]) -> dict:
    """学生の h5 を 1 枚選び、パッチ画素（WSI から読み直す）と GAN パッチ（重みを当て直す）が再現できることを確かめる。"""
    from paper_patches import load_wsi_index
    p, size, tile_model = _paths(cfg), cfg["gan"]["patch_size"], cfg["embedding"][site]["tile_model"]
    wsi_index = load_wsi_index(cfg, site, overrides=False)
    ref = next(f for f in sorted(p["source_dir"].glob("*.h5")) if f.stem not in skip and f.stem in wsi_index)
    with h5py.File(ref, "r") as f:
        n = f[f"cache/{size}/patches"].shape[0]
        idx = sorted(np.random.default_rng(42).choice(n, N_CHECK, replace=False).tolist())
        src = np.stack([f[f"cache/{size}/patches"][i] for i in idx])
        gan = np.stack([f[f"cache/{size}/gan/patches"][i] for i in idx])
        coords = f[f"cache/{size}/coordinates"][idx]
        a = f[tile_model].attrs
        level, psize = int(a["level_used"]), int(a["patch_size"])
    px = _read_wsi(wsi_index[ref.stem], coords, level, psize)
    pixel_equal = bool((px == src).all())
    gan_diff = float(np.abs(_gan_apply(G, src, device).astype(int) - gan.astype(int)).mean())
    print(f"  verify on an existing h5 ({N_CHECK} patches): pixels from WSI identical = {pixel_equal}, "
          f"GAN mean abs diff = {gan_diff:.4f} (tolerance {GAN_TOL})")
    if not pixel_equal:
        raise SystemExit("パッチ画素が既存の h5 と一致しない（WSI の読み方が違う）。差し替え先を作らない")
    if gan_diff >= GAN_TOL:
        raise SystemExit("GAN パッチが既存の h5 と一致しない（重みか向きが違う）。差し替え先を作らない")
    return {"pixels_identical": pixel_equal, "gan_mean_abs_diff": gan_diff}


# ── 差し替え先の h5 ────────────────────────────────────────────────────────────

def build(cfg: dict, overwrite: bool) -> None:
    import torch
    import wsi_toolbox as wt
    from titan_batch import encode_file, load_titan, resolve_device
    so, p, keys = _so(cfg), _paths(cfg), cfg["keys"]
    site, size = so["site"], cfg["gan"]["patch_size"]
    tile_model = cfg["embedding"][site]["tile_model"]
    if tile_model != PRESET:
        raise SystemExit(f"tile_model {tile_model} は想定（{PRESET}）と違う")
    tab = slide_override_table(cfg)
    for d in (p["h5_dir"], p["slim_dir"]):
        _not_nfs(d)
        d.mkdir(parents=True, exist_ok=True)
    todo = [r for r in tab.itertuples() if overwrite or not (p["h5_dir"] / f"{r.case_id}.h5").exists()]
    print(f"build: {len(todo)} / {len(tab)} slides -> {p['h5_dir']}")
    if not todo:
        return
    device = resolve_device(cfg["titan"].get("device", "auto"))
    G = _load_generator(cfg, device)
    verify_existing(cfg, site, G, device, set(tab["case_id"]))

    # 既存の original h5 の設定（alt_slides.original_settings と同じ読み方）
    with h5py.File(next(iter(sorted(p["source_dir"].glob("*.h5")))), "r") as f:
        a = f[tile_model].attrs
        patch_size, target_mpp = int(a["patch_size"]), float(a["target_mpp"])
    wt.set_default_progress("none")
    extract = wt.FeatureExtractionCommand(model=PRESET, preset=PRESET, device=device, batch_size=256, overwrite=True,
                                          patch_size=patch_size, target_mpp=target_mpp)
    titan = load_titan(device)
    for r in todo:
        t0 = time.time()
        full, tmp = p["h5_dir"] / f"{r.case_id}.h5", p["h5_dir"] / f"{r.case_id}.h5.part"
        if tmp.exists():
            tmp.unlink()
        extract(str(tmp), wsi_path=r.wsi_path)
        status, n = encode_file(titan, tmp, PRESET, keys, device, overwrite=True)
        print(f"  {r.case_id}: features {status} N={n} ({time.time() - t0:.0f}s)")
        import openslide
        slide = openslide.OpenSlide(r.wsi_path)
        with h5py.File(tmp, "a") as f:
            g = f[tile_model]
            coords = g[keys["tile_coords"]][:]
            level, psize = int(g.attrs["level_used"]), int(g.attrs["patch_size"])
            if psize != size:
                raise SystemExit(f"patch_size {psize} != cache の {size}")
            # 学生の h5 と同じ root 属性（wsi-toolbox が書かないものを足す）
            w0, h0 = slide.dimensions
            for k, v in (("patch_size", psize), ("original_mpp", float(slide.properties[openslide.PROPERTY_NAME_MPP_X])),
                         ("original_width", int(w0)), ("original_height", int(h0))):
                if k not in f.attrs:
                    f.attrs[k] = v
            f.attrs["slide_override_wsi"] = Path(r.wsi_path).name
            f.create_dataset(f"cache/{size}/{keys['tile_coords']}", data=coords.astype(np.int32))
            dp = f.create_dataset(f"cache/{size}/patches", shape=(n, size, size, 3), dtype=np.uint8, chunks=(1, size, size, 3),
                                  compression="gzip", compression_opts=4)
            dg = f.create_dataset(f"cache/{size}/gan/patches", shape=(n, size, size, 3), dtype=np.uint8, chunks=(1, size, size, 3),
                                  compression="gzip", compression_opts=4)
            ds = slide.level_downsamples[level]
            bs = 8   # wsi_gan の既定の batch size
            for s in range(0, n, bs):
                px = np.stack([np.asarray(slide.read_region((int(x * ds), int(y * ds)), level, (psize, psize)).convert("RGB"))
                               for x, y in coords[s:s + bs]])
                dp[s:s + len(px)] = px
                dg[s:s + len(px)] = _gan_apply(G, px, device)
                if (s // bs) % 100 == 0:
                    print(f"    pixels + GAN {s}/{n} ({time.time() - t0:.0f}s)", flush=True)
        tmp.replace(full)
        # Sync 側の写し（埋め込みだけ）
        slim, stmp = p["slim_dir"] / f"{r.case_id}.h5", p["slim_dir"] / f"{r.case_id}.h5.part"
        with h5py.File(full, "r") as src, h5py.File(stmp, "w") as dst:
            for k, v in src.attrs.items():
                dst.attrs[k] = v
            src.copy(tile_model, dst)
            dst.create_dataset(f"cache/{size}/{keys['tile_coords']}", data=src[f"cache/{size}/{keys['tile_coords']}"][:])
            dst.attrs["slim_copy"] = True
        stmp.replace(slim)
        print(f"  {r.case_id}: done N={n} ({time.time() - t0:.0f}s)  {full} ({full.stat().st_size / 1e9:.1f} GB), slim {slim}")
    del titan, G
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


# ── cohort_dir ─────────────────────────────────────────────────────────────────

def link(cfg: dict) -> None:
    p, tab = _paths(cfg), slide_override_table(cfg)
    _not_nfs(p["cohort_dir"])
    p["cohort_dir"].mkdir(parents=True, exist_ok=True)
    src_root = p["source_dir"].resolve()
    want: dict[str, Path] = {f.name: src_root / f.name for f in sorted(p["source_dir"].glob("*.h5"))}
    for r in tab.itertuples():
        name = f"{r.case_id}.h5"
        # source_dir に無い症例 = コホートに足す標本（学生の h5 が無い。対応表の h5 だけがその症例の original になる）
        full, slim = p["h5_dir"] / name, p["slim_dir"].resolve() / name
        if full.exists():
            want[name] = full
        elif slim.exists():
            want[name] = slim
            print(f"  WARN {r.case_id}: パッチ画素つきの h5 が無いので埋め込みだけの写しへ向ける（{slim}）")
        else:
            raise SystemExit(f"{r.case_id}: 差し替え先の h5 が無い（先に build）")
    n_new = n_changed = n_removed = 0
    for q in p["cohort_dir"].iterdir():
        if q.name not in want:
            if not q.is_symlink():
                raise SystemExit(f"cohort_dir に symlink でないものがある: {q}")
            q.unlink()
            n_removed += 1
    for name, target in want.items():
        q = p["cohort_dir"] / name
        if q.is_symlink():
            if Path(q.readlink()) == target:
                continue
            q.unlink()
            n_changed += 1
        elif q.exists():
            raise SystemExit(f"cohort_dir に symlink でないものがある: {q}")
        else:
            n_new += 1
        q.symlink_to(target)
    n_added = sum(1 for c in tab["case_id"] if not (src_root / f"{c}.h5").exists())
    print(f"link: {p['cohort_dir']}  {len(want)} files (new {n_new}, retargeted {n_changed}, removed {n_removed}), "
          f"overrides {len(tab) - n_added}, added {n_added}")


def derived(cfg: dict, dry_run: bool) -> None:
    """差し替えた症例のスライド単位の生成物（overwrite: false で作り直されないもの）を消す。"""
    so, tab = _so(cfg), slide_override_table(cfg)
    site = so["site"]
    ds = cfg["embedding"][site]
    dirs = [Path(ds[k]) for k in ("gan", "macenko") if k in ds]
    mp = Path(cfg["meanpool"]["root"].format(site=site))
    dirs += [mp / v for v in ("original", "gan", "macenko")]
    for r in tab.itertuples():
        for d in dirs:
            q = d / f"{r.case_id}.h5"
            if q.exists():
                _not_nfs(q)
                print(f"  {'would remove' if dry_run else 'remove'} {q}")
                if not dry_run:
                    q.unlink()


def check(cfg: dict) -> None:
    so, p, tab = _so(cfg), _paths(cfg), slide_override_table(cfg)
    site = so["site"]
    key = f"{cfg['embedding'][site]['tile_model']}/{cfg['keys']['slide_feature']}"
    orig = Path(cfg["embedding"][site]["original"])
    print(f"embedding.{site}.original = {orig}  (cohort_dir = {p['cohort_dir']})")
    if orig.resolve() != p["cohort_dir"].resolve():
        print("  WARN: 解析が読む original が cohort_dir ではない（差し替えは効いていない）")
    files = sorted(p["cohort_dir"].glob("*.h5"))
    src = {f.name for f in p["source_dir"].glob("*.h5")}
    over = {f"{c}.h5" for c in tab["case_id"]}
    broken = [f.name for f in files if not f.exists()]
    to_src = sum(1 for f in files if f.name not in over and Path(f.readlink()).parent == p["source_dir"].resolve())
    print(f"  {len(files)} files: {to_src} -> source_dir, {len(over & src & {f.name for f in files})} overridden, "
          f"{len((over - src) & {f.name for f in files})} added (not in source_dir), broken {len(broken)}, "
          f"missing vs source {len(src - {f.name for f in files})}")
    for r in tab.itertuples():
        q = p["cohort_dir"] / f"{r.case_id}.h5"
        with h5py.File(q, "r") as f:
            size = cfg["gan"]["patch_size"]
            print(f"  {r.case_id}: -> {q.readlink()}  titan={key in f}  pixels={f'cache/{size}/patches' in f}  "
                  f"gan={f'cache/{size}/gan/patches' in f}  N={f[cfg['embedding'][site]['tile_model']].attrs['patch_count']}  "
                  f"wsi={f.attrs.get('slide_override_wsi')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "link", "derived", "check"])
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    {"build": lambda: build(cfg, args.overwrite), "link": lambda: link(cfg),
     "derived": lambda: derived(cfg, args.dry_run), "check": lambda: check(cfg)}[args.command]()


if __name__ == "__main__":
    main()
