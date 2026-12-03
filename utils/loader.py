"""loader.py — config / embedding データの読み込み共通処理。"""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import pandas as pd
import yaml

# 環境変数 MENINGIOMA_SFT_CONFIG で別の config を読める（感度分析を主解析と別の output_dir に出すとき）。無ければ repo の config.yaml
CONFIG_PATH = Path(os.environ.get("MENINGIOMA_SFT_CONFIG") or Path(__file__).parent.parent / "config.yaml")


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def paper_root(cfg: dict) -> Path:
    """原稿と図表の置き場（config の paper.dir、既定 paper）。output_dir と同じく作業ディレクトリからの相対。"""
    return Path(cfg.get("paper", {}).get("dir", "paper"))


def paper_dir(cfg: dict) -> Path:
    """版ごとの図表の置き場 {paper.dir}/{paper.version}（fig/ tables/ color/ patch_candidates/ の親）。"""
    return paper_root(cfg) / cfg.get("paper", {}).get("version", "v1")


def load_data(cfg: dict, dir_key: str, aggregator: str = "titan") -> pd.DataFrame:
    """slide-level 埋め込みとサブタイプラベルを結合して返す。

    dir_key: config の embedding.*.{dir_key} を参照する。
    reference が設定されている場合、reference 側は dir_key によらず original を使う。
    aggregator: "titan"（既定。embedding.*.{dir_key} の {tile_model}/{keys.slide_feature}）/
                "mean"（平均プーリング。meanpool.root.format(site=...)/{dir_key} の {tile_model}/{meanpool.slide_feature}。
                meanpool.py が書く対照用）。
    """
    if aggregator not in ("titan", "mean"):
        raise ValueError(f"unknown aggregator: {aggregator!r} (titan / mean)")
    reference: str | None = cfg.get("reference")
    frames = []
    for ds_name, ds_cfg in cfg["embedding"].items():
        effective_key = "original" if (reference == ds_name and dir_key != "original") else dir_key
        if aggregator == "mean":
            mp_cfg = cfg["meanpool"]
            h5_key = f"{ds_cfg['tile_model']}/{mp_cfg['slide_feature']}"
            emb_dir = Path(mp_cfg["root"].format(site=ds_name)) / effective_key
        else:
            h5_key = f"{ds_cfg['tile_model']}/{cfg['keys']['slide_feature']}"
            if effective_key not in ds_cfg:
                continue
            emb_dir = Path(ds_cfg[effective_key])
        if not emb_dir.exists():
            print(f"  WARN [{ds_name}]: dir not found: {emb_dir}")
            continue
        subtype_csv = Path(cfg["label"][ds_name]["subtype"])
        df_sub = pd.read_csv(subtype_csv)
        if "case_id" not in df_sub.columns:
            raise ValueError(f"[{ds_name}] 'case_id' column not found in {subtype_csv}")
        col_candidates = cfg.get("subtype_cols", ["subtype"])
        col = next((c for c in col_candidates if c in df_sub.columns), None)
        if col is None:
            raise ValueError(f"[{ds_name}] subtype column not found in {subtype_csv}")
        df_sub = df_sub.rename(columns={col: "subtype"})[["case_id", "subtype"]]
        records = []
        for h5_path in sorted(emb_dir.glob("*.h5")):
            with h5py.File(h5_path, "r") as f:
                if h5_key not in f:
                    continue
                records.append({"case_id": h5_path.stem, "embedding": f[h5_key][:]})
        if not records:
            print(f"  WARN [{ds_name}]: no embeddings under '{h5_key}'")
            continue
        df = pd.DataFrame(records).merge(df_sub, on="case_id")
        df["source"] = ds_name
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def slide_override_table(cfg: dict) -> pd.DataFrame:
    """採用スライドの差し替えの対応表（config の slide_override.table、Sync 側の CSV: case_id, wsi_path, note）。
    設定や表が無ければ空。差し替え先の h5 を作って解析に通すのは slide_override.py。"""
    so = cfg.get("slide_override") or {}
    path = Path(so.get("table", ""))
    if not so or not path.is_file():
        return pd.DataFrame(columns=["case_id", "wsi_path", "note"])
    return pd.read_csv(path, dtype=str)


def slide_overrides(cfg: dict, site: str) -> dict[str, str]:
    """case_id → 差し替え先の WSI パス（その施設に差し替えが無ければ空）。"""
    so = cfg.get("slide_override") or {}
    if so.get("site") != site:
        return {}
    tab = slide_override_table(cfg)
    return dict(zip(tab["case_id"], tab["wsi_path"]))

