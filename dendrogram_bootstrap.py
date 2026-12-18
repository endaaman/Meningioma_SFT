"""dendrogram_bootstrap.py — 施設をまたいだサブタイプの対応の 3 つの数の、患者単位の復元抽出による 95% 区間（subtype_correspondence の表）。

数え方は subtype_correspondence の表（out/robustness_checks/dendrogram_sensitivity.csv の全群の行と
out/review_noa_checks/nearest_same_subtype.csv）と同じ。樹形図は、両施設にある 13 群（SFT と髄膜腫の 12 サブタイプ）の
施設 × 群の平均ベクトルを Ward 法で束ねたもの（dendrogram.group_means / raw_distance / ward_linkage）。
    adjacent_pairs_meningioma     … 髄膜腫の 12 サブタイプのうち、同じサブタイプの 2 施設が葉の並びで隣り合った数（SFT の組は数えない）
    sister_pairs_meningioma       … 同、最初に互いと併合された数
    nn_any_same_other             … 26 の群（13 群 × 2 施設。SFT を含む）のうち、最も近い群が同じサブタイプの別の施設であった数
    nn_any_same_other_meningioma  … 同、髄膜腫の 24 群について数えたもの（参考。表には出さない）
施設ごとに患者を復元抽出して、群平均 → Ward 連結 → 数え直しを繰り返す。
- 患者: 2 施設とも label.*.patient の対応表（1 患者に複数スライド。院内は data/patho2/patients.csv、同じ患者の再発の標本を含む。
  lp_bootstrap._load_patients と同じ）。
- 抽出で片方の施設から消えた群は、その回の樹形図から外れる（その群は隣り合わない数として数える）。n_subtypes の分布と、
  13 群がそろった回だけの区間（*_complete_*）も出す。
- 区間は 1,000 回の値の順位で取る（2.5% 側は numpy の method="lower"、97.5% 側は "higher"。数は整数なので端も整数）。
- 条件: utils.display.CONDITIONS_FIG3（補正なし / Macenko / GAN / ComBat / 平行移動）。回数・seed は config の
  dendrogram_bootstrap（既定 1000 回、seed 42）。条件ごとに同じ seed から引くので、どの条件も同じ患者の組を使う。

出力 (output_dir/dendrogram/):
    pairs_bootstrap.csv        — 条件ごとの点推定（全データ）と、中央値・q025・q975（全回、と 13 群がそろった回だけ）、n_boot、n_complete
    pairs_bootstrap_draws.csv  — 回ごとの値（condition, draw, n_subtypes, n_groups, adjacent_pairs, sister_pairs,
                                 nn_other_site_same, nn_any_same_other と上の *_meningioma。adjacent_pairs / sister_pairs は SFT の組を含む数）

Usage:
    uv run python dendrogram_bootstrap.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dendrogram import adjacent_pairs, group_means, pair_stats, raw_distance, sister_pairs, ward_linkage
from lp_bootstrap import _load_patients
from utils.display import CONDITIONS_FIG3
from utils.loader import load_config, load_data

STATS = ["adjacent_pairs_meningioma", "sister_pairs_meningioma", "nn_any_same_other", "nn_any_same_other_meningioma", "n_subtypes"]


def patient_groups(merged: pd.DataFrame, cfg: dict) -> dict[str, list[np.ndarray]]:
    """施設ごとに、患者 → その患者のスライドの行番号（merged の位置）のリスト。"""
    out: dict[str, list[np.ndarray]] = {}
    for src, g in merged.groupby("source"):
        patients = _load_patients(cfg, src, g["case_id"]).to_numpy()
        pos = pd.Series(np.arange(len(merged))[g.index.to_numpy()], index=patients)
        out[src] = [v.to_numpy() for _, v in pos.groupby(level=0)]
    return out


def resample(groups: dict[str, list[np.ndarray]], rng: np.random.Generator) -> np.ndarray:
    """施設ごとに患者を同数だけ復元抽出して、行番号を連結する。"""
    return np.concatenate([np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])
                           for g in groups.values()])


def stats_of(merged: pd.DataFrame, cfg: dict) -> dict:
    """施設 × 群の平均の樹形図の数（pair_stats と、髄膜腫だけで数えた数）。"""
    g = group_means(merged, cfg)
    D = raw_distance(g)
    Z = ward_linkage(D)
    st = pair_stats(D, Z, g)
    subs, srcs = g["subtype"].values, g["source"].values
    men = ~g["subtype"].str.contains("sft", case=False).to_numpy()
    st["adjacent_pairs_meningioma"] = sum(1 for a, _ in adjacent_pairs(Z, g) if men[a])
    st["sister_pairs_meningioma"] = sum(1 for a, _ in sister_pairs(Z, g) if men[a])
    nn = 0
    for i in np.flatnonzero(men):
        k = min((j for j in range(len(g)) if j != i), key=lambda j: D[i, j])
        nn += int(subs[k] == subs[i] and srcs[k] != srcs[i])
    st["nn_any_same_other_meningioma"] = nn
    return st


def main() -> None:
    cfg = load_config()
    b_cfg = cfg.get("dendrogram_bootstrap", {})
    n_boot, seed = int(b_cfg.get("n_boot", 1000)), int(b_cfg.get("seed", 42))
    out_dir = Path(cfg["output_dir"]) / "dendrogram"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, draws = [], []
    for v in CONDITIONS_FIG3:
        merged = load_data(cfg, cfg.get("variants", {}).get(v, v)).reset_index(drop=True)
        if merged.empty:
            print(f"  SKIP [{v}]: no data")
            continue
        point = stats_of(merged, cfg)
        groups = patient_groups(merged, cfg)
        rng = np.random.default_rng(seed)
        rows = []
        for b in range(n_boot):
            idx = resample(groups, rng)
            rows.append({"condition": v, "draw": b, **stats_of(merged.iloc[idx].reset_index(drop=True), cfg)})
        df = pd.DataFrame(rows)
        draws.append(df)
        full = df[df["n_subtypes"] == point["n_subtypes"]]
        rec = {"condition": v, "n_boot": n_boot, "n_complete": len(full),
               "n_patients": {s: len(g) for s, g in groups.items()}.__repr__()}
        for k in STATS:
            rec[f"{k}_point"] = point[k]
            for tag, x in (("", df[k]), ("_complete", full[k])):
                rec[f"{k}{tag}_median"] = float(x.median())
                rec[f"{k}{tag}_q025"] = float(np.percentile(x, 2.5, method="lower"))
                rec[f"{k}{tag}_q975"] = float(np.percentile(x, 97.5, method="higher"))
        rec["n_subtypes_min"], rec["n_subtypes_max"] = int(df["n_subtypes"].min()), int(df["n_subtypes"].max())
        summary.append(rec)
        print(f"  [{v}] " + "  ".join(f"{k}={point[k]} [{rec[f'{k}_q025']:.0f}–{rec[f'{k}_q975']:.0f}]"
                                      f" (13 群がそろった {len(full)} 回: [{rec[f'{k}_complete_q025']:.0f}–"
                                      f"{rec[f'{k}_complete_q975']:.0f}])" for k in STATS[:3]))
    pd.DataFrame(summary).to_csv(out_dir / "pairs_bootstrap.csv", index=False)
    pd.concat(draws, ignore_index=True).to_csv(out_dir / "pairs_bootstrap_draws.csv", index=False)
    print(f"  saved: {out_dir / 'pairs_bootstrap.csv'} / pairs_bootstrap_draws.csv")


if __name__ == "__main__":
    main()
