"""distance_hierarchy.py — 腫瘍の差・施設の差・サブタイプの差を、同じ尺度（平均ベクトルのユークリッド距離）で並べる。

TITAN のスライド埋め込み（標本ごとの平均。患者で重みづけしない）について、次の距離を求める。
平均の定義は combat_decompose.py（SFT − 髄膜腫 9.95 / 11.26、2 コホートの平均の距離 5.47）と、
樹形図（dendrogram.group_means: 両コホートにあるサブタイプの、施設 × サブタイプの平均）と同じ。

    tumor        … 同じコホートの中の SFT の平均 − 髄膜腫（SFT 以外の全標本）の平均
    subtype_sft  … 同じコホートの中の 髄膜腫の各サブタイプの平均 − SFT の平均
    cohort_all   … 2 コホートの全標本の平均どうし（施設のずれ。Supplementary の 5.47）
    cohort_men   … 2 コホートの髄膜腫だけの平均どうし
    cohort_sft   … 2 コホートの SFT の平均どうし
    same_subtype … 同じサブタイプの、2 コホートの平均どうし（樹形図の 12 サブタイプ）
    within_pair  … 同じコホートの中の、髄膜腫のサブタイプの平均どうし（12 群、66 組 × 2 コホート）
    within_nn    … 各サブタイプから、同じコホートで最も近いほかのサブタイプまで
    shift_tumor_cos … 施設のずれ（2 コホートの全標本の平均の差）と、同じコホートの SFT − 髄膜腫の向きのコサイン類似度
                      （distance の列に入れる。距離ではない。最近傍重心法の割り当ては、ずれのうちこの向きの成分で動く）

per_subtype.csv は、サブタイプ（と SFT）ごとに、同じ群の 2 コホートの平均どうしの距離（cross）と、同じコホートで
最も近いほかの群までの距離（nn_<cohort>）を並べる。SFT の nn は最も近い髄膜腫のサブタイプ、髄膜腫の nn は
ほかの髄膜腫のサブタイプ（SFT は入れない）。cross > nn なら、その群は施設をまたいだ同じ群より、同じ施設の
別の群に近い（樹形図で施設ごとに分かれる向き）。

サブタイプは樹形図と同じく両コホートにあるもの（髄膜腫 12 群。Clear cell、Lymphoplasmacyte-rich、Papillary と
NOS は片方にしか無いので入らない）。例数の少ない群の平均は揺れるので、組ごとに標本の偏りだけで生じる距離の目安
noise = sqrt(tr_a / n_a + tr_b / n_b)（tr は、そのコホートの髄膜腫のサブタイプ内のばらつきの総和 = サブタイプの
平均からの二乗距離の平均）も出す。条件は補正なし（original）と平行移動（centroid）。平行移動ではコホートの中の
距離は変わらず、2 コホートの間の距離だけが変わる。

出力 (output_dir/distance_hierarchy/):
    distances.csv  … variant, kind, cohort, a, b, n_a, n_b, distance, noise（1 行 1 組）
    per_subtype.csv … variant, group, n_<cohort>, cross, cross_noise, nn_<cohort>, nn_<cohort>_group, cross_gt_nn_<cohort>
    summary.csv    … variant, kind, cohort ごとの min / median / max / 組の数
    summary.md     … 順序（サブタイプの差 < 施設の差 < 腫瘍の差）が成り立つかと例外

Usage:
    uv run python distance_hierarchy.py
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from dendrogram import group_means
from utils.loader import load_config, load_data

VARIANTS = ["original", "centroid"]


def _is_sft(s: pd.Series) -> np.ndarray:
    return s.str.contains("SFT", case=False).values


def _within_trace(df: pd.DataFrame) -> float:
    """髄膜腫の標本の、サブタイプの平均からの二乗距離の平均（サブタイプ内のばらつきの総和）。"""
    men = df[~_is_sft(df["subtype"])]
    X = np.stack(men["embedding"].values).astype(np.float64)
    mu = men.groupby("subtype")["embedding"].transform(lambda v: [np.stack(v.values).mean(0)] * len(v))
    M = np.stack(mu.values).astype(np.float64)
    return float(((X - M) ** 2).sum(1).mean())


def distances(df: pd.DataFrame, cfg: dict, variant: str) -> pd.DataFrame:
    ref = cfg["reference"]
    sources = [ref] + sorted(s for s in df["source"].unique() if s != ref)
    emb = {s: np.stack(df.loc[df["source"] == s, "embedding"].values).astype(np.float64) for s in sources}
    sft = {s: _is_sft(df.loc[df["source"] == s, "subtype"]) for s in sources}
    tr = {s: _within_trace(df[df["source"] == s]) for s in sources}
    rows = []

    def add(kind, cohort, a, b, n_a, n_b, d, noise=np.nan):
        rows.append({"variant": variant, "kind": kind, "cohort": cohort, "a": a, "b": b,
                     "n_a": n_a, "n_b": n_b, "distance": float(d), "noise": float(noise)})

    for s in sources:
        X, m = emb[s], sft[s]
        add("tumor", s, "SFT", "meningioma", int(m.sum()), int((~m).sum()),
            np.linalg.norm(X[m].mean(0) - X[~m].mean(0)))
    e, p = sources
    shift = emb[p].mean(0) - emb[e].mean(0)
    add("cohort_all", "both", e, p, len(emb[e]), len(emb[p]), np.linalg.norm(shift))
    for s in sources:
        X, m = emb[s], sft[s]
        axis = X[m].mean(0) - X[~m].mean(0)
        nrm = np.linalg.norm(shift) * np.linalg.norm(axis)
        add("shift_tumor_cos", s, "shift", "SFT-meningioma", len(emb[e]), len(emb[p]),
            float(shift @ axis / nrm) if nrm > 0 else np.nan)
    add("cohort_men", "both", e, p, int((~sft[e]).sum()), int((~sft[p]).sum()),
        np.linalg.norm(emb[e][~sft[e]].mean(0) - emb[p][~sft[p]].mean(0)))
    add("cohort_sft", "both", e, p, int(sft[e].sum()), int(sft[p].sum()),
        np.linalg.norm(emb[e][sft[e]].mean(0) - emb[p][sft[p]].mean(0)))

    g = group_means(df, cfg)
    g = g.assign(is_sft=_is_sft(g["subtype"]))
    mean = {(r.source, r.subtype): r.mean for r in g.itertuples()}
    n = {(r.source, r.subtype): r.n for r in g.itertuples()}
    subs = [s for s in dict.fromkeys(g.loc[~g["is_sft"], "subtype"])]
    sft_label = g.loc[g["is_sft"], "subtype"].iloc[0]

    for sub in subs:
        add("same_subtype", "both", sub, sub, n[(e, sub)], n[(p, sub)],
            np.linalg.norm(mean[(e, sub)] - mean[(p, sub)]),
            np.sqrt(tr[e] / n[(e, sub)] + tr[p] / n[(p, sub)]))
    for s in sources:
        for sub in subs:
            add("subtype_sft", s, sub, "SFT", n[(s, sub)], n[(s, sft_label)],
                np.linalg.norm(mean[(s, sub)] - mean[(s, sft_label)]))
        for a, b in combinations(subs, 2):
            add("within_pair", s, a, b, n[(s, a)], n[(s, b)], np.linalg.norm(mean[(s, a)] - mean[(s, b)]),
                np.sqrt(tr[s] / n[(s, a)] + tr[s] / n[(s, b)]))
        for a in subs:
            d = {b: np.linalg.norm(mean[(s, a)] - mean[(s, b)]) for b in subs if b != a}
            b = min(d, key=d.get)
            add("within_nn", s, a, b, n[(s, a)], n[(s, b)], d[b], np.sqrt(tr[s] / n[(s, a)] + tr[s] / n[(s, b)]))
    return pd.DataFrame(rows)


def per_subtype(dist: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ref = cfg["reference"]
    rows = []
    for v, d in dist.groupby("variant", sort=False):
        cohorts = [ref] + sorted(c for c in d["cohort"].unique() if c not in (ref, "both"))
        same = d[d["kind"] == "same_subtype"]
        sft_cross = d[d["kind"] == "cohort_sft"].iloc[0]
        for r in same.itertuples():
            row = {"variant": v, "group": r.a, f"n_{cohorts[0]}": r.n_a, f"n_{cohorts[1]}": r.n_b,
                   "cross": r.distance, "cross_noise": r.noise}
            for c in cohorts:
                nn = d[(d["kind"] == "within_nn") & (d["cohort"] == c) & (d["a"] == r.a)].iloc[0]
                row |= {f"nn_{c}": nn.distance, f"nn_{c}_group": nn.b, f"cross_gt_nn_{c}": r.distance > nn.distance}
            rows.append(row)
        row = {"variant": v, "group": "SFT", f"n_{cohorts[0]}": sft_cross.n_a, f"n_{cohorts[1]}": sft_cross.n_b,
               "cross": sft_cross.distance, "cross_noise": np.nan}
        for c in cohorts:
            s = d[(d["kind"] == "subtype_sft") & (d["cohort"] == c)]
            nn = s.loc[s["distance"].idxmin()]
            row |= {f"nn_{c}": nn.distance, f"nn_{c}_group": nn.a, f"cross_gt_nn_{c}": sft_cross.distance > nn.distance}
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(dist: pd.DataFrame) -> pd.DataFrame:
    return (dist.groupby(["variant", "kind", "cohort"], sort=False)["distance"]
            .agg(n_pairs="size", min="min", median="median", max="max").reset_index())


def report(dist: pd.DataFrame, per: pd.DataFrame, min_n: int = 10) -> str:
    lines = ["# 腫瘍の差・施設の差・サブタイプの差（平均ベクトルのユークリッド距離）", "",
             "定義と出力は distance_hierarchy.py の docstring。noise は標本の偏りだけで生じる距離の目安。", ""]
    for v in VARIANTS:
        d = dist[dist["variant"] == v]
        shift = d.loc[d["kind"] == "cohort_all", "distance"].iloc[0]
        tumor = d[d["kind"] == "tumor"]
        sub_sft = d[d["kind"] == "subtype_sft"]
        within = d[d["kind"] == "within_pair"]
        same = d[d["kind"] == "same_subtype"]
        big = (within["n_a"] >= min_n) & (within["n_b"] >= min_n)
        lines += [f"## {v}", "",
                  f"- 施設のずれ（全標本の平均どうし）: {shift:.2f}",
                  f"- SFT − 髄膜腫（コホートの中）: " + ", ".join(f"{r.cohort} {r.distance:.2f}" for r in tumor.itertuples()),
                  f"- 施設のずれと SFT − 髄膜腫の向きのコサイン類似度: " + ", ".join(
                      f"{r.cohort} {r.distance:.3f}" for r in d[d["kind"] == "shift_tumor_cos"].itertuples()),
                  f"- 髄膜腫の各サブタイプ − SFT（コホートの中）: {sub_sft['distance'].min():.2f}–{sub_sft['distance'].max():.2f}"
                  f"（中央値 {sub_sft['distance'].median():.2f}）",
                  f"- 同じサブタイプの 2 コホートの平均どうし: {same['distance'].min():.2f}–{same['distance'].max():.2f}"
                  f"（中央値 {same['distance'].median():.2f}）",
                  f"- コホートの中のサブタイプどうし（12 群、各コホート 66 組）: {within['distance'].min():.2f}–"
                  f"{within['distance'].max():.2f}（中央値 {within['distance'].median():.2f}）",
                  f"- 同（両方の群が {min_n} 枚以上の組、{int(big.sum())} 組）: {within.loc[big, 'distance'].min():.2f}–"
                  f"{within.loc[big, 'distance'].max():.2f}（中央値 {within.loc[big, 'distance'].median():.2f}）", ""]
        over = within[within["distance"] >= shift]
        lines.append(f"- サブタイプどうしの距離が施設のずれ以上の組: {len(over)} / {len(within)}")
        under = sub_sft[sub_sft["distance"] <= shift]
        lines.append(f"- サブタイプ − SFT の距離が施設のずれ以下の組: {len(under)} / {len(sub_sft)}")
        lines.append(f"- 最小の サブタイプ − SFT ({sub_sft['distance'].min():.2f}) > 最大の サブタイプどうし "
                     f"({within['distance'].max():.2f}): {sub_sft['distance'].min() > within['distance'].max()}")
        ps = per[per["variant"] == v]
        cols = [c for c in ps.columns if c.startswith("cross_gt_nn_")]
        men = ps[ps["group"] != "SFT"]
        both = men[cols].all(axis=1)
        nc = [c for c in ps.columns if c.startswith("n_")]
        big = (men[nc] >= min_n).all(axis=1)
        sft = ps[ps["group"] == "SFT"].iloc[0]
        lines += ["",
                  f"- SFT: 2 コホートの SFT の平均どうし {sft['cross']:.2f}、同じコホートで最も近い髄膜腫のサブタイプまで "
                  + ", ".join(f"{c[3:]} {sft[c]:.2f}（{sft[c + '_group']}）" for c in ps.columns
                              if c.startswith("nn_") and not c.endswith("_group")),
                  f"- 髄膜腫 12 群のうち、2 コホートの同じ群どうし（cross）が、両コホートとも同じコホートの最も近い別の群より遠い群: "
                  f"{int(both.sum())} / {len(men)}（両コホート {min_n} 枚以上の {int(big.sum())} 群では {int(both[big].sum())}）",
                  f"- 同、少なくとも片方のコホートで遠い群: {int(men[cols].any(axis=1).sum())} / {len(men)}"]
        for r in men.itertuples():
            lines.append(f"    - {r.group}: n " + "/".join(str(getattr(r, c)) for c in nc)
                         + f", cross {r.cross:.2f}（noise {r.cross_noise:.2f}）, nn "
                         + ", ".join(f"{c[3:]} {getattr(r, c):.2f}" for c in ps.columns
                                     if c.startswith("nn_") and not c.endswith("_group")))
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    cfg = load_config()
    out_dir = Path(cfg["output_dir"]) / "distance_hierarchy"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for v in VARIANTS:
        df = load_data(cfg, cfg["variants"].get(v, v)).sort_values(["source", "case_id"]).reset_index(drop=True)
        print(f"[{v}] {df.groupby('source').size().to_dict()}")
        frames.append(distances(df, cfg, v))
    dist = pd.concat(frames, ignore_index=True)
    dist.to_csv(out_dir / "distances.csv", index=False)
    summ = summarize(dist)
    summ.to_csv(out_dir / "summary.csv", index=False)
    per = per_subtype(dist, cfg)
    per.to_csv(out_dir / "per_subtype.csv", index=False)
    md = report(dist, per)
    (out_dir / "summary.md").write_text(md + "\n")
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print()
    print(md)
    print(f"  saved: {out_dir}")


if __name__ == "__main__":
    main()
