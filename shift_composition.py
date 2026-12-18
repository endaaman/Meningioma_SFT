"""shift_composition.py — 平行移動のずれのベクトルに、コホートの組成の違いが混じっていないか（paper1/v4 の模擬査読 2026-12-18、B の M2）。

今の平行移動（centroid）は、2 コホートの全スライドの平均の差 Δ_all = mean(EBRAINS) − mean(院内) を院内の全スライドに足す
（EBRAINS が基準で、補正しない）。2 コホートの組成は違う（fibrous 29% 対 11%、anaplastic 3.4% 対 8.9%、SFT 3.8% 対 5.8%）ので、
組成を揃えたずれを 2 通り作り、メモリの中で平行移動をやり直して、今の平行移動と並べる（h5 は作らない）。
    none          … 補正なし（比較のため）
    all           … Δ_all（今の平行移動。centroid の h5 と同じ結果になることを確かめる）
    meningioma    … (a) 髄膜腫のスライドだけの平均の差（SFT を除く全スライド。片方のコホートにしか無いサブタイプも含む）
    subtype_equal … (b) 両コホートにある髄膜腫の 12 サブタイプ（樹形図と同じ群）ごとの平均の差を、等しい重みで平均したもの
ずれの向きは「院内に足すベクトル」（EBRAINS − 院内）。distance_hierarchy.py の shift_tumor_cos は院内 − EBRAINS の向きなので符号が逆。

ずれごとに出すもの:
    vectors.csv … 長さ、Δ_all とのコサイン類似度、各コホートの SFT − 髄膜腫の向き（SFT の平均 − 髄膜腫の平均）とのコサイン類似度と、
                  その向きへの射影の長さ（最近傍重心法の割り当てを動かすのはこの成分）
    results.csv … 平行移動の後の
                  - 樹形図の 3 つの数（dendrogram_bootstrap.stats_of。subtype_correspondence の表と同じ数え方: 隣り合った髄膜腫の
                    サブタイプの数と最初に互いと併合された数（12 群中）、最も近い群が同じサブタイプの別の施設であった群の数（SFT を含む 26 群中））
                  - 最近傍重心法（nc.py run_binary と同じ: 基準のコホートの SFT と髄膜腫の平均のうち近い方に割り当てる）の SFT の感度・特異度と、
                    SFT 側に割り当てられた髄膜腫の枚数。2 方向（EBRAINS → 院内、院内 → EBRAINS）
none と all の行は、既存の出力（out/nc/binary/confusion.csv の original / centroid、out/robustness_checks/dendrogram_sensitivity.csv、
out/review_noa_checks/nearest_same_subtype.csv）と一致することを assert する。

出力 (output_dir/shift_composition/): vectors.csv, results.csv

Usage:
    uv run python shift_composition.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dendrogram import group_means
from dendrogram_bootstrap import stats_of
from utils.loader import load_config, load_data

SHIFTS = ["none", "all", "meningioma", "subtype_equal"]
SITE = {"ebrains": "EBRAINS", "patho2": "In-house"}


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def shift_vectors(df: pd.DataFrame, cfg: dict, ref: str, oth: str) -> tuple[dict[str, np.ndarray], list[str]]:
    X = np.stack(df["embedding"].values).astype(np.float64)
    src, sub = df["source"].to_numpy(), df["subtype"].to_numpy()
    sft = df["subtype"].str.contains("sft", case=False).to_numpy()
    E, P = src == ref, src == oth
    g = group_means(df, cfg)
    subs = list(dict.fromkeys(g.loc[~g["subtype"].str.contains("sft", case=False), "subtype"]))
    d_g = np.stack([X[E & (sub == s)].mean(0) - X[P & (sub == s)].mean(0) for s in subs])
    return {"none": np.zeros(X.shape[1]),
            "all": X[E].mean(0) - X[P].mean(0),
            "meningioma": X[E & ~sft].mean(0) - X[P & ~sft].mean(0),
            "subtype_equal": d_g.mean(0)}, subs


def nc_binary(X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> dict[str, int]:
    """nc.py run_binary と同じ割り当て（スコア = d(髄膜腫の平均) − d(SFT の平均)、> 0 で SFT）。"""
    C = np.stack([X[tr & (y == 0)].mean(0), X[tr & (y == 1)].mean(0)])
    Z = X[te]
    D = np.sqrt(((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1))
    p, t = (D[:, 0] - D[:, 1] > 0).astype(int), y[te]
    return {"n_sft": int(t.sum()), "sft_detected": int(((t == 1) & (p == 1)).sum()),
            "n_meningioma": int((t == 0).sum()), "meningioma_sft_side": int(((t == 0) & (p == 1)).sum())}


def main() -> None:
    cfg = load_config()
    root = Path(cfg["output_dir"])
    out_dir = root / "shift_composition"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = cfg["reference"]
    df = load_data(cfg, cfg.get("variants", {}).get("original", "original"))
    df = df.sort_values(["source", "case_id"]).reset_index(drop=True)
    oth = next(s for s in df["source"].unique() if s != ref)
    X = np.stack(df["embedding"].values).astype(np.float64)
    src = df["source"].to_numpy()
    y = df["subtype"].str.contains("sft", case=False).to_numpy().astype(int)
    E, P = src == ref, src == oth
    deltas, subs = shift_vectors(df, cfg, ref, oth)
    print(f"[{len(subs)} meningioma subtypes in both cohorts] " + ", ".join(subs))
    axis = {s: X[(src == s) & (y == 1)].mean(0) - X[(src == s) & (y == 0)].mean(0) for s in (ref, oth)}

    vec_rows, res_rows = [], []
    for name in SHIFTS:
        d = deltas[name]
        if name != "none":
            row = {"shift": name, "length": float(np.linalg.norm(d)), "cos_vs_all": _cos(d, deltas["all"])}
            for s in (ref, oth):
                u = axis[s] / np.linalg.norm(axis[s])
                row[f"cos_sft_axis_{s}"] = _cos(d, axis[s])
                row[f"proj_sft_axis_{s}"] = float(d @ u)
                row[f"half_sft_distance_{s}"] = float(np.linalg.norm(axis[s]) / 2)
            vec_rows.append(row)
        Xs = X.copy()
        Xs[P] += d
        shifted = df.assign(embedding=list(Xs))
        st = stats_of(shifted, cfg)
        assert st["n_subtypes"] == len(subs) + 1, st
        res = {"shift": name, "length": float(np.linalg.norm(d)),
               "adjacent_pairs_meningioma": st["adjacent_pairs_meningioma"],
               "sister_pairs_meningioma": st["sister_pairs_meningioma"],
               "nn_any_same_other": st["nn_any_same_other"], "n_groups": st["n_groups"]}
        for tr, te in ((ref, oth), (oth, ref)):
            m = nc_binary(Xs, y, src == tr, src == te)
            key = f"{tr}_to_{te}"
            res |= {f"{key}_sensitivity": f"{m['sft_detected']}/{m['n_sft']}",
                    f"{key}_specificity": f"{m['n_meningioma'] - m['meningioma_sft_side']}/{m['n_meningioma']}",
                    f"{key}_meningioma_sft_side": m["meningioma_sft_side"]}
        res_rows.append(res)
    V, R = pd.DataFrame(vec_rows), pd.DataFrame(res_rows)

    # 既存の出力との突き合わせ（none = 補正なし、all = 今の平行移動）
    cm = pd.read_csv(root / "nc" / "binary" / "confusion.csv")
    ds = pd.read_csv(root / "robustness_checks" / "dendrogram_sensitivity.csv")
    ds = ds[ds["set"] == "all groups in both cohorts"].set_index("condition")
    nn = pd.read_csv(root / "review_noa_checks" / "nearest_same_subtype.csv")
    nn = nn[nn["null"] == "slide"].set_index("condition")
    for name, variant in (("none", "original"), ("all", "centroid")):
        r = R.set_index("shift").loc[name]
        assert r["adjacent_pairs_meningioma"] == ds.loc[variant, "adjacent_pairs_meningioma"], (name, r)
        assert r["sister_pairs_meningioma"] == ds.loc[variant, "sister_pairs_meningioma"], (name, r)
        assert r["nn_any_same_other"] == nn.loc[variant, "observed"], (name, r)
        for tr, te in ((ref, oth), (oth, ref)):
            c = cm[(cm["train_source"] == tr) & (cm["test_source"] == te) & (cm["variant"] == variant)]
            n = {(int(a.true), int(a.pred)): int(a.n) for a in c.itertuples()}
            key = f"{tr}_to_{te}"
            assert r[f"{key}_sensitivity"] == f"{n[(1, 1)]}/{n[(1, 0)] + n[(1, 1)]}", (name, key)
            assert r[f"{key}_specificity"] == f"{n[(0, 0)]}/{n[(0, 0)] + n[(0, 1)]}", (name, key)
            assert r[f"{key}_meningioma_sft_side"] == n[(0, 1)], (name, key)
    dh = pd.read_csv(root / "distance_hierarchy" / "distances.csv")
    dh = dh[dh["variant"] == "original"].set_index("kind")
    assert np.isclose(V.set_index("shift").loc["all", "length"], dh.loc["cohort_all", "distance"])
    assert np.isclose(V.set_index("shift").loc["meningioma", "length"], dh.loc["cohort_men", "distance"])
    print("  check vs nc/binary/confusion.csv, dendrogram_sensitivity.csv, nearest_same_subtype.csv, distance_hierarchy: ok")

    V.to_csv(out_dir / "vectors.csv", index=False)
    R.to_csv(out_dir / "results.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(V.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print()
        print(R.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"  saved: {out_dir}/{{vectors,results}}.csv")


if __name__ == "__main__":
    main()
