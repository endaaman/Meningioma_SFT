"""review_noa_checks.py — 模擬査読（Neuro-Oncology Advances 役、2026-12-04）の指摘のうち、既存の埋め込みと出力だけで答えられる確認。

新しい解析はここだけに置く（既存の out/ は書き換えない）。乱数の種は 42。

(a) サブタイプの構造を、平行移動に依らない指標で確かめる（Mantel）。
    各コホートの中で、サブタイプの平均ベクトルどうしのユークリッド距離の行列を作り、2 コホートの行列の上三角を相関させる
    （Pearson と Spearman）。p 値は、片方の行列のサブタイプの並びを並べ替えたときの相関の分布による（片側、(1 + 以上の数) / (1 + 回数)）。
    平行移動は各コホートの中の距離を変えないので、この値は補正なしと平行移動で同じになる（assert で確かめる）。
    群: 髄膜腫の 12 サブタイプ（両コホートにあるもの）と、どちらかのコホートで 5 枚未満の群を除いたもの。SFT を足した版も出す。
(b) 「最も近い群が同じサブタイプの別の施設であった数」（dendrogram.pair_stats の nn_any_same_other。SFT を含む 13 群 × 2 施設 = 26 群）に、
    偶然の水準を付ける。帰無分布は 2 通り:
      slide  … 各コホートの中でスライドのサブタイプのラベルを並べ替えて、群の平均を作り直す（サブタイプの構造が無い場合）
      group  … 群の平均はそのまま、片方のコホートの群のサブタイプの名前を並べ替える（対応が無作為な場合）
    点推定は out/dendrogram/pairs.csv と一致することを assert。
(c) 推定と評価を分けた平行移動。各コホートの患者を無作為に半分に分け、片方の半分（A）で 2 コホートの平均の差を推定して、もう片方の半分（B）の
    院内のスライドに足し、B だけで群の平均を作って (b) と同じ数を数える。同じ B を、補正なし、B 自身から推定した平行移動でも数える。
    分け方を変えて繰り返す（両方の半分を評価に使う）。群は B の両コホートにあるサブタイプ（回ごとに数が変わるので、群の数に対する割合も出す）。
(d) 最近傍重心法の成績の区間と尤度比（out/nc/binary/confusion.csv の件数から。5 条件 × 2 方向）。
    感度・特異度は Wilson の区間。balanced accuracy の区間は、2 つの独立な割合の和の区間を成分の Wilson の区間から組み立てる方法
    （MOVER: 下限 = p1 + p2 − sqrt((p1 − l1)^2 + (p2 − l2)^2)、上限 = p1 + p2 + sqrt((u1 − p1)^2 + (u2 − p2)^2) を 2 で割る）。
    患者単位のブートストラップの percentile 区間は、感度が 22/22 のように 1 のとき感度の不確かさを含まないため。
    陽性尤度比 = 感度 / (1 − 特異度)、陰性尤度比 = (1 − 感度) / 特異度。感度が 1 のとき陰性尤度比は 0 で、上限は
    (1 − 感度の Wilson の下限) / 特異度の Wilson の下限。
(e) コサイン距離での最近傍重心法（補正なし、2 方向）。主解析は正規化していない埋め込みのユークリッド距離。

出力 (output_dir/review_noa_checks/):
    mantel.csv, nearest_same_subtype.csv, split_half.csv, split_half_draws.csv, nc_intervals.csv, cosine_nc.csv, summary.md

Usage:
    uv run python review_noa_checks.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from dendrogram import group_means, pair_stats, raw_distance, ward_linkage
from lp_bootstrap import _load_patients
from utils.display import CONDITIONS_FIG3
from utils.loader import load_config, load_data

SEED = 42
N_PERM_MANTEL = 10000
N_PERM_NN = 1000
N_SPLIT = 500
MIN_N = 5
Z95 = 1.959963984540054


def is_sft(s: pd.Series) -> pd.Series:
    return s.str.contains("sft", case=False) | s.str.contains("solitary", case=False)


# ── 速い群平均（numpy）──────────────────────────────────────────────────────────────────────────────
def site_subtype_means(X: np.ndarray, site: np.ndarray, sub: np.ndarray, subs: list[int]) -> np.ndarray:
    """(2, len(subs), d) の群平均。site は 0/1、sub は整数のコード。"""
    out = np.empty((2, len(subs), X.shape[1]))
    for s in (0, 1):
        for k, g in enumerate(subs):
            out[s, k] = X[(site == s) & (sub == g)].mean(axis=0)
    return out


def nn_any_same_other(M: np.ndarray) -> int:
    """M: (2, k, d)。2k 個の群のうち、自分以外で最も近い群が「同じサブタイプ・別施設」である数（dendrogram.pair_stats と同じ定義）。"""
    k = M.shape[1]
    V = M.reshape(2 * k, -1)
    D = np.linalg.norm(V[:, None, :] - V[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(axis=1)
    partner = (np.arange(2 * k) + k) % (2 * k)
    return int((nn == partner).sum())


def upper(D: np.ndarray) -> np.ndarray:
    return D[np.triu_indices(len(D), 1)]


def mantel(Da: np.ndarray, Db: np.ndarray, rng: np.random.Generator, n_perm: int) -> dict:
    a, b = upper(Da), upper(Db)
    r = float(np.corrcoef(a, b)[0, 1])
    rs = float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    k = len(Da)
    cnt = cnt_s = 0
    ra = rankdata(a)
    for _ in range(n_perm):
        p = rng.permutation(k)
        bp = upper(Db[np.ix_(p, p)])
        cnt += np.corrcoef(a, bp)[0, 1] >= r - 1e-12
        cnt_s += np.corrcoef(ra, rankdata(bp))[0, 1] >= rs - 1e-12
    return {"n_groups": k, "n_pairs": len(a), "pearson_r": r, "p_pearson": (1 + cnt) / (1 + n_perm),
            "spearman_r": rs, "p_spearman": (1 + cnt_s) / (1 + n_perm), "n_perm": n_perm}


def wilson(k: int, n: int) -> tuple[float, float]:
    p = k / n
    den = 1 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / den
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def ba_mover(tp: int, fn: int, tn: int, fp: int) -> tuple[float, float, float]:
    """balanced accuracy と、成分の Wilson の区間から組み立てた 95% 区間（MOVER）。"""
    p1, p2 = tp / (tp + fn), tn / (tn + fp)
    (l1, u1), (l2, u2) = wilson(tp, tp + fn), wilson(tn, tn + fp)
    lo = (p1 + p2 - math.sqrt((p1 - l1) ** 2 + (p2 - l2) ** 2)) / 2
    hi = (p1 + p2 + math.sqrt((u1 - p1) ** 2 + (u2 - p2) ** 2)) / 2
    return (p1 + p2) / 2, lo, min(1.0, hi)


def main() -> None:
    cfg = load_config()
    ref = cfg["reference"]
    oth = next(k for k in cfg["embedding"] if k != ref)
    out = Path(cfg["output_dir"]) / "review_noa_checks"
    out.mkdir(parents=True, exist_ok=True)
    data = {v: load_data(cfg, cfg["variants"].get(v, v)).reset_index(drop=True) for v in CONDITIONS_FIG3}
    base = data["original"]
    for v, d in data.items():
        assert (d["case_id"].values == base["case_id"].values).all() and (d["subtype"].values == base["subtype"].values).all(), v

    # ── (a) Mantel ────────────────────────────────────────────────────────────────────────────────
    rows = []
    for v in ("original", "centroid"):
        g = group_means(data[v], cfg)
        n_min = g.groupby("subtype")["n"].min()
        sft = set(g.loc[is_sft(g["subtype"]), "subtype"])
        assert len(sft) == 1, sft
        men = [s for s in dict.fromkeys(g["subtype"]) if s not in sft]
        sets = {"meningioma subtypes in both cohorts": men,
                f"excluding groups with < {MIN_N} slides in either cohort": [s for s in men if n_min[s] >= MIN_N],
                "meningioma subtypes + SFT": men + sorted(sft)}
        for name, subs in sets.items():
            Ds = {}
            for src in (ref, oth):
                gg = g[g["source"] == src].set_index("subtype").loc[subs]
                V = np.stack(gg["mean"].values)
                Ds[src] = np.linalg.norm(V[:, None] - V[None], axis=2)
            rows.append({"condition": v, "set": name, **mantel(Ds[ref], Ds[oth], np.random.default_rng(SEED), N_PERM_MANTEL),
                         "excluded": ", ".join(s for s in men if s not in subs)})
    A = pd.DataFrame(rows)
    for name, gset in A.groupby("set"):
        o, c = gset[gset["condition"] == "original"].iloc[0], gset[gset["condition"] == "centroid"].iloc[0]
        print(f"  [{name}] original vs translation: |Δ Pearson| = {abs(o['pearson_r'] - c['pearson_r']):.2e}, |Δ Spearman| = {abs(o['spearman_r'] - c['spearman_r']):.2e}")
        # 平行移動の h5 は float32 で保存した埋め込みなので、丸めの分だけ違う
        assert abs(o["pearson_r"] - c["pearson_r"]) < 1e-5 and abs(o["spearman_r"] - c["spearman_r"]) < 1e-5, name
    A.to_csv(out / "mantel.csv", index=False)
    print(A.to_string(index=False))

    # ── (b) 最も近い群が同じサブタイプの別施設である数と、偶然の水準 ───────────────────────────────
    pairs = pd.read_csv(Path(cfg["output_dir"]) / "dendrogram" / "pairs.csv").set_index("variant")
    site = (base["source"] == oth).to_numpy().astype(int)       # 0 = 基準（EBRAINS）、1 = 院内
    common = sorted(set(base.loc[site == 0, "subtype"]) & set(base.loc[site == 1, "subtype"]))
    code = {s: i for i, s in enumerate(sorted(base["subtype"].unique()))}
    sub = base["subtype"].map(code).to_numpy()
    subs = [code[s] for s in common]
    rows = []
    for v in CONDITIONS_FIG3:
        X = np.stack(data[v]["embedding"].values).astype(np.float64)
        M = site_subtype_means(X, site, sub, subs)
        obs = nn_any_same_other(M)
        assert obs == int(pairs.loc[v, "nn_any_same_other"]) and 2 * len(subs) == int(pairs.loc[v, "n_groups"]), (v, obs)
        rng = np.random.default_rng(SEED)
        null_slide = np.empty(N_PERM_NN, dtype=int)
        for b in range(N_PERM_NN):
            sp = sub.copy()
            for s in (0, 1):
                idx = np.where(site == s)[0]
                sp[idx] = sub[rng.permutation(idx)]
            null_slide[b] = nn_any_same_other(site_subtype_means(X, site, sp, subs))
        rng = np.random.default_rng(SEED)
        null_group = np.empty(N_PERM_NN, dtype=int)
        for b in range(N_PERM_NN):
            Mp = M.copy()
            Mp[1] = M[1][rng.permutation(len(subs))]
            null_group[b] = nn_any_same_other(Mp)
        for name, nl in (("slide", null_slide), ("group", null_group)):
            rows.append({"condition": v, "n_groups": 2 * len(subs), "observed": obs, "null": name, "null_mean": nl.mean(),
                         "null_q025": np.quantile(nl, 0.025), "null_q975": np.quantile(nl, 0.975), "null_max": int(nl.max()),
                         "p": (1 + int((nl >= obs).sum())) / (1 + N_PERM_NN), "n_perm": N_PERM_NN})
    B = pd.DataFrame(rows)
    B.to_csv(out / "nearest_same_subtype.csv", index=False)
    print(B.to_string(index=False))

    # ── (c) 推定と評価を分けた平行移動 ────────────────────────────────────────────────────────────
    X0 = np.stack(base["embedding"].values).astype(np.float64)
    patients = np.empty(len(base), dtype=object)
    for src in (ref, oth):
        m = (base["source"] == src).to_numpy()
        patients[m] = _load_patients(cfg, src, base.loc[m, "case_id"]).to_numpy()
    pat_idx = {s: [np.where((site == s) & (patients == p))[0] for p in pd.unique(patients[site == s])] for s in (0, 1)}
    rng = np.random.default_rng(SEED)
    draws = []
    for rep in range(N_SPLIT):
        half = np.zeros(len(base), dtype=int)
        for s in (0, 1):
            perm = rng.permutation(len(pat_idx[s]))
            for j in perm[: len(perm) // 2]:
                half[pat_idx[s][j]] = 1
        for ev in (0, 1):                      # ev = 評価に使う半分、1 − ev = 推定に使う半分
            est = half == 1 - ev
            evm = half == ev
            delta_other = X0[est & (site == 0)].mean(axis=0) - X0[est & (site == 1)].mean(axis=0)
            delta_own = X0[evm & (site == 0)].mean(axis=0) - X0[evm & (site == 1)].mean(axis=0)
            present = [g for g in subs if ((sub == g) & evm & (site == 0)).any() and ((sub == g) & evm & (site == 1)).any()]
            Xe, se, sb = X0[evm], site[evm], sub[evm]
            for name, d in (("none", None), ("translation estimated on the other half", delta_other),
                            ("translation estimated on the same half", delta_own)):
                Xc = Xe.copy()
                if d is not None:
                    Xc[se == 1] += d
                k = nn_any_same_other(site_subtype_means(Xc, se, sb, present))
                draws.append({"rep": rep, "eval_half": ev, "correction": name, "n_groups": 2 * len(present), "count": k,
                              "fraction": k / (2 * len(present)),
                              "cos_other_own": float(delta_other @ delta_own / np.linalg.norm(delta_other) / np.linalg.norm(delta_own)),
                              "norm_diff_ratio": float(np.linalg.norm(delta_other - delta_own) / np.linalg.norm(delta_own))})
    Dr = pd.DataFrame(draws)
    Dr.to_csv(out / "split_half_draws.csv", index=False)
    q = lambda s, p: float(np.quantile(s, p))   # noqa: E731
    C = Dr.groupby("correction", sort=False).agg(
        n_draws=("count", "size"), n_groups_median=("n_groups", "median"), n_groups_min=("n_groups", "min"), n_groups_max=("n_groups", "max"),
        count_median=("count", "median"), count_q025=("count", lambda s: q(s, 0.025)), count_q975=("count", lambda s: q(s, 0.975)),
        fraction_median=("fraction", "median"), fraction_q025=("fraction", lambda s: q(s, 0.025)),
        fraction_q975=("fraction", lambda s: q(s, 0.975))).reset_index()
    wide = Dr.pivot_table(index=["rep", "eval_half"], columns="correction", values="count")
    diff = wide["translation estimated on the other half"] - wide["translation estimated on the same half"]
    C["diff_vs_same_half_median"] = [np.nan, float(diff.median()), 0.0]
    C["diff_vs_same_half_q025"] = [np.nan, q(diff, 0.025), 0.0]
    C["diff_vs_same_half_q975"] = [np.nan, q(diff, 0.975), 0.0]
    C["cos_other_own_median"] = float(Dr["cos_other_own"].median())
    C["norm_diff_ratio_median"] = float(Dr["norm_diff_ratio"].median())
    C.to_csv(out / "split_half.csv", index=False)
    print(C.to_string(index=False))

    # ── (d) 最近傍重心法の区間と尤度比 ────────────────────────────────────────────────────────────
    conf = pd.read_csv(Path(cfg["output_dir"]) / "nc" / "binary" / "confusion.csv")
    boot = pd.read_csv(Path(cfg["output_dir"]) / "nc" / "binary" / "bootstrap.csv")
    rows = []
    for (tr, te, v), g in conf.groupby(["train_source", "test_source", "variant"], sort=False):
        if v not in CONDITIONS_FIG3:
            continue
        cm = {(int(t), int(p)): int(n) for t, p, n in zip(g["true"], g["pred"], g["n"])}
        tp, fn, tn, fp = cm.get((1, 1), 0), cm.get((1, 0), 0), cm.get((0, 0), 0), cm.get((0, 1), 0)
        ba, lo, hi = ba_mover(tp, fn, tn, fp)
        b = boot[(boot["train_source"] == tr) & (boot["test_source"] == te) & (boot["variant"] == v) & (boot["metric"] == "balanced_accuracy")].iloc[0]
        assert abs(b["value"] - ba) < 1e-9
        sens, spec = tp / (tp + fn), tn / (tn + fp)
        (sl, su), (pl, pu) = wilson(tp, tp + fn), wilson(tn, tn + fp)
        rows.append({"train": tr, "test": te, "condition": v, "tp": tp, "fn": fn, "tn": tn, "fp": fp,
                     "sensitivity": sens, "sens_lo": sl, "sens_hi": su, "specificity": spec, "spec_lo": pl, "spec_hi": pu,
                     "balanced_accuracy": ba, "ba_mover_lo": lo, "ba_mover_hi": hi, "ba_boot_lo": b["ci_low"], "ba_boot_hi": b["ci_high"],
                     "lr_pos": sens / (1 - spec) if spec < 1 else math.inf, "lr_neg": (1 - sens) / spec,
                     "lr_neg_upper": (1 - sl) / pl})
    Dn = pd.DataFrame(rows)
    Dn.to_csv(out / "nc_intervals.csv", index=False)
    print(Dn[["train", "test", "condition", "balanced_accuracy", "ba_mover_lo", "ba_mover_hi", "ba_boot_lo", "ba_boot_hi", "lr_pos", "lr_neg_upper"]].to_string(index=False))

    # ── (e) コサイン距離での最近傍重心法（補正なし）───────────────────────────────────────────────
    y = is_sft(base["subtype"]).to_numpy().astype(int)
    rows = []
    for tr, te in ((0, 1), (1, 0)):
        c_sft, c_men = X0[(site == tr) & (y == 1)].mean(axis=0), X0[(site == tr) & (y == 0)].mean(axis=0)
        Xt, yt = X0[site == te], y[site == te]
        cosd = lambda a, c: 1 - (a @ c) / (np.linalg.norm(a, axis=1) * np.linalg.norm(c))   # noqa: E731
        pred = (cosd(Xt, c_men) - cosd(Xt, c_sft) > 0).astype(int)
        eu = (np.linalg.norm(Xt - c_men, axis=1) - np.linalg.norm(Xt - c_sft, axis=1) > 0).astype(int)
        tp, fn = int(((pred == 1) & (yt == 1)).sum()), int(((pred == 0) & (yt == 1)).sum())
        tn, fp = int(((pred == 0) & (yt == 0)).sum()), int(((pred == 1) & (yt == 0)).sum())
        ce = conf[(conf["train_source"] == (ref, oth)[tr]) & (conf["test_source"] == (ref, oth)[te]) & (conf["variant"] == "original")]
        cme = {(int(t), int(p)): int(n) for t, p, n in zip(ce["true"], ce["pred"], ce["n"])}
        assert int(((eu == 1) & (yt == 1)).sum()) == cme.get((1, 1), 0) and int(((eu == 1) & (yt == 0)).sum()) == cme.get((0, 1), 0), "ユークリッド距離の再現が nc.py と合わない"
        rows.append({"train": (ref, oth)[tr], "test": (ref, oth)[te], "distance": "cosine", "tp": tp, "fn": fn, "tn": tn, "fp": fp,
                     "n_differ_from_euclidean": int((pred != eu).sum()), "norm_median": float(np.median(np.linalg.norm(Xt, axis=1)))})
    E = pd.DataFrame(rows)
    E.to_csv(out / "cosine_nc.csv", index=False)
    print(E.to_string(index=False))

    L = ["# review_noa_checks（2026-12-04）", "", "## (a) Mantel（コホートの中のサブタイプ間の距離の行列の一致。補正なしと平行移動で同じ値）", "",
         "| 群 | 群の数 | Pearson r | p | Spearman r | p |", "|---|---|---|---|---|---|"]
    for r in A[A["condition"] == "original"].itertuples():
        L.append(f"| {r.set} | {r.n_groups} | {r.pearson_r:.3f} | {r.p_pearson:.4f} | {r.spearman_r:.3f} | {r.p_spearman:.4f} |")
    L += ["", "## (b) 最も近い群が同じサブタイプの別の施設であった数（26 群）と偶然の水準", "",
          "| 条件 | 観測 | 帰無 | 平均 | 2.5–97.5% | 最大 | p |", "|---|---|---|---|---|---|---|"]
    for r in B.itertuples():
        L.append(f"| {r.condition} | {r.observed} | {r.null} | {r.null_mean:.2f} | {r.null_q025:.0f}–{r.null_q975:.0f} | {r.null_max} | {r.p:.4f} |")
    L += ["", f"## (c) 推定と評価を分けた平行移動（{N_SPLIT} 回 × 2 つの半分）", "",
          "| 補正 | 群の数（中央値、範囲） | 数（中央値 [2.5–97.5%]） | 割合（中央値 [2.5–97.5%]） |", "|---|---|---|---|"]
    for r in C.itertuples():
        L.append(f"| {r.correction} | {r.n_groups_median:.0f}（{r.n_groups_min}–{r.n_groups_max}） | {r.count_median:.0f} [{r.count_q025:.0f}–{r.count_q975:.0f}] | "
                 f"{r.fraction_median:.2f} [{r.fraction_q025:.2f}–{r.fraction_q975:.2f}] |")
    L += ["", f"別の半分で推定した平行移動 − 同じ半分で推定した平行移動（数の差）: 中央値 {diff.median():.0f}、2.5–97.5% {q(diff, 0.025):.0f}–{q(diff, 0.975):.0f}。"
          f" 2 つの推定のコサイン類似度の中央値 {Dr['cos_other_own'].median():.4f}、差のノルムの比の中央値 {Dr['norm_diff_ratio'].median():.3f}。",
          "", "## (d) 最近傍重心法の balanced accuracy の区間（MOVER）と尤度比", "",
          "| 基準 → 判定 | 条件 | BA | MOVER | ブートストラップ | LR+ | LR− の上限 |", "|---|---|---|---|---|---|---|"]
    for r in Dn.itertuples():
        L.append(f"| {r.train} → {r.test} | {r.condition} | {r.balanced_accuracy:.3f} | [{r.ba_mover_lo:.3f}, {r.ba_mover_hi:.3f}] | "
                 f"[{r.ba_boot_lo:.3f}, {r.ba_boot_hi:.3f}] | {r.lr_pos:.1f} | {r.lr_neg_upper:.3f} |")
    L += ["", "## (e) コサイン距離での最近傍重心法（補正なし）", "", "| 基準 → 判定 | 感度 | 特異度 | ユークリッド距離と割り当てが違う数 |", "|---|---|---|---|"]
    for r in E.itertuples():
        L.append(f"| {r.train} → {r.test} | {r.tp}/{r.tp + r.fn} | {r.tn}/{r.tn + r.fp} | {r.n_differ_from_euclidean} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print(f"  saved: {out}")


if __name__ == "__main__":
    main()
