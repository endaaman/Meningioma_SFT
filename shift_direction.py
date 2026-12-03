"""shift_direction.py — 施設間シフトの向き（群ごと）の一致度。

群（全体 / 髄膜腫全体 / SFT / 各サブタイプ）ごとに、施設間シフト
    shift = mean(reference) − mean(other)   （other → reference の向き）
を求め、全体シフトとの cos を比べる。cos が群によらず高ければ、施設差は群に依存しない
ほぼ一様な平行移動であり、centroid（重心）補正の前提が成り立つ。

  対照:  施設内の SFT − 髄膜腫 方向（生物学的な差）と全体シフトの cos
  帰無1: 施設ラベルをシャッフルしたときの cos(髄膜腫全体シフト, SFT シフト)
  帰無2: 例数を揃えた帰無 — 各群と同じ (n_reference, n_other) を髄膜腫全体から無作為に抜いて
         作ったシフトと全体シフトの cos。観測 cos がこの分布の中にあれば、群ごとの cos の低さは
         例数の少なさで説明できる（群固有のずれは無い）。

出力 (output_dir/shift_direction/):
    shift_direction_{variant}.csv        — 群ごとの |shift|・cos・帰無2 の分位点
    bio_direction_{variant}.csv          — 施設内 SFT − 髄膜腫 方向との cos（対照）
    null_shuffle_{variant}.csv           — 帰無1 の要約
    shift_direction_{variant}.png        — a: 群ごとの cos と帰無2 / b: |shift|
    shift_vs_bio_{variant}.png           — c: 全体シフトと施設内 SFT − 髄膜腫 方向（角度と長さを保った 2 次元図）
    subtype_distance_pairs_{variant}.csv — d: 施設内の組織型平均どうしの距離（両施設、組ごと）
    subtype_distance_scaling_{variant}.csv — d の要約（原点を通る傾き・相関・組織型内のばらつきの比）

Usage:
    uv run python shift_direction.py
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.display import SITE_LABELS, ordered_subtypes, shorten, subtype_color_map
from utils.loader import load_config, load_data

SITE_LABEL = SITE_LABELS   # 施設の表示名は utils/display.py の 1 か所
ALL = "All"
MENI = "Meningioma (all)"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _shift(X: np.ndarray, dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    return X[dst].mean(axis=0) - X[src].mean(axis=0)


# ── compute ───────────────────────────────────────────────────────────────────

def compute(merged: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sd_cfg = cfg.get("shift_direction", {})
    min_n: int = sd_cfg.get("min_n", 5)
    n_perm: int = sd_cfg.get("n_perm", 1000)
    rng = np.random.default_rng(sd_cfg.get("seed", 42))

    reference: str = cfg["reference"]
    other = next(s for s in merged["source"].unique() if s != reference)
    print(f"  shift = mean({reference}) − mean({other})")

    X = np.stack(merged["embedding"].values).astype(np.float64)
    is_ref = (merged["source"] == reference).values
    is_oth = ~is_ref
    is_sft = merged["subtype"].str.lower().str.contains("sft").values

    groups: dict[str, np.ndarray] = {
        ALL: np.ones(len(merged), dtype=bool),
        MENI: ~is_sft,
    }
    for sub in ordered_subtypes(set(merged["subtype"]), cfg):
        m = (merged["subtype"] == sub).values
        if (m & is_ref).sum() >= min_n and (m & is_oth).sum() >= min_n:
            groups[sub] = m
        else:
            print(f"  skip {sub}: n={int((m & is_ref).sum())}/{int((m & is_oth).sum())} < {min_n}")

    d_all = _shift(X, is_ref, is_oth)
    d_meni = _shift(X, is_ref & ~is_sft, is_oth & ~is_sft)
    meni_ref = np.flatnonzero(is_ref & ~is_sft)
    meni_oth = np.flatnonzero(is_oth & ~is_sft)

    rows = []
    for name, m in groups.items():
        n_ref, n_oth = int((m & is_ref).sum()), int((m & is_oth).sum())
        d = _shift(X, m & is_ref, m & is_oth)
        obs = _cos(d, d_all)
        # 帰無2: 髄膜腫全体から同じ例数を抜いたシフト
        null = np.array([
            _cos(X[rng.choice(meni_ref, n_ref, replace=False)].mean(axis=0)
                 - X[rng.choice(meni_oth, n_oth, replace=False)].mean(axis=0), d_all)
            for _ in range(n_perm)
        ]) if name not in (ALL, MENI) else np.full(1, np.nan)
        lo, med, hi = (np.nanquantile(null, [0.025, 0.5, 0.975]) if name not in (ALL, MENI)
                       else (np.nan, np.nan, np.nan))
        rows.append({
            "group": name,
            f"n_{reference}": n_ref,
            f"n_{other}": n_oth,
            "shift_norm": float(np.linalg.norm(d)),
            "cos_vs_all": obs,
            "cos_vs_meningioma": _cos(d, d_meni),
            "null_matched_q025": lo,
            "null_matched_q50": med,
            "null_matched_q975": hi,
            # 片側: 髄膜腫から同数抜いたときに観測以下の cos が出る割合（小さいほど群固有のずれ）
            "p_lower": float((null <= obs).mean()) if name not in (ALL, MENI) else np.nan,
        })
    table = pd.DataFrame(rows)

    # 対照: 施設内の SFT − 髄膜腫 方向
    bio_rows = []
    for site, s in ((reference, is_ref), (other, is_oth)):
        bio = _shift(X, s & is_sft, s & ~is_sft)
        bio_rows.append({"site": site, "cos_shift_vs_sft_minus_meningioma": _cos(d_all, bio),
                         "norm_sft_minus_meningioma": float(np.linalg.norm(bio)),
                         "norm_shift_all": float(np.linalg.norm(d_all))})
    bio_table = pd.DataFrame(bio_rows)

    # 帰無1: 施設ラベルのシャッフル
    src = is_ref.copy()
    null1 = []
    for _ in range(n_perm):
        rng.shuffle(src)
        null1.append(_cos(_shift(X, src & ~is_sft, ~src & ~is_sft), _shift(X, src & is_sft, ~src & is_sft)))
    null1 = np.array(null1)
    obs1 = _cos(d_meni, _shift(X, is_ref & is_sft, is_oth & is_sft))
    null_table = pd.DataFrame([{
        "statistic": "cos(meningioma shift, SFT shift)",
        "observed": obs1,
        "null_mean": float(null1.mean()),
        "null_q975": float(np.quantile(null1, 0.975)),
        "null_max": float(null1.max()),
        "p_upper": float((null1 >= obs1).mean()),
        "n_perm": n_perm,
    }])
    return table, bio_table, null_table


# ── plot ──────────────────────────────────────────────────────────────────────

def _labels_colors(table: pd.DataFrame, cfg: dict) -> tuple[list[str], list]:
    subs = [g for g in table["group"] if g not in (ALL, MENI)]
    cmap = subtype_color_map(subs, cfg)
    colors = ["#555555", "#555555"] + [cmap[g] for g in subs]
    labels = [ALL, MENI] + [shorten(g, cfg) for g in subs]
    n_cols = [c for c in table.columns if c.startswith("n_")]
    labels = [f"{lb}  ({r[n_cols[0]]}/{r[n_cols[1]]})" for lb, (_, r) in zip(labels, table.iterrows())]
    return labels, colors


def _style_rows(ax: plt.Axes) -> None:
    ax.axhline(1.5, color="#dddddd", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)


def draw_cos(ax: plt.Axes, table: pd.DataFrame, cfg: dict, fontsize: float = 10) -> None:
    """a: 群ごとの全体シフトとの cos と、例数を揃えた帰無の 95% 区間。"""
    labels, colors = _labels_colors(table, cfg)
    y = np.arange(len(table))
    has_null = table["null_matched_q025"].notna().values
    ax.hlines(y[has_null], table["null_matched_q025"][has_null], table["null_matched_q975"][has_null],
              color="#c8c8c8", lw=7, zorder=1, label="matched-n null (95%)")
    ax.scatter(table["null_matched_q50"][has_null], y[has_null], marker="|", s=90, color="#909090", zorder=2)
    ax.scatter(table["cos_vs_all"], y, c=colors, s=55, zorder=3, edgecolors="white", linewidths=0.8)
    ax.set_xlim(0.5, 1.02)
    ax.set_xlabel("cos(group shift, overall shift)", fontsize=fontsize)
    ax.legend(loc="lower left", frameon=False, fontsize=fontsize - 1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=fontsize)
    ax.set_ylim(len(table) - 0.5, -0.5)
    _style_rows(ax)


def draw_norm(ax: plt.Axes, table: pd.DataFrame, cfg: dict, fontsize: float = 10) -> None:
    """b: 群ごとのシフトの大きさ（破線 = 全体）。y は draw_cos と共有する前提。"""
    _, colors = _labels_colors(table, cfg)
    y = np.arange(len(table))
    ax.scatter(table["shift_norm"], y, c=colors, s=55, edgecolors="white", linewidths=0.8, zorder=3)
    ax.axvline(table.loc[table["group"] == ALL, "shift_norm"].iloc[0], color="#bbbbbb", lw=1, ls="--", zorder=1)
    ax.set_xlim(0, max(table["shift_norm"]) * 1.15)
    ax.set_xlabel("|shift|", fontsize=fontsize)
    ax.set_ylim(len(table) - 0.5, -0.5)
    _style_rows(ax)


def draw_bio(ax: plt.Axes, bio_table: pd.DataFrame, cfg: dict, fontsize: float = 10) -> None:
    """c: 全体シフト（x 軸方向）と各施設内の SFT − 髄膜腫 方向を、角度と長さを保って描く。

    768 次元の 2 本のベクトルが張る平面に射影した図なので、角度（arccos）と長さは実測どおり。
    """
    src_colors: dict = cfg.get("display", {}).get("colors", {}).get("sources", {})
    shift_len = float(bio_table["norm_shift_all"].iloc[0])
    arrow = dict(length_includes_head=True, head_width=0.45, head_length=0.6, lw=2)
    ax.arrow(0, 0, shift_len, 0, color="#777777", **arrow)
    ax.text(shift_len / 2, -0.55, f"site shift\n|{shift_len:.1f}|", ha="center", va="top",
            fontsize=fontsize - 1, color="#555555")
    max_len = shift_len
    for i, (_, r) in enumerate(bio_table.iterrows()):
        c, L = float(r["cos_shift_vs_sft_minus_meningioma"]), float(r["norm_sft_minus_meningioma"])
        th = np.arccos(np.clip(c, -1, 1))
        dx, dy = L * np.cos(th), L * np.sin(th)
        color = src_colors.get(r["site"], "#333333")
        ax.arrow(0, 0, dx, dy, color=color, **arrow)
        # 1 本目は先端の右、2 本目は中ほどの左にラベルを置いて重なりを避ける
        tx, ty, ha = (dx + 0.4, dy, "left") if i == 0 else (dx * 0.55 - 0.9, dy * 0.55, "right")
        ax.text(tx, ty, f"SFT − meningioma\n({SITE_LABEL.get(r['site'], r['site'])}) |{L:.1f}|\n{np.degrees(th):.0f}°, cos {c:.2f}",
                ha=ha, va="center", fontsize=fontsize - 1, color=color)
        max_len = max(max_len, L)
    ax.set_aspect("equal")
    ax.set_xlim(-max_len * 0.75, max_len * 1.0)
    ax.set_ylim(-max_len * 0.25, max_len * 1.35)
    ax.axis("off")


def plot(table: pd.DataFrame, cfg: dict, reference: str, other: str, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 0.42 * len(table) + 1.6), sharey=True,
                                   gridspec_kw={"width_ratios": [3, 2], "wspace": 0.08})
    draw_cos(ax1, table, cfg)
    draw_norm(ax2, table, cfg)
    fig.suptitle(f"Site shift direction ({other} → {reference}); n = {reference}/{other}", fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out_path}")


def plot_bio(bio_table: pd.DataFrame, cfg: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    draw_bio(ax, bio_table, cfg)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out_path}")


# ── 組織型の平均どうしの距離の施設間の比（一様な縮み） ──────────────────────────

def compute_scaling(merged: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """施設内の組織型平均どうしの距離を両施設で比べる（両施設で min_n 例以上の組織型）。

    施設差がノイズの上乗せだけなら平均どうしの距離の比は 1、形を保った一様な縮みなら
    組織型内のばらつきの比と同じ値になる。平行移動の影響を受けない（施設内の距離）。
    返り値: (組の表, 要約の 1 行表)
    """
    min_n: int = cfg.get("shift_direction", {}).get("min_n", 5)
    reference: str = cfg["reference"]
    other = next(s for s in merged["source"].unique() if s != reference)
    X = np.stack(merged["embedding"].values).astype(np.float64)
    src, sub = merged["source"].values, merged["subtype"].values
    subs = [t for t in ordered_subtypes(set(sub), cfg)
            if ((sub == t) & (src == reference)).sum() >= min_n and ((sub == t) & (src == other)).sum() >= min_n]
    mu = {(t, s): X[(sub == t) & (src == s)].mean(axis=0) for t in subs for s in (reference, other)}
    n = {(t, s): int(((sub == t) & (src == s)).sum()) for t in subs for s in (reference, other)}

    def within_rms(s: str) -> float:
        return float(np.sqrt(np.mean([((X[(sub == t) & (src == s)] - mu[(t, s)]) ** 2).sum(axis=1).mean()
                                      for t in subs])))

    w_ref, w_oth = within_rms(reference), within_rms(other)
    rows = []
    for a, b in combinations(subs, 2):
        d_ref = float(np.linalg.norm(mu[(a, reference)] - mu[(b, reference)]))
        d_oth = float(np.linalg.norm(mu[(a, other)] - mu[(b, other)]))
        # 例数が少ないと平均の推定誤差で距離が上振れする分を差し引いた距離
        b_ref = w_ref ** 2 / n[(a, reference)] + w_ref ** 2 / n[(b, reference)]
        b_oth = w_oth ** 2 / n[(a, other)] + w_oth ** 2 / n[(b, other)]
        rows.append({"subtype_a": a, "subtype_b": b, f"d_{reference}": d_ref, f"d_{other}": d_oth,
                     f"d_{reference}_corrected": float(np.sqrt(max(d_ref ** 2 - b_ref, 0.0))),
                     f"d_{other}_corrected": float(np.sqrt(max(d_oth ** 2 - b_oth, 0.0)))})
    pairs = pd.DataFrame(rows)
    x, y = pairs[f"d_{reference}"].to_numpy(), pairs[f"d_{other}"].to_numpy()
    slope0 = float((x @ y) / (x @ x))                       # 原点を通る回帰
    slope, intercept = (float(v) for v in np.polyfit(x, y, 1))  # 通常の回帰
    ratio = y / x
    ratio_c = pairs[f"d_{other}_corrected"].to_numpy() / pairs[f"d_{reference}_corrected"].to_numpy()
    summary = pd.DataFrame([{
        "reference": reference, "other": other, "n_subtypes": len(subs), "n_pairs": len(pairs),
        "slope_origin": slope0, "slope_ols": slope, "intercept_ols": intercept,
        "pearson_r": float(np.corrcoef(x, y)[0, 1]),
        "ratio_median": float(np.median(ratio)), "ratio_q25": float(np.quantile(ratio, 0.25)),
        "ratio_q75": float(np.quantile(ratio, 0.75)),
        "ratio_corrected_median": float(np.median(ratio_c)),
        f"within_rms_{reference}": w_ref, f"within_rms_{other}": w_oth, "within_ratio": w_oth / w_ref,
    }])
    return pairs, summary


def draw_scaling(ax: plt.Axes, pairs: pd.DataFrame, summary: pd.DataFrame, fontsize: float = 10) -> None:
    """d: 組織型の平均どうしの距離（横 = reference、縦 = 対象施設）。原点を通る傾きの線と y = x。"""
    s = summary.iloc[0]
    ref, oth = s["reference"], s["other"]
    x, y = pairs[f"d_{ref}"].to_numpy(), pairs[f"d_{oth}"].to_numpy()
    lim = float(max(x.max(), y.max())) * 1.08
    ax.plot([0, lim], [0, lim], ls="--", lw=0.8, color="#999999", zorder=1)
    ax.plot([0, lim], [0, lim * s["slope_origin"]], lw=1.2, color="#333333", zorder=2)
    ax.scatter(x, y, s=12, color="#666666", edgecolors="white", linewidths=0.4, zorder=3)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
    ax.set_xlabel(f"Distance between subtype means ({SITE_LABEL.get(ref, ref)})", fontsize=fontsize - 1)
    ax.set_ylabel(f"Distance between subtype means ({SITE_LABEL.get(oth, oth)})", fontsize=fontsize - 1)
    ax.tick_params(labelsize=fontsize - 2)
    ax.text(0.04, 0.96,
            f"slope {s['slope_origin']:.2f} (through origin)\nr = {s['pearson_r']:.2f}, {int(s['n_pairs'])} pairs\n"
            f"within-subtype SD ratio {s['within_ratio']:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=fontsize - 1.5)
    ax.text(lim * 0.97, lim * 0.97, "y = x", ha="right", va="top", fontsize=fontsize - 2, color="#999999")
    ax.spines[["top", "right"]].set_visible(False)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    cfg = load_config()
    variant = cfg.get("shift_direction", {}).get("variant", "original")
    dir_key = cfg.get("variants", {}).get(variant, variant)
    out_dir = Path(cfg["output_dir"]) / "shift_direction"

    print(f"[shift_direction] variant={variant}")
    merged = load_data(cfg, dir_key)
    if merged.empty:
        print("  SKIP: no data")
        return
    print(f"  {len(merged)} cases, sources: {sorted(merged['source'].unique())}")

    table, bio_table, null_table = compute(merged, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs, scaling = compute_scaling(merged, cfg)
    for name, df in (("shift_direction", table), ("bio_direction", bio_table), ("null_shuffle", null_table),
                     ("subtype_distance_pairs", pairs), ("subtype_distance_scaling", scaling)):
        path = out_dir / f"{name}_{variant}.csv"
        df.to_csv(path, index=False)
        print(f"  saved: {path}")

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.round(3).to_string(index=False))
        print(bio_table.round(3).to_string(index=False))
        print(null_table.round(3).to_string(index=False))

    reference = cfg["reference"]
    other = next(s for s in merged["source"].unique() if s != reference)
    plot(table, cfg, reference, other, out_dir / f"shift_direction_{variant}.png")
    plot_bio(bio_table, cfg, out_dir / f"shift_vs_bio_{variant}.png")


if __name__ == "__main__":
    main()
