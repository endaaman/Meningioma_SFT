"""robustness_checks.py — SFT 対 髄膜腫の割り当てとサブタイプの樹形図について、査読で求められた確認（paper1/v2、2026-12-03）。

どれも既存の埋め込みとラベルで出せる軽い計算（TITAN、最近傍重心法。新しい標本・染色・読影は使わない）。結果が主張に不利でもそのまま出す。
スコアは nc.py / stat6_case.py と同じ「距離の差」= d(学習側の髄膜腫の平均) − d(学習側の SFT の平均)（> 0 で SFT 側）。
最初に、補正なしの院内の距離の差が既存の out/stat6/cases.csv と一致することを確かめる。

(a) 倍率での層別: 院内を対物 20 倍 / 40 倍（WSI のヘッダの Magnification。out/acquisition/slide_metadata.csv）に分け、
    EBRAINS の平均で判定した SFT 対 髄膜腫の感度・特異度・AUC（5 条件）、STAT6 の記載がある髄膜腫と無い髄膜腫を見分ける AUC（補正なし）。
    逆向きは、院内の平均を 20 倍だけ / 40 倍だけの症例から作って EBRAINS を判定（補正なし）。
(b) Anaplastic とほかの髄膜腫: SFT 側に割り当てられた割合（コホート × 判定の向き × 5 条件、Wilson の区間）、
    距離の差で Anaplastic とほかの髄膜腫を見分ける AUC（評価側の患者を単位としたブートストラップ）、サブタイプ別・grade 別の SFT 側の枚数。
(c) 髄膜腫の平均の重み: 学習側の髄膜腫の平均を「サブタイプごとの平均の平均」（サブタイプを等しい重み）にしたときの
    balanced accuracy・感度・特異度と、サブタイプ別の SFT 側の枚数（両方向、5 条件）。
(d) 樹形図の感度分析: どちらかの施設で 5 枚未満の群を除いて（さらに Atypical・Anaplastic も除いて）樹形図を作り直し、
    隣り合う組（葉の並び）と、最初に互いと併合された組を数える（dendrogram.py の関数、5 条件）。全 13 群の数が既存の pairs.csv と一致することを確かめる。
(e) STAT6 の記載の調整: 記載のある髄膜腫と無い髄膜腫を距離の差で見分ける AUC を、サブタイプ / サブタイプ × 診断年の区分 /
    サブタイプ × 診断年の区分 × 倍率 で層別（stat6_within_stained.py と同じ「同じ層の中の組だけで数えた一致の割合」）。年ごとの記載の割合も出す。
(f) grade の内訳（Table 1 用）: EBRAINS は公開の注釈（annotation.csv の grade、WHO 2016）、院内は病理報告書の診断の行（病理組織診断）にある
    grade の語（「WHO grade I」「CNS WHO grade 2」など）を読んだもの。診断名から grade を推し量って埋めない。記載の無い例は「記載なし」、
    1 つの記載に違う grade が複数ある例（「grade2/3」を含む）は「複数の記載」と数える。院内の SFT（22 例）だけは、診断の行に無ければ
    所見の文（元の症例表 __archive/all_cases_updated_n1721.csv の findings。NFS、読むだけ）の grade も読む（22 例とも文を目で確かめた。
    髄膜腫の所見の文は「grade II の基準を満たさない」のような議論を含むので使わない）。既存の who_grade の列（data/patho2/stat6_status.csv、
    元は同じ症例表）は、診断の行に grade の語がある 423 例で一致するが、語の無い Anaplastic を III と埋めているので使わない。
    grade 別の SFT 側の枚数と距離の差の中央値も出す。

区間: 比率は Wilson、AUC はブートストラップ 1,000 回（seed 42。2 施設とも患者単位。院内の患者は data/patho2/patients.csv、2026-12-04 から）。

出力: output_dir/robustness_checks/{magnification.csv, magnification_reverse.csv, anaplastic.csv, by_subtype.csv, by_grade.csv,
      equal_weight.csv, equal_weight_by_subtype.csv, dendrogram_sensitivity.csv, stat6_adjusted.csv, stat6_by_year.csv, grade_counts.csv, summary.md,
      grade_counts_filled.csv, grade_filled_by_subtype.csv}
      grade_counts_filled.csv は、院内の髄膜腫で報告書に grade の記載が無い標本を診断名から補い、Atypical と Anaplastic は報告書の記載によらず
      診断名の grade にした内訳（規則は utils/grade.py。paper1/v4 以降の
      Table 1 が使う。grade_counts.csv と by_grade.csv は記載のままで、paper1/v3 以前の表が使う）。
      （症例番号は出さない）

Usage:
    uv run python robustness_checks.py
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dendrogram import adjacent_pairs, group_means, pair_stats, raw_distance, sister_pairs, ward_linkage
from lp_bootstrap import _load_patients
from nc import _load
from utils.display import CONDITION_LABELS, CONDITIONS_FIG3, ordered_subtypes
from utils.grade import GRADE_MAP, GRADE_RE, fill_grade, last_stated_grade, parse_grade
from utils.loader import load_config, paper_root

N_BOOT = 1000
SEED = 42
Z95 = 1.959963984540054
MIN_N = 5
GRADE_GROUPS = ["Atypical meningioma", "Anaplastic meningioma"]
EBRAINS_ANNOTATION = Path("/mnt/server42/AI/Datasets/EBRAINS/annotation.csv")   # 公開の注釈（読むだけ）
INHOUSE_CASE_TABLE = Path("/mnt/server42/AI/Datasets/Meningioma_SFT/__archive/all_cases_updated_n1721.csv")   # 元の症例表（読むだけ）。findings = 所見の文
YEAR_BANDS = [(2017, 2019), (2020, 2021), (2022, 2024)]
ID_RE = re.compile(r"^[Nn]?(\d{2})-\d+")
SITE = {"ebrains": "EBRAINS", "patho2": "In-house"}


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def frac(k: int, n: int) -> str:
    if not n:
        return "—"
    lo, hi = wilson(int(k), int(n))
    return f"{int(k)}/{int(n)} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def auc_ci(score: np.ndarray, y: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """AUC と、groups（患者）を単位としたブートストラップの 95% 区間。片方のクラスしか無い標本は捨てる。"""
    if len(np.unique(y)) < 2:
        return math.nan, math.nan, math.nan
    auc = float(roc_auc_score(y, score))
    idx_by = [np.flatnonzero(groups == g) for g in pd.unique(groups)]
    v = []
    for _ in range(N_BOOT):
        idx = np.concatenate([idx_by[i] for i in rng.integers(0, len(idx_by), len(idx_by))])
        if len(np.unique(y[idx])) == 2:
            v.append(roc_auc_score(y[idx], score[idx]))
    return auc, float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def margins(d: pd.DataFrame, tr: str, te: str, train_mask: np.ndarray | None = None, equal_weight: bool = False) -> pd.DataFrame:
    """tr の SFT・髄膜腫の平均で te の各スライドの距離の差を求める。train_mask で tr 側の症例を絞る。equal_weight で髄膜腫の平均をサブタイプの平均の平均に。"""
    Z = np.stack(d["embedding"].values).astype(np.float64)
    y = d["subtype"].str.contains("sft", case=False).to_numpy().astype(int)
    src = d["source"].to_numpy()
    trm = src == tr
    if train_mask is not None:
        trm = trm & train_mask
    if equal_weight:
        subs = d.loc[trm & (y == 0), "subtype"].unique()
        c_men = np.stack([Z[trm & (d["subtype"] == s).to_numpy()].mean(0) for s in subs]).mean(0)
    else:
        c_men = Z[trm & (y == 0)].mean(0)
    c_sft = Z[trm & (y == 1)].mean(0)
    tem = src == te
    dm = np.sqrt(((Z[tem] - c_men) ** 2).sum(1))
    ds = np.sqrt(((Z[tem] - c_sft) ** 2).sum(1))
    out = d.loc[tem, ["case_id", "subtype"]].reset_index(drop=True)
    out["is_sft"] = y[tem]
    out["margin"] = dm - ds
    return out


def binary_row(m: pd.DataFrame) -> dict:
    pos, neg = m[m["is_sft"] == 1]["margin"].to_numpy(), m[m["is_sft"] == 0]["margin"].to_numpy()
    tp, fn, tn, fp = int((pos > 0).sum()), int((pos <= 0).sum()), int((neg <= 0).sum()), int((neg > 0).sum())
    sens = tp / len(pos) if len(pos) else math.nan
    spec = tn / len(neg) if len(neg) else math.nan
    return {"n_sft": len(pos), "n_men": len(neg), "tp": tp, "fn": fn, "tn": tn, "fp": fp, "sensitivity": sens, "specificity": spec,
            "balanced_accuracy": (sens + spec) / 2}


def _mwu_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUC = P(pos > neg) + 0.5 P(pos = neg)（roc_auc_score と同じ値。小さな層を何度も数えるので numpy で）。"""
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def _strata(d: pd.DataFrame, by: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """層ごとの (y=1 の距離の差, y=0 の距離の差)。両方が 1 例以上ある層だけ。"""
    out = []
    for _, g in d.groupby(by):
        pos, neg = g.loc[g["y"] == 1, "margin"].to_numpy(), g.loc[g["y"] == 0, "margin"].to_numpy()
        if len(pos) and len(neg):
            out.append((pos, neg))
    return out


def _strata_by_patient(d: pd.DataFrame, by: list[str]) -> list[tuple[list[np.ndarray], list[np.ndarray]]]:
    """_strata と同じ層で、各群を患者ごとの値の配列のリストにしたもの（患者を単位に復元抽出するため）。"""
    out = []
    for _, g in d.groupby(by):
        gp, gn = g[g["y"] == 1], g[g["y"] == 0]
        if len(gp) and len(gn):
            out.append(([v.to_numpy() for _, v in gp.groupby("patient")["margin"]],
                        [v.to_numpy() for _, v in gn.groupby("patient")["margin"]]))
    return out


def _draw(clusters: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])


def _weighted(strata: list[tuple[np.ndarray, np.ndarray]]) -> float:
    num = sum(len(p) * len(n) * _mwu_auc(p, n) for p, n in strata)
    den = sum(len(p) * len(n) for p, n in strata)
    return num / den if den else math.nan


def stratified_auc(d: pd.DataFrame, by: list[str]) -> tuple[float, int, int]:
    """同じ層の中の（y=1, y=0）の組だけで数えた一致の割合（層ごとの AUC を組の数で重み付けた平均）。使った層の数と、その中の y=1 の数も返す。"""
    st = _strata(d, by)
    return _weighted(st), len(st), sum(len(p) for p, _ in st)


def stratified_ci(d: pd.DataFrame, by: list[str], rng: np.random.Generator) -> tuple[float, float]:
    """区間: 層 × 群の中で患者を復元抽出（stat6_within_stained.py と同じ考え方。使った層だけ。d に patient 列が要る）。"""
    st = _strata_by_patient(d, by)
    v = np.empty(N_BOOT)
    for b in range(N_BOOT):
        v[b] = _weighted([(_draw(p, rng), _draw(n, rng)) for p, n in st])
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def main() -> None:
    cfg = load_config()
    out_root = Path(cfg["output_dir"])
    out = out_root / "robustness_checks"
    out.mkdir(parents=True, exist_ok=True)
    ref = cfg["reference"]
    oth = next(s for s in cfg["embedding"] if s != ref)
    data = {v: _load(cfg, v) for v in CONDITIONS_FIG3}
    d0 = data["original"]

    # 既存の出力との一致（補正なし、EBRAINS の平均で判定した院内の距離の差）
    m0 = margins(d0, ref, oth)
    old = pd.read_csv(out_root / "stat6" / "cases.csv")
    old = old[(old["centroid_site"] == ref) & (old["condition"] == "original")].set_index("case_id")["margin"]
    assert np.allclose(m0.set_index("case_id")["margin"].loc[old.index], old, atol=1e-6)
    print("  point check vs out/stat6/cases.csv: ok")

    # 症例ごとの付帯情報（院内）: 倍率、診断年、STAT6 の群、grade の記載
    meta = pd.read_csv(out_root / "acquisition" / "slide_metadata.csv", dtype={"slide_id": str})
    obj = meta[meta["site"] == oth].set_index("slide_id")["objective"].round().astype(int)
    cases = pd.read_excel(paper_root(cfg) / "patho2_cases.xlsx", dtype={"case_id": str}).set_index("case_id")
    year = pd.to_datetime(cases["診断年月日"]).dt.year
    fallback = pd.Series({c: 2000 + int(ID_RE.match(c).group(1)) for c in cases.index if ID_RE.match(c)})
    year = year.fillna(fallback).astype(int)   # 診断年月日の無い 2 例は症例番号の年
    grp = pd.read_csv(out_root / "stat6" / "cases.csv")
    grp = grp[(grp["centroid_site"] == ref) & (grp["condition"] == "original")].set_index("case_id")["group_text"]
    grade_in = cases["病理組織診断"].map(parse_grade)
    findings = pd.read_csv(INHOUSE_CASE_TABLE, dtype=str).drop_duplicates("case_id").set_index("case_id")["findings"]
    sft_ids = cases.index[cases["subtype"].str.contains("sft", case=False)]
    n_dx = int((grade_in.loc[sft_ids] != "not recorded").sum())
    for c in sft_ids:   # 院内の SFT だけ: 診断の行に無ければ所見の文
        if grade_in.loc[c] == "not recorded":
            grade_in.loc[c] = parse_grade(findings.get(c, ""))
    print(f"  in-house SFT grade: {n_dx} from the diagnosis line, {int((grade_in.loc[sft_ids] != 'not recorded').sum()) - n_dx} more from the findings text")
    # 診断名から補った grade（院内の髄膜腫だけ。規則は utils/grade.py。SFT は記載の値のまま）。Table 1（paper1/v4 以降）が使う
    sub_in = d0[d0["source"] == oth].set_index("case_id")["subtype"]
    grade_in_filled = grade_in.copy()
    for c in sub_in.index.difference(sft_ids):
        grade_in_filled.loc[c] = fill_grade(cases.loc[c, "病理組織診断"], sub_in.loc[c])
    for c in sft_ids.intersection(sub_in.index):   # SFT: 候補が複数書かれ、追加報告で 1 つに定まっている標本は、最後に書かれた grade
        if grade_in.loc[c] == "multiple":
            grade_in_filled.loc[c] = last_stated_grade(findings.get(c, "")) or "multiple"
    ann = pd.read_csv(EBRAINS_ANNOTATION)
    ann["case_id"] = ann["uuid"].str[:8]
    grade_eb = ann.set_index("case_id")["grade"].map(lambda g: str(GRADE_MAP.get(str(g), "not recorded")))

    def info(m: pd.DataFrame, site: str) -> pd.DataFrame:
        m = m.copy()
        if site == oth:
            m["objective"] = m["case_id"].map(obj)
            m["year"] = m["case_id"].map(year)
            m["group"] = m["case_id"].map(grp)
            m["grade"] = m["case_id"].map(grade_in)
        else:
            m["grade"] = m["case_id"].map(grade_eb)
        m["patient"] = _load_patients(cfg, site, m["case_id"]).to_numpy()
        return m

    assert info(m0, oth)[["objective", "year", "group", "grade"]].notna().all().all()

    # ── (a) 倍率での層別 ────────────────────────────────────────────────────────────────────────────
    rows = []
    for cond in CONDITIONS_FIG3:
        m = info(margins(data[cond], ref, oth), oth)
        for mag, g in [("all", m)] + [(f"{k}x", g) for k, g in m.groupby("objective")]:
            rng = np.random.default_rng(SEED)
            auc, lo, hi = auc_ci(g["margin"].to_numpy(), g["is_sft"].to_numpy(), g["patient"].to_numpy(), rng)
            men = g[g["is_sft"] == 0].assign(y=lambda x: (x["group"] == "Men_STAT6tested").astype(int))
            rng = np.random.default_rng(SEED)
            a2, lo2, hi2 = auc_ci(men["margin"].to_numpy(), men["y"].to_numpy(), men["patient"].to_numpy(), rng)
            rows.append({"condition": cond, "objective": mag, **binary_row(g), "auc": auc, "auc_lo": lo, "auc_hi": hi,
                         "n_men_stat6_recorded": int(men["y"].sum()), "n_men_not_recorded": int((men["y"] == 0).sum()),
                         "auc_recorded_vs_not": a2, "auc_recorded_vs_not_lo": lo2, "auc_recorded_vs_not_hi": hi2})
    A = pd.DataFrame(rows)
    A.to_csv(out / "magnification.csv", index=False)
    rows = []
    mag_oth = d0["case_id"].map(obj)
    for mag in ["all", 20, 40]:
        mask = None if mag == "all" else ((d0["source"] == oth) & (mag_oth == mag)).to_numpy()
        m = info(margins(d0, oth, ref, train_mask=mask), ref)
        n_tr = d0[(d0["source"] == oth) if mask is None else mask]
        rng = np.random.default_rng(SEED)
        auc, lo, hi = auc_ci(m["margin"].to_numpy(), m["is_sft"].to_numpy(), m["patient"].to_numpy(), rng)
        an = m[m["subtype"] == "Anaplastic meningioma"]
        rows.append({"condition": "original", "train_objective": mag if mag == "all" else f"{mag}x",
                     "n_train_sft": int(n_tr["subtype"].str.contains("sft", case=False).sum()),
                     "n_train_men": int((~n_tr["subtype"].str.contains("sft", case=False)).sum()), **binary_row(m),
                     "auc": auc, "auc_lo": lo, "auc_hi": hi, "anaplastic_sft_side": int((an["margin"] > 0).sum()), "n_anaplastic": len(an)})
    AR = pd.DataFrame(rows)
    AR.to_csv(out / "magnification_reverse.csv", index=False)

    # ── (b) Anaplastic とほかの髄膜腫、サブタイプ別・grade 別 ─────────────────────────────────────────
    rows, sub_rows, grade_rows = [], [], []
    for tr, te in ((ref, oth), (oth, ref)):
        for cond in CONDITIONS_FIG3:
            m = info(margins(data[cond], tr, te), te)
            men = m[m["is_sft"] == 0].assign(y=lambda x: (x["subtype"] == "Anaplastic meningioma").astype(int))
            rng = np.random.default_rng(SEED)
            auc, lo, hi = auc_ci(men["margin"].to_numpy(), men["y"].to_numpy(), men["patient"].to_numpy(), rng)
            an, ot = men[men["y"] == 1], men[men["y"] == 0]
            rows.append({"train": tr, "test": te, "condition": cond, "n_anaplastic": len(an), "anaplastic_sft_side": int((an["margin"] > 0).sum()),
                         "n_other": len(ot), "other_sft_side": int((ot["margin"] > 0).sum()), "auc_anaplastic_vs_other": auc, "auc_lo": lo, "auc_hi": hi,
                         "median_margin_anaplastic": an["margin"].median(), "median_margin_other": ot["margin"].median()})
            if cond == "original":
                for s in ordered_subtypes(set(men["subtype"]), cfg):
                    g = men[men["subtype"] == s]
                    sub_rows.append({"train": tr, "test": te, "subtype": s, "n": len(g), "n_sft_side": int((g["margin"] > 0).sum()),
                                     "median_margin": g["margin"].median()})
                for (is_sft, gr), g in m.groupby(["is_sft", "grade"]):
                    grade_rows.append({"train": tr, "test": te, "diagnosis": "SFT" if is_sft else "Meningioma", "grade": gr, "n": len(g),
                                       "n_sft_side": int((g["margin"] > 0).sum()), "median_margin": g["margin"].median()})
    B = pd.DataFrame(rows)
    B.to_csv(out / "anaplastic.csv", index=False)
    BS = pd.DataFrame(sub_rows)
    BS.to_csv(out / "by_subtype.csv", index=False)
    BG = pd.DataFrame(grade_rows)
    BG.to_csv(out / "by_grade.csv", index=False)
    # 既存の数え（out/misassigned_cases/false_sft_by_subtype.csv、補正なし）との一致
    oldc = pd.read_csv(out_root / "misassigned_cases" / "false_sft_by_subtype.csv")
    oldc = oldc[oldc["condition"] == "original"].set_index(["evaluated_site", "subtype"])["n_sft_side"]
    for r in BS.itertuples():
        assert oldc.loc[(r.test, r.subtype)] == r.n_sft_side, r
    print("  point check vs out/misassigned_cases/false_sft_by_subtype.csv: ok")

    # ── (c) 髄膜腫の平均をサブタイプで等しい重みに ────────────────────────────────────────────────────
    rows, sub_rows = [], []
    for tr, te in ((ref, oth), (oth, ref)):
        for cond in CONDITIONS_FIG3:
            for ew in (False, True):
                m = info(margins(data[cond], tr, te, equal_weight=ew), te)
                rng = np.random.default_rng(SEED)
                auc, lo, hi = auc_ci(m["margin"].to_numpy(), m["is_sft"].to_numpy(), m["patient"].to_numpy(), rng)
                rows.append({"train": tr, "test": te, "condition": cond, "meningioma_mean": "equal weight per subtype" if ew else "all slides",
                             **binary_row(m), "auc": auc, "auc_lo": lo, "auc_hi": hi})
                if cond == "original":
                    men = m[m["is_sft"] == 0]
                    for s in ordered_subtypes(set(men["subtype"]), cfg):
                        g = men[men["subtype"] == s]
                        sub_rows.append({"train": tr, "test": te, "meningioma_mean": "equal weight per subtype" if ew else "all slides",
                                         "subtype": s, "n": len(g), "n_sft_side": int((g["margin"] > 0).sum())})
    C = pd.DataFrame(rows)
    C.to_csv(out / "equal_weight.csv", index=False)
    CS = pd.DataFrame(sub_rows)
    CS.to_csv(out / "equal_weight_by_subtype.csv", index=False)

    # ── (d) 樹形図の感度分析 ────────────────────────────────────────────────────────────────────────
    oldp = pd.read_csv(out_root / "dendrogram" / "pairs.csv").set_index("variant")
    rows = []
    for cond in CONDITIONS_FIG3:
        d = data[cond]
        n = d.groupby(["subtype", "source"]).size().unstack(fill_value=0)
        both = n[(n > 0).all(axis=1)]
        small = sorted(both[(both < MIN_N).any(axis=1)].index)
        sets = [("all groups in both cohorts", [])]
        sets.append((f"excluding groups with < {MIN_N} slides in either cohort", small))
        sets.append((f"excluding groups with < {MIN_N} slides and Atypical / Anaplastic", small + GRADE_GROUPS))
        sets.append(("excluding Atypical / Anaplastic", list(GRADE_GROUPS)))
        for name, drop in sets:
            groups = group_means(d[~d["subtype"].isin(drop)], cfg)
            D = raw_distance(groups)
            Z = ward_linkage(D)
            st = pair_stats(D, Z, groups)
            subs = groups["subtype"].values
            adj_men = sum(1 for a, _ in adjacent_pairs(Z, groups) if "sft" not in subs[a].lower())
            sis_men = sum(1 for a, _ in sister_pairs(Z, groups) if "sft" not in subs[a].lower())
            rows.append({"condition": cond, "set": name, "dropped": "; ".join(drop), "n_groups": st["n_subtypes"],
                         "n_meningioma_groups": st["n_subtypes"] - 1, "adjacent_pairs": st["adjacent_pairs"], "sister_pairs": st["sister_pairs"],
                         "adjacent_pairs_meningioma": adj_men, "sister_pairs_meningioma": sis_men})
            if not drop:
                assert st["adjacent_pairs"] == oldp.loc[cond, "adjacent_pairs"] and st["sister_pairs"] == oldp.loc[cond, "sister_pairs"], cond
    Dn = pd.DataFrame(rows)
    Dn.to_csv(out / "dendrogram_sensitivity.csv", index=False)
    print("  point check vs out/dendrogram/pairs.csv: ok")

    # ── (e) STAT6 の記載の解析の調整 ────────────────────────────────────────────────────────────────
    band = lambda y: next(f"{a}–{b}" for a, b in YEAR_BANDS if a <= y <= b)   # noqa: E731
    rows = []
    for cond in CONDITIONS_FIG3:
        m = info(margins(data[cond], ref, oth), oth)
        men = m[m["is_sft"] == 0].copy()
        men["y"] = (men["group"] == "Men_STAT6tested").astype(int)
        men["band"] = men["year"].map(band)
        rng = np.random.default_rng(SEED)
        auc, lo, hi = auc_ci(men["margin"].to_numpy(), men["y"].to_numpy(), men["patient"].to_numpy(), rng)
        rows.append({"condition": cond, "stratified_by": "none", "auc": auc, "auc_lo": lo, "auc_hi": hi, "n_strata_used": 1,
                     "n_recorded_used": int(men["y"].sum())})
        for name, by in (("subtype", ["subtype"]), ("year band", ["band"]), ("objective", ["objective"]),
                         ("subtype × year band", ["subtype", "band"]), ("subtype × year band × objective", ["subtype", "band", "objective"])):
            a, k, npos = stratified_auc(men, by)
            lo, hi = stratified_ci(men, by, np.random.default_rng(SEED))
            rows.append({"condition": cond, "stratified_by": name, "auc": a, "auc_lo": lo, "auc_hi": hi, "n_strata_used": k, "n_recorded_used": npos})
        if cond == "original":
            Y = men.groupby("year").agg(n=("y", "size"), n_recorded=("y", "sum")).reset_index()
            Y["fraction"] = Y["n_recorded"] / Y["n"]
            Y.to_csv(out / "stat6_by_year.csv", index=False)
            YB = men.groupby("band").agg(n=("y", "size"), n_recorded=("y", "sum")).reset_index()
            MG = men.groupby("objective").agg(n=("y", "size"), n_recorded=("y", "sum")).reset_index()
    E = pd.DataFrame(rows)
    E.to_csv(out / "stat6_adjusted.csv", index=False)

    # ── (f) grade の内訳 ────────────────────────────────────────────────────────────────────────────
    rows = []
    for site, g_series in ((ref, grade_eb), (oth, grade_in)):
        d = d0[d0["source"] == site]
        gg = d["case_id"].map(g_series)
        dx = np.where(d["subtype"].str.contains("sft", case=False), "SFT", "Meningioma")
        for (dxn, gr), n in pd.Series(1, index=pd.MultiIndex.from_arrays([dx, gg])).groupby(level=[0, 1]).sum().items():
            rows.append({"site": site, "diagnosis": dxn, "grade": gr, "n": int(n)})
    G = pd.DataFrame(rows)
    G.to_csv(out / "grade_counts.csv", index=False)
    # 診断名から補った grade の内訳（院内の髄膜腫だけが grade_counts.csv と違う）と、補う前後の対応（院内。症例番号は出さない）
    rows, cross = [], []
    for site, g_series in ((ref, grade_eb), (oth, grade_in_filled)):
        d = d0[d0["source"] == site]
        gg = d["case_id"].map(g_series)
        dx = np.where(d["subtype"].str.contains("sft", case=False), "SFT", "Meningioma")
        for (dxn, gr), n in pd.Series(1, index=pd.MultiIndex.from_arrays([dx, gg])).groupby(level=[0, 1]).sum().items():
            rows.append({"site": site, "diagnosis": dxn, "grade": gr, "n": int(n)})
    GF = pd.DataFrame(rows)
    assert (GF.groupby("site")["n"].sum() == G.groupby("site")["n"].sum()).all()
    assert GF[GF["site"] == ref].reset_index(drop=True).equals(G[G["site"] == ref].reset_index(drop=True))
    assert GF[(GF["site"] == oth) & (GF["diagnosis"] == "SFT")]["n"].sum() == G[(G["site"] == oth) & (G["diagnosis"] == "SFT")]["n"].sum()
    GF.to_csv(out / "grade_counts_filled.csv", index=False)
    d = d0[d0["source"] == oth]
    X = pd.DataFrame({"subtype": d["subtype"].to_numpy(), "grade_recorded": d["case_id"].map(grade_in).to_numpy(),
                      "grade": d["case_id"].map(grade_in_filled).to_numpy()})
    X.groupby(["subtype", "grade_recorded", "grade"]).size().rename("n").reset_index().to_csv(out / "grade_filled_by_subtype.csv", index=False)
    # 記載の語の年ごとの内訳（院内。第 5 版の表記「CNS WHO grade」がいつから使われているか）
    t = cases["病理組織診断"].fillna("").astype(str)
    usage = pd.DataFrame({"year": year, "cns_who": t.str.contains("CNS WHO|WHO CNS"), "any_grade": t.map(lambda s: bool(GRADE_RE.search(s)))})
    U = usage.groupby("year").agg(n=("cns_who", "size"), n_grade_recorded=("any_grade", "sum"), n_cns_who=("cns_who", "sum")).reset_index()
    U.to_csv(out / "grade_wording_by_year.csv", index=False)

    write_md(out, A, AR, B, BS, BG, C, CS, Dn, E, Y, YB, MG, G, U, ref, oth)
    print(f"saved: {out}")


def write_md(out, A, AR, B, BS, BG, C, CS, Dn, E, Y, YB, MG, G, U, ref, oth) -> None:
    lab = CONDITION_LABELS
    L = ["# 査読で求められた確認（robustness_checks.py）", "",
         "距離の差 = d(学習側の髄膜腫の平均) − d(学習側の SFT の平均)、> 0 で SFT 側。比率は Wilson の 95% 区間、AUC の区間はブートストラップ 1,000 回"
         "（seed 42、2 施設とも患者単位）。", "",
         "## (a) 倍率での層別（EBRAINS の平均で院内を判定）", "",
         "| 条件 | 対物 | SFT | 髄膜腫 | 感度 | 特異度 | AUC [95%] | STAT6 記載あり / なし（髄膜腫） | 記載あり 対 なしの AUC [95%] |", "|---|---|---|---|---|---|---|---|---|"]
    for r in A.itertuples():
        L.append(f"| {lab[r.condition]} | {r.objective} | {r.n_sft} | {r.n_men} | {frac(r.tp, r.n_sft)} | {frac(r.tn, r.n_men)} | "
                 f"{r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}] | {r.n_men_stat6_recorded} / {r.n_men_not_recorded} | "
                 f"{r.auc_recorded_vs_not:.3f} [{r.auc_recorded_vs_not_lo:.3f}, {r.auc_recorded_vs_not_hi:.3f}] |")
    L += ["", "逆向き（院内の平均を、その倍率の症例だけで作って EBRAINS を判定。補正なし）:", "",
          "| 院内の平均に使った症例 | SFT / 髄膜腫（学習側） | 感度 | 特異度 | balanced accuracy | AUC [95%] | SFT 側の Anaplastic |", "|---|---|---|---|---|---|---|"]
    for r in AR.itertuples():
        L.append(f"| {r.train_objective} | {r.n_train_sft} / {r.n_train_men} | {frac(r.tp, r.n_sft)} | {frac(r.tn, r.n_men)} | {r.balanced_accuracy:.3f} | "
                 f"{r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}] | {r.anaplastic_sft_side}/{r.n_anaplastic} |")
    L += ["", "## (b) Anaplastic とほかの髄膜腫", "",
          "| 学習 → 評価 | 条件 | Anaplastic の SFT 側 | ほかの髄膜腫の SFT 側 | Anaplastic 対 ほかの AUC [95%] | 距離の差の中央値（Anaplastic / ほか） |", "|---|---|---|---|---|---|"]
    for r in B.itertuples():
        L.append(f"| {SITE[r.train]} → {SITE[r.test]} | {lab[r.condition]} | {frac(r.anaplastic_sft_side, r.n_anaplastic)} | {frac(r.other_sft_side, r.n_other)} | "
                 f"{r.auc_anaplastic_vs_other:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}] | {r.median_margin_anaplastic:.2f} / {r.median_margin_other:.2f} |")
    L += ["", "サブタイプ別（補正なし）:", "", "| 学習 → 評価 | サブタイプ | SFT 側 | 距離の差の中央値 |", "|---|---|---|---|"]
    for r in BS.itertuples():
        L.append(f"| {SITE[r.train]} → {SITE[r.test]} | {r.subtype} | {frac(r.n_sft_side, r.n)} | {r.median_margin:.2f} |")
    L += ["", "grade 別（補正なし。EBRAINS は公開の注釈の grade、院内は病理組織診断の記載にある grade）:", "",
          "| 学習 → 評価 | 診断 | grade | SFT 側 | 距離の差の中央値 |", "|---|---|---|---|---|"]
    for r in BG.itertuples():
        L.append(f"| {SITE[r.train]} → {SITE[r.test]} | {r.diagnosis} | {r.grade} | {r.n_sft_side}/{r.n} | {r.median_margin:.2f} |")
    L += ["", "## (c) 髄膜腫の平均をサブタイプで等しい重みにした場合", "",
          "| 学習 → 評価 | 条件 | 髄膜腫の平均 | 感度 | 特異度 | balanced accuracy | AUC [95%] |", "|---|---|---|---|---|---|---|"]
    for r in C.itertuples():
        L.append(f"| {SITE[r.train]} → {SITE[r.test]} | {lab[r.condition]} | {r.meningioma_mean} | {frac(r.tp, r.n_sft)} | {frac(r.tn, r.n_men)} | "
                 f"{r.balanced_accuracy:.3f} | {r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}] |")
    L += ["", "サブタイプ別の SFT 側の枚数（補正なし。全スライドの平均 → サブタイプで等しい重み）:", "", "| 学習 → 評価 | サブタイプ | n | 全スライドの平均 | 等しい重み |", "|---|---|---|---|---|"]
    P = CS.pivot_table(index=["train", "test", "subtype", "n"], columns="meningioma_mean", values="n_sft_side", sort=False).reset_index()
    for r in P.itertuples():
        L.append(f"| {SITE[r.train]} → {SITE[r.test]} | {r.subtype} | {r.n} | {int(r[5])} | {int(r[6])} |")
    L += ["", "## (d) 樹形図の感度分析（Ward 法、施設 × 群の平均のユークリッド距離）", "",
          "| 条件 | 群の集合 | 除いた群 | 髄膜腫の群 | 隣り合う組（髄膜腫） | 最初に互いと併合された組（髄膜腫） | SFT を含む群の数 | 隣り合う組（全体） |", "|---|---|---|---|---|---|---|---|"]
    for r in Dn.itertuples():
        L.append(f"| {lab[r.condition]} | {r.set} | {r.dropped or '—'} | {r.n_meningioma_groups} | {r.adjacent_pairs_meningioma} | {r.sister_pairs_meningioma} | "
                 f"{r.n_groups} | {r.adjacent_pairs} |")
    L += ["", "## (e) STAT6 の記載がある髄膜腫 対 無い髄膜腫（距離の差で見分ける AUC。記載ありを陽性）", "",
          "| 条件 | 層別 | AUC [95%] | 使った層の数 | その中の記載あり |", "|---|---|---|---|---|"]
    for r in E.itertuples():
        L.append(f"| {lab[r.condition]} | {r.stratified_by} | {r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}] | {r.n_strata_used} | {r.n_recorded_used} |")
    L += ["", f"記載のある割合（院内の髄膜腫 {int(Y['n'].sum())} 枚、診断年ごと）: " + "、".join(f"{int(r.year)} 年 {int(r.n_recorded)}/{int(r.n)}" for r in Y.itertuples()),
          "", "年の区分ごと: " + "、".join(f"{r.band} {int(r.n_recorded)}/{int(r.n)}" for r in YB.itertuples()),
          "", "倍率ごと: " + "、".join(f"{int(r.objective)} 倍 {int(r.n_recorded)}/{int(r.n)}" for r in MG.itertuples()),
          "", "## (f) grade の内訳（記録にある分だけ）", "", "| 施設 | 診断 | grade | n |", "|---|---|---|---|"]
    for r in G.itertuples():
        L.append(f"| {SITE[r.site]} | {r.diagnosis} | {r.grade} | {r.n} |")
    L += ["", "院内の病理組織診断の記載に grade の語がある数と、そのうち「CNS WHO」の表記の数（診断年ごと）: "
          + "、".join(f"{int(r.year)} 年 {int(r.n_grade_recorded)}/{int(r.n)}（CNS WHO {int(r.n_cns_who)}）" for r in U.itertuples())]
    (out / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
