"""figs — 論文の図表を out/ の解析結果から組み立てる（重い計算はしない）。

スクリプト名は内容名（番号を持たない）。図表番号は下の MAIN / TABLES / SUPP / SUPP_TABLES の順序だけで決まり、
並べ替えはこの定義を変えるだけで済む。出力ファイル名は原稿で参照しやすいよう番号付き
（例 fig/fig3_umap_harmonization.png）。

    uv run python -m figs.umap_harmonization
    uv run python -m figs.all        # fig/・tables/ の自分の出力を掃除してから全部作る

入力は解析スクリプトが out/ に書いた CSV / npz、出力は paper.dir/{paper.version}/{fig,tables}/。

図表の並びは置き場 × 版ごとの登録表（REGISTRY）で持ち、config の paper.dir と paper.version から作るキー "{dir}/{version}" で選ぶ
（2026-12-03 に原稿の置き場を分け直した。ken 決定）:
    paper1/v2   1 本目（髄膜腫と SFT）。既定。並びは P1_V2_*（v1 の並びに misassigned_cases・stat6_separation・robustness_checks の表を足し、
                tissue・umap_harmonization・除外した 1 患者を Supplementary へ移したもの。2026-12-03）
    paper1/v1   1 本目の初版（比較のため残す）。並びは P1_V1_*（2026-12-03 に病理学的な発見を前にする並びに変えた。v3 の定数は共有しない）
    paper0/v3   2026-12-03 までの v3（凍結）。V3_*
    paper0/v4   同じく v4（腫瘍をまたぐ版、2 本目の出発点）。V4_*（paper0/v4/figures.md の先頭の仕様）
paper0 は凍結なので、paper0 のキーで figs.all を回して上書きしない（登録が引けることだけを保つ）。
"""

from pathlib import Path as _Path

from utils.loader import load_config as _load_config

# ── paper0/v3（髄膜腫 + SFT、凍結。paper.dir: paper0、paper.version: v3 のときに使う）──────────────────────────
# 本文の図（順 = Fig 番号）。design は手描き（スクリプトが無いものは all で飛ばす）
V3_MAIN = [
    "design",               # Fig 1 研究デザイン（手描き）
    "tissue",               # Fig 2 組織パッチ（patho2 / patho2→GAN / EBRAINS × サブタイプ）と色の定量
    "umap_harmonization",   # Fig 3 UMAP と指標（補正なし / GAN / ComBat / centroid の 4 条件）
    "shift_geometry",       # Fig 4 施設差の幾何
    "subtype_structure",    # Fig 5 サブタイプ構造（樹形図 補正なし / GAN / ComBat / centroid の 4 段、euc_mean）
    "classification",       # Fig 6 施設間の分類性能（4 条件）
    "pathology_checks",     # Fig 7 病理医の判断との対応: held-out 症例（旧 Fig S5、umap_held_out.py の描画）＋ STAT6 を染めた patho2 症例の UMAP 上の位置と距離差（stat6_case.py）
]
# 表（順 = Table 番号）
V3_TABLES = [
    "cohort",               # Table 1 データセット
]
# Supplementary（順 = Fig S 番号）
V3_SUPP = [
    "subtype_distance_heatmap",       # サブタイプ間距離のヒートマップ 4 枚（補正なし / GAN / ComBat / centroid、euc_mean、固定順）
    "sft_distance",                   # SFT からの距離（euc_mean、施設内。旧 Fig 6c）
    "site_axis_stain",                # 施設軸と染色の関係: 施設シフト方向への射影 s vs H / E（十分位の bin 平均）、画像レベル補正後に残る施設差の u 方向 / 直交分解、平均色で説明される割合（stain_response.py）
    "histotype",                      # 組織型（主要 5 クラス）の施設間分類の混同行列（2 方向 × 5 条件、Macenko を含む）
    "shift_sample_size",              # 平行移動のシフト推定に要る例数（無作為 / 単一組織型 × n。shift_estimation.py）
]
# Supplementary の表（順 = Table S 番号）
V3_SUPP_TABLES = [
    "meanpool_comparison",            # 補正法の比較（平均プーリング、5 条件。meanpool.py）
    "knn_performance",                # 施設間の分類性能（スライド単位の k 近傍法、k = 1 / 5 / 15、5 条件。Table S1 の平均に依らない対照。knn.py）
    "method_comparison",              # 補正法の比較（全指標、Macenko・相似変換を含む 6 条件。相似変換はここだけ）
    "performance",                    # 施設間の分類性能（SFT vs 髄膜腫、5 条件、旧 Table 2。主な数値は Results 本文と Fig 5b）
    "histotype_performance",          # 組織型分類の balanced accuracy・macro F1（95% CI、5 条件）
    "stat6_groups",                   # STAT6 の状態の群 × 条件: SFT 割り当て n/N と距離差の中央値 [IQR]（EBRAINS 重心。stat6_case.py）
]
# 登録を外したもの（スクリプトは残す、figs.all では作らないが、番号付きの古い出力は all の掃除で消す）
V3_UNREGISTERED = [
    "meanpool_geometry",              # 施設差の幾何: 平均プーリング vs TITAN。数値は Results 本文に書く（ken 決定 2026-10-20）
    "umap_held_out",                  # 旧 Fig S5。Fig 7a–b として pathology_checks に取り込んだ（ken 決定 2026-10-24）。描画コードはそのまま使う
]


# ── paper0/v4（腫瘍の種類をまたぐ版、paper0/v4/figures.md の先頭「v4 の図表の仕様」、2026-11-24。2 本目の出発点）──────
V4_MAIN = [
    "design",                  # Fig 1 研究の設計（手描き）
    "meningioma_scaffold",     # Fig 2 髄膜腫で足場（パッチ / UMAP / 補正法の比較 / 樹形図。髄膜腫だけ、12 組）
    "tumour_shift_arrows",     # Fig 3 12 群の施設のずれは同じ 1 本（矢印 / 群ごとの cos。基準は髄膜腫だけのずれ）
    "transfer_structure",      # Fig 4 構造が移る（主役）: 樹形図（髄膜腫 12 組・グリオーマ 3 組）/ 推定元ごとの組の数 / 鑑別の腫瘍
    "borrowed_scaling",        # Fig 5 倍率を含む補正を借りると何が動くか（観察として。優劣を言わない、ken 2026-11-24）
    "encoder_panels",          # Fig 6 エンコーダで共通なこと、違うこと
    "diagnosis_retrieval",     # Fig 7 出口: 参照コホートへの診断名の検索（グリオーマ・リンパ腫・転移・SFT ＋ グリオーマ 3 群の内訳）
]
V4_TABLES = [
    "cohort_tumours",          # Table 1 コホート（腫瘍 × 施設の枚数と患者数）
]
V4_SUPP = [
    "shift_mismatch",          # Fig 3c を移した: 腫瘍を食い違わせた対照（5 × 5、髄膜腫だけのずれとの cos）
    "combat_recentred",        # Fig 5 の対照: 借りた ComBat の中心を当て先で取り直す
    "estimation_sample_size",  # ずれの推定に要る枚数（髄膜腫の院内 n 枚 → グリオーマ / 6 群の自身の n 枚 対 借りる）
]
V4_SUPP_TABLES = [
    "meningioma_subtype_counts",   # 髄膜腫のサブタイプ別の枚数と患者数（Table 1 から分けた）
    "meningioma_methods",          # 髄膜腫の補正法の比較（全指標）
    "sft_cross_site",              # SFT 対 髄膜腫の施設間分類（最近傍重心法、4 条件）
    "scale_origin_table",          # 倍率を掛ける中心の全数値（当て先 × 推定元 × 5 変種）
    "ebrains_composition",         # EBRAINS 側の構成を変えた感度
    "uncertainty_checks",          # 主要な指標の区間（患者単位のブートストラップ）、当てはめと評価の分離、SFT と同じ枚数での確認
    "acquisition_conditions",      # 撮像と標本の条件（WSI のヘッダと h5 の属性から、型番は記録のまま）
]
# Supplementary Data（表にしない CSV。番号は Supplementary Data n）
V4_SUPP_DATA = [
    "transfer_corrections_all",    # 借りた補正の全数値（当て先 × 推定元 × 3 法 ＋ 中心を取り直した ComBat）
]
V4_UNREGISTERED: list[str] = []

# ── paper1/v1（1 本目: 髄膜腫と SFT、2026-12-03〜）──────────────────────────────────────────────────────────────
# paper0/v3 と同じ内容で始める（2026-12-03）。これから main 側で並びを変えるので、V3_* を共有せず別のリストにしておく
P1_V1_MAIN = [
    # 2026-12-03 に並べ替え: 病理学的な発見（鑑別 → 病理医の判断 → サブタイプ）を前に、施設差と補正を後ろに。
    # Brain Tumor Pathology の枠（図表は合わせて 6 点）に合わせ、本文の図は 5 枚 ＋ Table 1。研究デザイン（手描き、未作成）は本文に入れない。
    "classification",       # Fig 1 施設間の分類性能（SFT vs 髄膜腫、4 条件）
    "pathology_checks",     # Fig 2 病理医の判断との対応（除外した 1 患者 ＋ STAT6）
    "subtype_structure",    # Fig 3 サブタイプ構造（樹形図 4 段）
    "tissue",               # Fig 4 組織パッチと色の定量
    "umap_harmonization",   # Fig 5 UMAP と指標（補正の比較）
]
P1_V1_TABLES = [
    "cohort",               # Table 1 データセット
]
# Supplementary（順 = 本文で最初に引く順）
P1_V1_SUPP = [
    "subtype_distance_heatmap",       # Fig S1 サブタイプ間距離のヒートマップ 4 枚
    "sft_distance",                   # Fig S2 SFT からの距離
    "shift_geometry",                 # Fig S3 施設のずれの向きと長さ（paper0/v3 では本文 Fig 4）
    "histotype",                      # Fig S4 組織型（主要 5 クラス）の施設間分類の混同行列
    "shift_sample_size",              # Fig S5 平行移動のずれの推定に要る例数
    "site_axis_stain",                # Fig S6 施設のずれと染色の関係
]
P1_V1_SUPP_TABLES = [
    "performance",                    # Table S1 施設間の分類性能（SFT vs 髄膜腫、5 条件）
    "knn_performance",                # Table S2 施設間の分類性能（スライド単位の k 近傍法）
    "stat6_groups",                   # Table S3 STAT6 の状態の群 × 条件
    "method_comparison",              # Table S4 補正法の比較（全指標、6 条件）
    "histotype_performance",          # Table S5 組織型分類の balanced accuracy・macro F1
    "meanpool_comparison",            # Table S6 補正法の比較（平均プーリング）
]
P1_V1_UNREGISTERED = [
    "meanpool_geometry",
    "umap_held_out",
]

# ── paper1/v2（筋は v1 のまま、2026-12-03）──────────────────────────────────────────────────────────────────────────
# 2026-12-03（ken の OK）: 誤判定例の組織像を本文の図に入れ、組織像と色（tissue）と補正の比較（umap_harmonization）を Supplementary へ移した。
# 本文の図表は 5 点（Table 1 ＋ Fig 1〜4）。Brain Tumor Pathology の枠（6,400 語、図表 1 点 ≒ 400 語）に合わせるため。
# 同日（模擬査読の指摘のうち既存データで答えられるものを入れた版）: 除外した EBRAINS の 1 患者のパネルを Supplementary の図（excluded_patient）に分け、
# 本文の図は STAT6 のパネルだけ（stat6_positions = pathology_checks の c–e）。Table 1 は grade の内訳つき（cohort_grades）。
# robustness_checks.py の確認を Supplementary の表 3 つ（assignment_checks、sft_side_meningiomas、dendrogram_sensitivity）に。番号は本文で最初に引く順。
P1_V2_MAIN = [
    "classification",       # Fig 1 施設間の分類性能（SFT vs 髄膜腫、4 条件）
    "misassigned_cases",    # Fig 2 診断と反対側に割り当てられた院内の症例の組織像（misassigned_cases.py。v2 で追加）
    "stat6_positions",      # Fig 3 STAT6 の記載と埋め込みの上の位置（pathology_checks の STAT6 のパネルだけ ＋ Fig 2 の症例の印）
    "subtype_structure",    # Fig 4 サブタイプ構造（樹形図 4 段）
]
P1_V2_TABLES = [
    "cohort_grades",        # Table 1 データセット（grade の内訳つき）
]
# Supplementary（順 = 本文で最初に引く順）
P1_V2_SUPP = [
    "subtype_distance_heatmap",       # Fig S1 サブタイプ間距離のヒートマップ 4 枚
    "sft_distance",                   # Fig S2 SFT からの距離
    "excluded_patient",               # Fig S3 除外した EBRAINS の 1 患者の 3 枚の UMAP 上の位置（v1 では本文 Fig 2 の a–b）
    "tissue",                         # Fig S4 組織パッチと色の定量（v1 では本文 Fig 4）
    "umap_harmonization",             # Fig S5 UMAP と指標（補正の比較。v1 では本文 Fig 5）
    "shift_geometry",                 # Fig S6 施設のずれの向きと長さ
    "histotype",                      # Fig S7 組織型（主要 5 クラス）の施設間分類の混同行列
    "shift_sample_size",              # Fig S8 平行移動のずれの推定に要る例数
    "site_axis_stain",                # Fig S9 施設のずれと染色の関係
]
P1_V2_SUPP_TABLES = [
    "performance",                    # Table S1 施設間の分類性能（SFT vs 髄膜腫、5 条件）
    "knn_performance",                # Table S2 施設間の分類性能（スライド単位の k 近傍法）
    "assignment_checks",              # Table S3 割り当ての確認（倍率での層別、髄膜腫の平均の重み、STAT6 の記載の解析の層別）
    "stat6_separation",               # Table S4 STAT6 の記載がある症例の中での SFT 対 髄膜腫（AUC・感度・特異度・PPV・NPV）
    "sft_side_meningiomas",           # Table S5 SFT 側に割り当てられた髄膜腫の内訳（サブタイプ別、grade 別、Anaplastic 対 ほか）
    "stat6_groups",                   # Table S6 STAT6 の状態の群 × 条件
    "dendrogram_sensitivity",         # Table S7 樹形図の感度分析（例数の少ない群・grade を規定する群を除く）
    "method_comparison",              # Table S8 補正法の比較（全指標、6 条件）
    "histotype_performance",          # Table S9 組織型分類の balanced accuracy・macro F1
    "meanpool_comparison",            # Table S10 補正法の比較（平均プーリング）
]
P1_V2_UNREGISTERED = list(P1_V1_UNREGISTERED) + ["pathology_checks", "cohort"]   # v2 で別の名前に置き換えたもの（古い番号付きの出力を all の掃除で消す）

REGISTRY = {
    "paper0/v3": {"MAIN": V3_MAIN, "TABLES": V3_TABLES, "SUPP": V3_SUPP, "SUPP_TABLES": V3_SUPP_TABLES, "SUPP_DATA": [],
                  "UNREGISTERED": V3_UNREGISTERED},
    "paper0/v4": {"MAIN": V4_MAIN, "TABLES": V4_TABLES, "SUPP": V4_SUPP, "SUPP_TABLES": V4_SUPP_TABLES, "SUPP_DATA": V4_SUPP_DATA,
                  "UNREGISTERED": V4_UNREGISTERED},
    "paper1/v1": {"MAIN": P1_V1_MAIN, "TABLES": P1_V1_TABLES, "SUPP": P1_V1_SUPP, "SUPP_TABLES": P1_V1_SUPP_TABLES, "SUPP_DATA": [],
                  "UNREGISTERED": P1_V1_UNREGISTERED},
    "paper1/v2": {"MAIN": P1_V2_MAIN, "TABLES": P1_V2_TABLES, "SUPP": P1_V2_SUPP, "SUPP_TABLES": P1_V2_SUPP_TABLES, "SUPP_DATA": [],
                  "UNREGISTERED": P1_V2_UNREGISTERED},
}
_paper = _load_config().get("paper", {}) or {}
VERSION = f"{_Path(str(_paper.get('dir', 'paper1'))).name}/{_paper.get('version', 'v1')}"   # 登録表のキー（置き場/版）
if VERSION not in REGISTRY:
    raise KeyError(f"figs: config の paper.dir / paper.version（{VERSION!r}）の登録表が無い（{sorted(REGISTRY)}）")
MAIN, TABLES, SUPP, SUPP_TABLES, SUPP_DATA, UNREGISTERED = (
    REGISTRY[VERSION][k] for k in ("MAIN", "TABLES", "SUPP", "SUPP_TABLES", "SUPP_DATA", "UNREGISTERED"))


def stem(name: str) -> str:
    """出力ファイル名の幹（例: fig3_umap_harmonization / table1_cohort / figS1_subtype_distance_heatmap / tableS1_performance /
    dataS1_transfer_corrections_all）。"""
    for prefix, names in (("fig", MAIN), ("table", TABLES), ("figS", SUPP), ("tableS", SUPP_TABLES), ("dataS", SUPP_DATA)):
        if name in names:
            return f"{prefix}{names.index(name) + 1}_{name}"
    raise KeyError(f"figs: '{name}' is not registered in MAIN / TABLES / SUPP / SUPP_TABLES / SUPP_DATA")


def label(name: str) -> str:
    """原稿での呼び名（例: Fig 3 / Table 1 / Fig S1 / Supplementary Data 1）。"""
    for prefix, names in (("Fig ", MAIN), ("Table ", TABLES), ("Fig S", SUPP), ("Table S", SUPP_TABLES),
                          ("Supplementary Data ", SUPP_DATA)):
        if name in names:
            return f"{prefix}{names.index(name) + 1}"
    raise KeyError(name)
