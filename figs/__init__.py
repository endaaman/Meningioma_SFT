"""figs — 論文の図表を out/ の解析結果から組み立てる（重い計算はしない）。

スクリプト名は内容名（番号を持たない）。図表番号は下の MAIN / TABLES / SUPP / SUPP_TABLES の順序だけで決まり、
並べ替えはこの定義を変えるだけで済む。出力ファイル名は原稿で参照しやすいよう番号付き
（例 fig/fig3_umap_harmonization.png）。

    uv run python -m figs.umap_harmonization
    uv run python -m figs.all        # fig/・tables/ の自分の出力を掃除してから全部作る

入力は解析スクリプトが out/ に書いた CSV / npz、出力は paper.dir/{paper.version}/{fig,tables}/。

図表の並びは置き場 × 版ごとの登録表（REGISTRY）で持ち、config の paper.dir と paper.version から作るキー "{dir}/{version}" で選ぶ
（2026-12-03 に原稿の置き場を分け直した。ken 決定）:
    paper1/v4   1 本目（髄膜腫と SFT）。既定。並びは P1_V4_*（本文の図は v3 の 3 枚に、SFT 側に割り当てられた髄膜腫の組織像を Fig 3 として足した 4 枚）。Table 2 を補正なしの 2 行にし、Supplementary の表は 2 つに絞った（2026-12-05）
    paper1/v3   圧縮の前の版（2026-12-05 の 4 回目の模擬査読を受けた版。比較のため残す）。並びは P1_V3_*（2026-12-04: 補正の記述と図表を絞った。本文は Table 1・2 ＋ Fig 1〜3:
                組織像 / SFT と髄膜腫の分離と STAT6 / 樹形図 3 段（補正なし・平行移動・ComBat））
    paper1/v2   Neuro-Oncology Advances 向けの初版（2026-12-04 の模擬査読を受けた版。比較のため残す）。並びは P1_V2_*（組織像 /
                SFT と髄膜腫の分離と STAT6 / 除外した 1 患者の UMAP と HE / サブタイプの構造。施設差と補正の解析は外した）
    paper1/v1   1 本目の初版（比較のため残す）。並びは P1_V1_*（2026-12-03 に病理学的な発見を前にする並びに変えた。v3 の定数は共有しない）
    paper0/v3   2026-12-03 までの v3（凍結）。V3_*
    paper0/v4   同じく v4（腫瘍をまたぐ版、2 本目の出発点）。V4_*（paper0/v4/figures.md の先頭の仕様）
paper0 は凍結なので、paper0 のキーで figs.all を回して上書きしない（登録が引けることだけを保つ）。

投稿用（英語版）の図（2026-12-08）: 環境変数 MENINGIOMA_SFT_FIGS=submission で作ると、パネル記号とパネルを指す文字を大文字に
（A, B, C。figs.common.panel_case）、図の中の英国式の綴りを米国式に（figs.common.spell。データセット名と EBRAINS の登録名は原綴り）、
図の中の語を本文の語に（figs.common.wording。補正なしの表示名は utils/display.py の CONDITION_LABELS_SUBMISSION）し、
出力先を {paper.dir}/{version}/fig_en/（PNG、原稿の PDF に埋める用。ファイル名は fig/ と同じ）と submission/fig/
（組織像を含む図は 600 dpi の TIFF、グラフだけの図は EPS ＋ 透明度を使う図は PDF も）に変える。表は作らない。既定（未設定）は今までどおり。
    MENINGIOMA_SFT_FIGS=submission uv run python -m figs.all
"""

import os as _os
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

# ── paper1/v2（筋は v1 のまま、2026-12-03。2026-12-04 に本文の図を作り直した）────────────────────────────────────────────
# 2026-12-04（ken の了承）: 本文は Table 1 ＋ Fig 1〜4 の 5 点のまま、中身を入れ替えた。
#   Fig 1 = 組織像（tissue、Supplementary から戻す）／Fig 2 = SFT と髄膜腫の分離と STAT6（sft_separation、新。UMAP 1 枚 ＋ 距離の差）／
#   Fig 3 = 除外した EBRAINS の 1 患者の UMAP と HE（excluded_patient_histology、新）／Fig 4 = サブタイプの構造（subtype_alignment、新。
#   UMAP と樹形図を「補正なし」「平行移動」の 2 条件で）。
#   混同行列の図（classification）は外した（同じ数字が Table S1 にある）。誤判定例の組織像（misassigned_cases）は Supplementary Fig S1 へ。
#   4 条件の樹形図（subtype_structure）は Supplementary Fig S3 へ。別の標本での割り当て（alt_slides）を Supplementary Table S6 に足した。
#   施設差と補正の解析（shift_geometry、shift_sample_size、site_axis_stain、histotype、histotype_performance、meanpool_comparison、
#   subtype_distance_heatmap）は 1 本目から外した（2 本目に回す。スクリプトと out/ はそのまま）。
# 2026-12-04（同日、ken の決定）: 投稿先の第 1 候補を Neuro-Oncology Advances にした（だめなら Brain Tumor Pathology）。NOA は図表 6 点まで、
#   図表は語数に数えないので、分類の成績の表（performance）を本文の Table 2 にした（本文用に列を絞る）。Supplementary の表は S1〜S8。
#   BTP に出し直すときは performance を P1_V2_SUPP_TABLES の先頭に戻す（Table S1。手順は paper1/v2/outline.md）。
# 2026-12-03 までの経緯: 誤判定例の組織像を本文の図に入れ、tissue と umap_harmonization を Supplementary へ移した版 → 同日、模擬査読の指摘の
# うち既存データで答えられるものを入れた版（Table 1 は grade の内訳つき、robustness_checks.py の表 3 つ）。番号は本文で最初に引く順。
P1_V2_MAIN = [
    "tissue",                       # Fig 1 組織パッチと色の定量
    "sft_separation",               # Fig 2 SFT と髄膜腫の分離と STAT6 の記載（UMAP ＋ 距離の差 2 方向）
    "excluded_patient_histology",   # Fig 3 除外した EBRAINS の 1 患者の 3 枚（UMAP 上の位置 ＋ HE）
    "subtype_alignment",            # Fig 4 サブタイプの構造（UMAP と樹形図、補正なし / 平行移動）
]
P1_V2_TABLES = [
    "cohort_grades",        # Table 1 データセット（grade の内訳つき）
    "performance",          # Table 2 施設間の分類の成績（SFT vs 髄膜腫、5 条件 × 2 方向。本文用に列を絞る: figs/performance.py の MAIN_COLUMNS）
]
# Supplementary（順 = 本文で最初に引く順）
P1_V2_SUPP = [
    "misassigned_cases",              # Fig S1 診断と反対側に割り当てられた院内の症例の組織像（misassigned_cases.py）
    "sft_distance",                   # Fig S2 SFT からの距離
    "subtype_structure",              # Fig S3 サブタイプ構造（樹形図 4 段: 補正なし / GAN / ComBat / 平行移動）
    "umap_harmonization",             # Fig S4 UMAP と指標（補正の比較）
]
P1_V2_SUPP_TABLES = [
    "knn_performance",                # Table S1 施設間の分類性能（スライド単位の k 近傍法）
    "assignment_checks",              # Table S2 割り当ての確認（倍率での層別、髄膜腫の平均の重み、STAT6 の記載の解析の層別）
    "stat6_separation",               # Table S3 STAT6 の記載がある症例の中での SFT 対 髄膜腫（AUC・感度・特異度・PPV・NPV）
    "sft_side_meningiomas",           # Table S4 SFT 側に割り当てられた髄膜腫の内訳（サブタイプ別、grade 別、Anaplastic 対 ほか）
    "alt_slides",                     # Table S5 同じ症例の別の HE 標本での距離の差と割り当て（alt_slides.py、5 症例 19 枚）
    "stat6_groups",                   # Table S6 STAT6 の状態の群 × 条件
    "dendrogram_sensitivity",         # Table S7 樹形図の感度分析（例数の少ない群・grade を規定する群を除く）
    "method_comparison",              # Table S8 補正法の比較（全指標、6 条件）
    "subtype_structure_checks",       # Table S9 サブタイプの構造の確認（平行移動に依らない指標、偶然の水準、推定と評価の分離。review_noa_checks.py。
                                      #          2026-12-04 の模擬査読の後に末尾へ足した。既存の番号は動かしていない）
]
# v2 で別の名前に置き換えたもの・登録を外したもの（スクリプトと out/ は残す。古い番号付きの出力を all の掃除で消す）
P1_V2_UNREGISTERED = list(P1_V1_UNREGISTERED) + [
    "pathology_checks", "cohort",
    "classification", "stat6_positions", "excluded_patient",                      # 2026-12-04: 新しい本文の図に置き換えた
    "subtype_distance_heatmap", "shift_geometry", "histotype", "shift_sample_size", "site_axis_stain",   # 同: 1 本目から外した
    "histotype_performance", "meanpool_comparison",
]

# ── paper1/v3（2026-12-04。v2 = Neuro-Oncology Advances 向けの初版はそのまま残す）─────────────────────────────────────────────
# ken の決定（2026-12-04、NOA の査読者役 2 人の後）: 補正は深く追わず材料を少し並べる。「平行移動と ComBat でこれくらい対応する」を本文の
#   樹形図に（subtype_dendrograms、3 段: 補正なし / 平行移動 / ComBat）。各種補正の比較は Supplementary の 1 枚（umap_harmonization）。
#   除外した EBRAINS の 1 患者の図は Supplementary へ（査読者役 2 人が本文に値しないとした）。
#   本文は 5 点（Table 1・2 ＋ Fig 1〜3）。6 点目は空けておく（染色の結果が出たら、SFT 側に割り当てられた症例の図を入れる余地）。
#   外したもの: subtype_alignment（本文の UMAP ＋ 樹形図 2 段 → 樹形図 3 段に）、subtype_structure（4 段の樹形図。本文の 3 段と重なる）、
#   method_comparison（umap_harmonization の棒グラフと同じ数字）。番号は本文で最初に引く順。
P1_V3_MAIN = [
    "tissue",                       # Fig 1 組織パッチと色の定量
    "sft_separation",               # Fig 2 SFT と髄膜腫の分離と STAT6 の記載（UMAP ＋ 距離の差 2 方向）
    "subtype_dendrograms",          # Fig 3 サブタイプの構造（UMAP 3 枚 ＋ 樹形図 3 段: 補正なし / 平行移動 / ComBat）
]
P1_V3_TABLES = [
    "cohort_grades",        # Table 1 データセット（grade の内訳つき）
    "performance",          # Table 2 施設間の分類の成績（本文用に列を絞る: figs/performance.py の MAIN_COLUMNS）
]
P1_V3_SUPP = [
    "misassigned_cases",              # Fig S1 診断と反対側に割り当てられた院内の症例の組織像
    "sft_distance",                   # Fig S2 SFT からの距離
    "excluded_patient_histology",     # Fig S3 除外した EBRAINS の 1 患者の 3 枚（UMAP 上の位置 ＋ HE。v2 では本文 Fig 3）
    "umap_harmonization",             # Fig S4 UMAP と指標（各種補正の比較はこの 1 枚）
    "cohort_flow",                    # Fig S5 2 コホートの流れ図（一覧 → 除外 → コホート → SFT / 髄膜腫 → 院内の STAT6 の記載。2026-12-04、査読者役が繰り返し挙げた指摘）
]
P1_V3_SUPP_TABLES = [
    # 2026-12-04（ken「そのように整理してください」。検討は paper1/v3/review/supp_table_review_20261204.md）: 8 表 → 4 表。
    #   外したのは重複（Table 2 と同じ値の行、5 条件で同じ値の行、本文で使わない補正 4 条件の行）と、別の標本の表（文で足りる）。
    "assignment_checks",              # Table S1 割り当ての確認（補正なし）: k 近傍法、パッチ埋め込みの単純平均、撮像の倍率、髄膜腫の平均の重み、患者単位、除外した 1 患者を含めた場合
    "stat6_recorded",                 # Table S2 STAT6 の記載で分けた院内の標本（群ごとの値 ＋ 2 群を見分ける AUC。stat6_separation と stat6_groups をまとめた）
    "sft_side_meningiomas",           # Table S3 SFT 側に割り当てられた髄膜腫の内訳（サブタイプ別、Anaplastic 対 ほか、grade 別）
    "subtype_correspondence",         # Table S4 施設をまたいだサブタイプの対応（樹形図の感度分析 ＋ 最も近い群の数と偶然の水準。5 条件）
]
P1_V3_UNREGISTERED = list(P1_V2_UNREGISTERED) + ["subtype_alignment", "subtype_structure", "method_comparison",
                                                 # 2026-12-04 の表の整理で外したもの（スクリプトと out/ は残す。古い番号付きの出力は all の掃除で消す）
                                                 "knn_performance", "stat6_separation", "alt_slides", "stat6_groups",
                                                 "dendrogram_sensitivity", "subtype_structure_checks"]

# ── paper1/v4（2026-12-05。v3 = 圧縮の前の版はそのまま残す）──────────────────────────────────────────────────────────
# ken の決定（2026-12-05、4 回目の査読者役の後）: 図の並びは v3 と同じ。変えるのは表:
#   Table 2 は補正なしの 2 行（基準 → 判定の 2 方向）に絞り、補正あり（Macenko 法・GAN・ComBat・平行移動）の行は Supplementary Table S1 に移す
#   （figs/performance.py と figs/assignment_checks.py の V4_LAYOUT）。本文は補正とサブタイプの文、限界、確認の段落を縮めた。
#   v3 で入れた配置（表の整理、Fig S4 の UMAP の絞り込みなど）は V3_LAYOUT で v4 も引き継ぐ。
P1_V4_MAIN = [
    # 並びは本文で最初に引く順。2026-12-05（ken「画像がサプリで？ちょっと見えればいいかな」）: SFT 側に割り当てられた院内の髄膜腫 2 枚の
    # HE を本文に小さく出す（sft_side_histology。Supplementary の misassigned_cases の a・b の左 3 パッチと同じ材料）。本文の図表は 6 点。
    "tissue",                       # Fig 1 組織パッチと色の定量
    "sft_separation",               # Fig 2 SFT と髄膜腫の分離と STAT6（a UMAP、b 院内・c EBRAINS を SFT / Anaplastic / ほかの 3 群、d 院内の髄膜腫を STAT6 で。b の白抜きの丸の記号は 3a・3b）
    "sft_side_histology",           # Fig 3 SFT 側に割り当てられた院内の髄膜腫 2 枚の組織像（弱拡大 ＋ パッチ 3 枚）
    "subtype_dendrograms",          # Fig 4 サブタイプの構造（UMAP 3 枚 ＋ 樹形図 3 段: 補正なし / 平行移動 / ComBat。v3 では Fig 3）
]
P1_V4_TABLES = list(P1_V3_TABLES)   # performance = Table 2（v4 では補正なしの 2 行。列は 感度・特異度・PPV・balanced accuracy）
P1_V4_SUPP = [
    # 並びは本文で最初に引く順（2026-12-05: 流れ図を方法のコホートの段落で引くので先頭に。v3 では考察の限界で引いていたので S5）
    "cohort_flow",                    # Fig S1 2 コホートの流れ図
    "misassigned_cases",              # Fig S2 診断と反対側に割り当てられた院内の標本の組織像（a・b は本文 Fig 3 の 2 枚の 4 パッチ、c は比べる相手の SFT）
    "sft_distance",                   # Fig S3 SFT からの距離
    "excluded_patient_histology",     # Fig S4 除外した EBRAINS の 1 患者の 3 枚
    "umap_harmonization",             # Fig S5 UMAP と指標（各種補正の比較はこの 1 枚）
]
P1_V4_SUPP_TABLES = [
    # 2026-12-05（ken「サプリのtableも多すぎるよね」）: 4 表 → 2 表。本文が引く行だけ。
    "assignment_checks",              # Table S1 割り当ての確認: 補正を掛けた 4 条件（Table 2 から移した）、k 近傍法（k = 5）、パッチ埋め込みの単純平均、撮像の倍率、各患者の最初の標本 1 枚、除外した 1 患者を含めた場合
    "subtype_correspondence",         # Table S2 施設をまたいだサブタイプの対応（隣り合う組、最初に互いと併合された数、最も近い群の数 × 5 条件）
]
# v4 で外した表（スクリプトと out/ は残す。v3 では Table S2・S3）: stat6_recorded（主張に使う数字は本文と Fig 2b にある）、
#   sft_side_meningiomas（Anaplastic とほかの髄膜腫の数は本文と Fig 2c、サブタイプ別の内訳は Supplementary Results の 1 文）
P1_V4_UNREGISTERED = list(P1_V3_UNREGISTERED) + ["stat6_recorded", "sft_side_meningiomas"]

REGISTRY = {
    "paper0/v3": {"MAIN": V3_MAIN, "TABLES": V3_TABLES, "SUPP": V3_SUPP, "SUPP_TABLES": V3_SUPP_TABLES, "SUPP_DATA": [],
                  "UNREGISTERED": V3_UNREGISTERED},
    "paper0/v4": {"MAIN": V4_MAIN, "TABLES": V4_TABLES, "SUPP": V4_SUPP, "SUPP_TABLES": V4_SUPP_TABLES, "SUPP_DATA": V4_SUPP_DATA,
                  "UNREGISTERED": V4_UNREGISTERED},
    "paper1/v1": {"MAIN": P1_V1_MAIN, "TABLES": P1_V1_TABLES, "SUPP": P1_V1_SUPP, "SUPP_TABLES": P1_V1_SUPP_TABLES, "SUPP_DATA": [],
                  "UNREGISTERED": P1_V1_UNREGISTERED},
    "paper1/v2": {"MAIN": P1_V2_MAIN, "TABLES": P1_V2_TABLES, "SUPP": P1_V2_SUPP, "SUPP_TABLES": P1_V2_SUPP_TABLES, "SUPP_DATA": [],
                  "UNREGISTERED": P1_V2_UNREGISTERED},
    "paper1/v3": {"MAIN": P1_V3_MAIN, "TABLES": P1_V3_TABLES, "SUPP": P1_V3_SUPP, "SUPP_TABLES": P1_V3_SUPP_TABLES, "SUPP_DATA": [],
                  "UNREGISTERED": P1_V3_UNREGISTERED},
    "paper1/v4": {"MAIN": P1_V4_MAIN, "TABLES": P1_V4_TABLES, "SUPP": P1_V4_SUPP, "SUPP_TABLES": P1_V4_SUPP_TABLES, "SUPP_DATA": [],
                  "UNREGISTERED": P1_V4_UNREGISTERED},
}
_paper = _load_config().get("paper", {}) or {}
VERSION = f"{_Path(str(_paper.get('dir', 'paper1'))).name}/{_paper.get('version', 'v1')}"   # 登録表のキー（置き場/版）
if VERSION not in REGISTRY:
    raise KeyError(f"figs: config の paper.dir / paper.version（{VERSION!r}）の登録表が無い（{sorted(REGISTRY)}）")
V3_LAYOUT = VERSION in ("paper1/v3", "paper1/v4")   # paper1/v3 で入れた配置（v4 も引き継ぐ）。各スクリプトの版の分岐はこれを見る
V4_LAYOUT = VERSION == "paper1/v4"                  # paper1/v4 だけの配置（Table 2 を補正なしの 2 行に、補正ありの行は Table S1 へ）
_FIGS_MODE = _os.environ.get("MENINGIOMA_SFT_FIGS", "")
if _FIGS_MODE not in ("", "submission"):
    raise ValueError(f"figs: MENINGIOMA_SFT_FIGS は未設定か 'submission'（{_FIGS_MODE!r}）")
SUBMISSION = _FIGS_MODE == "submission"             # 投稿用（英語版）の図。上の docstring と figs/common.py の save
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
