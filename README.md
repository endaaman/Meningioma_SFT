# Meningioma_SFT

MeningiomaとSolitary Fibrous Tumor (SFT) を題材にした埋め込み解析・可視化スクリプト群。

## 構成

```
config.yaml          # 全設定（パス・色・パラメータ）
gan.py               # Cycle-GAN による補正後のバッチをエンコードして HDF5 書き込みするラッパー
macenko.py           # 色正規化（Macenko、patho2 → EBRAINS）: EBRAINS から目標を推定し、patho2 のパッチを正規化して CONCH でエンコード
titan.py             # TITAN による WSI-level aggregate（--variants で対象 variant を指定できる）
titan_batch.py       # 外部の h5 の木に TITAN を書く（EBRAINS 全体の CONCH 特徴 = /mnt/server42/AI/Datasets/EBRAINS_embeddings。config の ebrains_embeddings.priority のグリオーマを先に、残りは名前順。ログは out/ebrains_embeddings/）
patho2_gliomas_extract.py  # 院内グリオーマ（/mnt/server42/AI/Datasets/Patho2Gliomas、旧 BrainTumor。症例フォルダ直下に ndpi が無ければ同名の入れ子 <症例>/<症例>/ も見る）の HE から CONCH v1.5（wsi-toolbox 0.7.0 の preset conch15、cls 1024 と proj 768 を 1 回で）+ TITAN を作り Patho2Gliomas_embeddings に置く（EBRAINS_embeddings と同じ構成）。HE の判定（ファイル名）と全 ndpi の一覧は out/patho2_gliomas/slides.csv
patho2_gliomas_review.py   # 院内グリオーマの 1 症例 1 枚の代表 HE を目で選ぶツール: HE 全部のサムネイル（thumbs）と、症例ごとに並べてクリックで選ぶページ（serve: クリックごとに data/patho2_gliomas/representatives.csv が書かれる。html: サーバーなしの静的版）。HE 1 枚の症例は自動で選択済み、EXCLUDE で症例除外。解析はこの CSV を読む
transfer_manifest.py # 転移テスト（3 法 × 推定元 × 当て先）で使う全スライドの一覧（髄膜腫+SFT コホート ＋ 院内代表 ＋ EBRAINS 対応診断）と TITAN / PRISM の有無 → out/transfer/manifest.csv。Virchow 抽出の入力にもなる。院内のグリオーマ・リンパ腫・転移は症例の表 data/patho2_gliomas/cohort.csv（patho2_gliomas.cohort_enabled）で過去の論文（Pathol Int 2026;76(2):e70098）の症例に絞る（群はフォルダのまま。無効なら代表 HE の全 260 例 = 2026-11-24 より前の 2,301 枚）。--build-cohort で表を作る（1 回だけ、過去の論文の症例一覧を ~/.cache から読む。再確認で疑問が付いた 7 例は flag、exclude_flagged: true で外す = 感度分析）
transfer_correction.py # 転移テスト本体: 施設補正 3 法（平行移動 / 相似変換 / ComBat ＋ 倍率だけ移す ComBat-recentred）を推定元（科・paper・others・科ごとに当てはめて平均する others_mean・own）で当てはめて当て先（paper = 髄膜腫+SFT の 13 組（v3）/ meningioma = 髄膜腫だけの 12 組（v4、SFT の葉を入れない樹形図）/ glioma / lymphoma / metastasis / all。config の transfer.correction.targets）に当てる。残差・施設 ASW・歪み・論文のベンチ（対・組織型と SFT の最近傍重心法）と、own・paper で論文の値の再現確認（--encoder titan|prism|meanpool|meanpool_virchow、out/transfer/correction_{encoder}.*）。施設の見分けやすさの 2 指標 group_gap_sd（同じ群の 2 施設の中心の距離 / 施設内の広がり）と knn_mix（院内スライドの 10 近傍に占める EBRAINS の割合 / 完全に混ざったときの期待値）を、群（対の回復と同じ群）の中央値で correction_{encoder}.csv に、群ごとに correction_{encoder}_groups.csv に出す pairs_adjacent の元になった樹形図（施設 × 群の平均の群情報・距離行列 D・Ward の連結 Z、dendrogram.save_raw の形式）を out/transfer/structure/{encoder}/{target}/{source}__{method}/ に保存（当て先 paper / glioma / all。figs/transfer_structure_preview.py が読む）
transfer_rare_target.py # 希少な腫瘍への転移: 当て先 paper に、SFT を推定に使わない髄膜腫だけのずれ（と参考に SFT だけのずれ）を 3 法（平行移動 / 相似変換 / ComBat）で当て、SFT の群の group_gap_sd・knn_mix・gap と樹形図で SFT の 2 施設が隣り合うかを、補正なし / own / glioma と並べる（transfer_correction.py の関数をそのまま呼ぶ。none / own / glioma の行は correction_{encoder}_groups.csv と一致を確認）。ずれの長さと cos も（out/transfer/rare_target_{encoder}.csv、rare_target_shifts.csv、rare_target_cos.csv、rare_target_summary.md）
method_compare_meningioma.py # v4 の Fig 2 の材料: 補正の方法の比較（補正なし / Macenko / GAN / ComBat / 平行移動、参考に相似変換）を髄膜腫だけ（SFT を除く 519 / 555 枚、12 組）で、v3（髄膜腫 + SFT、13 組）と並べる。施設の ASW・隣り合う組・中心の距離・近傍の混ざり・組織型の最近傍重心法の BA（v3 と同じ関数。v3 の行は out/method_compare / out/nc と一致を確認）→ out/method_compare_meningioma/
transfer_scale_origin.py # 診断用（主解析の出力ではない）: 借りた相似変換・ComBat で中心の距離が悪くなるのは倍率の大きさか広げる中心か。恒等式 r_aff = r_tr − (s − 1)(μ_P,g − μ_P,src) の確認と、広げる中心を当て先の院内平均に替えた変種 (i)・当て先自身の倍率の変種 (ii)（TITAN、当て先 glioma / meningioma / lymphoma / metastasis × 推定元）→ out/_diagnostics/scale_origin/
cohort_table.py      # Table 1 用: 施設 × 群（髄膜腫のサブタイプ = 両施設 12 ＋ 片方だけ 4、SFT、グリオーマ 3 群、DLBCL、転移、小計・全体）の枚数と患者数（manifest から）→ out/cohort_table/table1_counts.csv
transfer_uncertainty.py # 査読の確認（足すだけ、TITAN）: 主要な指標の患者単位ブートストラップ区間（補正を毎回当てはめ直す、1,000 回）、診断名の検索の 1 位・5 位以内の区間（グリオーマ / 4 つの腫瘍 = retrieval_tumours、v4 Fig 7 の誤差線）、「同じ腫瘍で推定」の当てはめと評価を患者単位の半分に分けた確認（200 回）、SFT と同じ枚数（32 / 22）で髄膜腫・グリオーマのずれを推定した場合（500 回）→ out/transfer_uncertainty/（点推定が既存の出力と一致することを最初に確かめる）
review_tables.py     # 査読の確認（既存の出力を表にするだけ）: 群ごとのずれの長さの雑音の補正と髄膜腫に対する比、Fig 7 の EBRAINS の中での値のスライド単位 / 患者単位 → out/review_checks/
acquisition_table.py # 撮像と標本の条件の表（事実の整理）: WSI のヘッダ（スキャナの型番・ソフト・対物・µm/px・撮像日時）と h5 の属性（パッチの µm/px・数・組織面積）、患者あたりの枚数、院内の症例番号の年（施設 × 腫瘍、記録が無いものは「記録なし」）→ out/acquisition/
prism_extract.py     # 第 2 のスライドエンコーダ: manifest の全スライドに Virchow（224 px / 0.5 mpp、concat 2560 次元）→ PRISM を足す。書き先は既存の h5（EBRAINS_embeddings / Patho2Gliomas_embeddings / 論文の original）の virchow_2560/…。既存はスキップ、ログ out/transfer/prism_log.csv
atlas_retrieval.py   # 参照コホートへの診断名の検索: EBRAINS 全体（5 枚以上の 78 診断）の診断ごとの重心で院内スライドを最近傍診断。補正なし / 髄膜腫+SFT コホートの Δ（Δ_paper）/ 髄膜腫だけの Δ（meningioma、v4）/ 他の科の Δ（全平均・科ごと）/ 自分の科の Δ と EBRAINS 内 LOO（out/atlas/）。--encoder prism は参照が PRISM のある EBRAINS 1,464 枚・22 診断に縮む。TITAN を同じ参照で比べるには --atlas-slides prism（出力 *_titan_on_prism*）
dispersion_ratio.py  # 施設間の「ばらつきの比」（次元ごとの分散比）は腫瘍をまたいで共有されるか。科どうしの相関 vs 分割半分の再現性、平均のずれの cos と並べる（out/dispersion_ratio/）。群ごと（髄膜腫・SFT・グリオーマ 3 群・DLBCL・転移、髄膜腫のサブタイプ）の全分散の比と倍率 s、‖Δ‖、髄膜腫のずれとの cos を患者単位のブートストラップの 95% 区間つきで（scale_by_group*.csv）、「倍率は群によらず同じ」の検定（scale_test*.csv）。shift_transfer.py のキャッシュを読む。--encoder meanpool / prism / meanpool_virchow は *_meanpool / *_prism / *_meanpool_virchow
shift_transfer.py    # 転移テストの予備解析: 髄膜腫+SFT コホートの Δ と、グリオーマ（ast / glm / odg）・DLBCL・転移の施設間シフトの向き（cos、ノイズ補正つき）と長さ。群どうしの cos 行列、施設内の科どうしの差との直交性（out/shift_transfer/）。--encoder meanpool は out/shift_transfer/meanpool/、--encoder prism は out/shift_transfer/prism/（embeddings_prism.npy を引く。組成の感度の IDH 野生型星細胞腫 66 枚は manifest 外で PRISM が無いので NaN）。--encoder meanpool_virchow は out/shift_transfer/meanpool_virchow/（Virchow のパッチ平均、embeddings_meanpool_virchow.npy を引く。同じく 66 枚は NaN）
transfer_meanpool.py # 転移テストの全スライドの平均プーリング埋め込み（CONCH v1.5 パッチ平均、meanpool.py と同じ定義。manifest が変わったら既存のキャッシュの行を引き継ぎ、無い行だけ計算する。髄膜腫+SFT コホートは既存の meanpool h5、グリオーマ側は h5 の features から計算）→ out/transfer/embeddings_meanpool.npy。shift_transfer / transfer_correction / dispersion_ratio の --encoder meanpool が読む（集約器の対照）。--source virchow は Virchow のタイル特徴（h5_prism の virchow_2560/features、2560 次元）の平均 → embeddings_meanpool_virchow.npy（PRISM の集約器の対照、--encoder meanpool_virchow が読む。NFS を読むので --workers 4 まで、途中から再開できる、約 1.5 時間）
transfer_umap.py     # 全 2,301 枚（5 科 × 2 施設）の UMAP: 補正なしで 1 回当てはめ、Δ_paper / 自分の科の Δ で補正した院内を transform で写す（補正なし / +Δ_paper / +own と科ごとの小図）。768 次元での院内の 15 近傍に占める EBRAINS の割合を併記（out/transfer_umap/）
transfer_sample_size.py # 別の腫瘍に移せる Δ に要る枚数と種類数（平行移動のみ）: 推定元（paper / 髄膜腫だけ / グリオーマ / DLBCL / 転移）の院内 n 枚（200 回）→ 他の科の残差・施設 ASW・NC BA・対と、全枚数の 10% 以内に入る n。当て先以外の k 科の科ごと平均 vs まとめ（out/transfer_sample_size/）。Fig S4 の作り直し
transfer_rare_crossover.py # 例数の少ない腫瘍の Δ は自前の n 枚で推定するか、よくある腫瘍から借りるか（平行移動のみ）: 当て先の群 SFT / lym / met / ast / glm / odg（参考に髄膜腫のサブタイプ）の院内 n 枚で推定（500 回）vs 髄膜腫・グリオーマ（自分の科なら自分を除いた残り）の全枚数の Δ を、推定に使っていない残りの group_gap_sd（transfer_correction.site_mixing）と EBRAINS 全体の重心への最近傍（hit1、titan / prism）で比べる。床・理論値・交点 n*（out/transfer_sample_size/rare_crossover_*。既存の出力とは別名）
transfer_color.py    # 転移テストの全 2,301 枚の色（32 パッチの L*a*b*・H/E とスライド内のばらつき）と、科ごとの色の幅の比 vs 埋め込みの倍率 s（色を除いた s も）、施設軸 Δ_paper への射影の H 応答・平均色で説明できる施設差（out/transfer_color/）。build（WSI を読む、長い）→ analyze
encoder_baseline.py   # エンコーダの基礎精度: 4 つのスライド埋め込みが施設内（EBRAINS 内・patho2 内）で SFT vs 髄膜腫 / 主要 5 組織型 / グリオーマ 3 群 / 5 科をどれだけ解けるか。最近傍重心法・患者単位の層化 5 分割 CV（seed 42）の BA と macro F1 に、施設をまたぐ値（correction_{encoder}.csv の none / own）を参考に並べる（out/encoder_baseline/）。転移テストの埋め込みキャッシュを読むだけ
encoder_comparison.py # 同じ解析を 4 つのスライド埋め込み（CONCH の平均 / TITAN / Virchow の平均 / PRISM。パッチ平均 → 集約器 が隣り合う並び）で並べた表と図（各解析の出力を読むだけ。ただし施設差の相対的な大きさ ‖Δ_paper‖ / 群内 RMS と Δ_f の分解は転移テストの埋め込みキャッシュ out/transfer/embeddings_{encoder}.npy から計算。out/encoder_comparison/）。v4 Fig 6 の材料。出力の無いエンコーダの列は空欄
shift_time.py        # 論文には出さない（記録のみ）: 院内の Δ は年をまたいで安定か。受付年ごとの Δ の cos・長さ、同じ枚数・同じ組成の帰無、並べ替え検定（out/shift_time/）
centroid.py          # 重心補正（centroid shift）の可視化・評価
combat.py            # ComBat（neuroCombat）による施設補正 → combat/。--covariates subtype で組織型を共変量にした combat_cov/（査読対応の参考）
nc.py                # 訓練不要の施設間分類（最近傍重心法）: SFT vs 髄膜腫と組織型。Fig 5・Table S1・Fig S3・Table S2 の元
knn.py               # 施設間分類のスライド単位 k 近傍法（nc.py の対照、平均を使わない。k = 1 / 5 / 15、Table S1 と同じ 5 条件）。Table S6 の元（out/knn/）
held_out_case.py     # コホートから除外した held-out スライド（ラベルが矛盾する患者）の症例検討: 両施設の SFT / 髄膜腫 / 組織型の重心への距離と割り当て（out/held_out_case/）
stat6_case.py        # patho2 を STAT6 免疫染色の状態（レポート由来、config の stat6.source）で分けた記述統計: 両施設の SFT / 髄膜腫の重心への距離と割り当て、STAT6 を染めた髄膜腫 vs 染めていない髄膜腫（out/stat6/、data/patho2/stat6_status.csv）。報告書に記載が無く、診断時に染めた標本を著者が見直した症例は、対応表 data/patho2/stat6_review.csv（case_id, stat6_nuclear, source, note。config の stat6.review_csv）で群を上書きする（情報源の NFS の CSV は書き換えない。出どころは stat6_source 列）
stat6_within_stained.py  # STAT6 を染めた症例（SFT 核陽性 対 記載のある髄膜腫）の中での分離: AUC・感度・特異度・PPV・NPV、STAT6 記載あり対なしの AUC（全体・サブタイプ層別）。out/stat6/cases.csv を読むだけ（out/stat6_within_stained/）
misassigned_cases.py     # SFT 対 髄膜腫で診断と反対側に割り当てられた院内の症例の弱拡大と代表パッチ（規則で選ぶ）、SFT 側に入った髄膜腫のサブタイプ別の数。割り当ては既存の出力のまま（out/misassigned_cases/、{paper}/patch_candidates_misassigned/）
alt_slides.py            # misassigned_cases の 5 例の症例フォルダ（server41/脳腫瘍レビュー、読むだけ）にある採用スライド以外の HE（別ブロック・recut）を同じ流れ（wsi-toolbox 0.7.0 の preset conch15_768、512 px / level 0 → TITAN）で埋め込み、stat6_case.assign で EBRAINS の重心への距離と割り当て（補正なし）。採用スライドの埋め込み直しで既存の h5 との再現確認、サムネイルと代表パッチ（症例番号なし）。出力は out/alt_slides/ だけ
excluded_patient_histology.py # コホートから除外した EBRAINS の 1 患者の 3 枚（config の held_out）の弱拡大と代表パッチ。パッチは misassigned_cases と同じ規則で機械的に選ぶ。距離の差は held_out_case.py の値を写すだけ（out/excluded_patient/。候補の一覧は candidate_sheets/）
review_noa_v3_checks.py  # paper1/v3 の模擬査読（NOA 役 2 人、2026-12-04）への確認。判定の方法ごとの SFT 側の髄膜腫（最近傍重心法・k 近傍法、うち Anaplastic）、患者を単位にした確認（患者の数、各患者の最初の標本 1 枚）、尤度比の区間（対数法）、STAT6 の 2 群の患者の重なり、院内の grade の記載のサブタイプ別（out/review_noa_v3_checks/）
review_noa_v3b_checks.py # paper1/v3 の模擬査読（NOA 役 2 人、3 回目、2026-12-04）への確認。既存の出力からの計算のし直しだけ: 陽性尤度比の点推定を区間と同じ方法に（0 のセルがあるとき 4 つのセルに 0.5 を足す）、SFT と STAT6 の記載がある髄膜腫の距離の差の平均・標準偏差・隔たり、除外した 1 患者の 2 つの平均での距離の差、施設の ASW の残存の割合（丸める前の値）（out/review_noa_v3b_checks/）
review_noa_v3c_checks.py # paper1/v3 の査読者役が繰り返し挙げた指摘への確認（2026-12-04）: 除外した EBRAINS の 1 患者の 3 枚を含めた場合の最近傍重心法（2 方向）、パッチ埋め込みの単純平均（nc.py --aggregator mean の出力）で SFT 側に割り当てられた髄膜腫の数と TITAN との重なり、流れ図の箱の数、院内の症例の集め方の数（依頼元の病院の数など。施設名・症例番号は出力しない）、尤度比（2026-12-05。陽性尤度比はセルに 0.5 を足さない点推定と対数法の区間、陰性尤度比の区間は 0 のセルがあるとき 0.5 を足す。原稿が引くのはこの値）（out/review_noa_v3c_checks/）
review_noa_checks.py     # 模擬査読（NOA 役、2026-12-04）への確認。コホートの中のサブタイプ間の距離の 2 コホートの一致（Mantel。平行移動で変わらない）、最も近い群が同じサブタイプの別施設である数の偶然の水準（ラベルの並べ替え）、患者を半分に分けて推定と評価を分けた平行移動、最近傍重心法の balanced accuracy の区間（Wilson の区間の合成）と尤度比、コサイン距離（out/review_noa_checks/）
slide_override.py        # コホートの採用スライドの指定（1 症例 1 枚のうち別のスライドを使う症例と、学生の h5 が無い足した症例。2026-12-05 に院内へ 4 検体を足して 581 枚。足した症例はラベルの写し data/patho2/label_cohort/・patients.csv・demographics.csv にも行が要る）。対応表は config の slide_override.table（Sync 側の CSV: case_id, wsi_path, note）の 1 か所。build が差し替え先の original h5（CONCH v1.5 の特徴・TITAN・パッチ画素・GAN パッチ。学生の h5 のパッチ画素と GAN パッチを再現できることを毎回確かめてから作る）を slide_override.h5_dir（Sync の外）に作り、link が解析の読む original（embedding.patho2.original = data/patho2/embedding_cohort、symlink の集まり）を張り直す。NFS には書かない。差し替えたら derived でその症例の gan / macenko / meanpool の生成物を消し、gan.py → macenko.py run → titan.py --variants original gan macenko → paper_color.py --cases / macenko.py color --cases → centroid.py 以降を流す。WSI のパスは paper_patches.load_wsi_index が差し替える
robustness_checks.py     # 査読で求められた確認（既存の埋め込みとラベルだけ）: 倍率での層別、Anaplastic 対 ほかの髄膜腫、髄膜腫の平均をサブタイプで等しい重みに、群を除いて作り直した樹形図、STAT6 の記載の解析の診断年・倍率での層別、記録にある grade の内訳と、院内の髄膜腫で記載の無い標本を診断名から補い、Atypical と Anaplastic は診断名の grade にそろえた内訳（grade_counts_filled.csv。規則は utils/grade.py、paper1/v4 以降の Table 1 が使う）（out/robustness_checks/）
lp.py                # TITAN 埋め込みの Linear Probe 訓練・評価（参考。論文の評価は nc.py）
lp_bootstrap.py      # lp の予測の患者単位 bootstrap（95% CI）と条件間 McNemar
umap_plot.py         # 補正前後の UMAP プロット（座標 coords.csv も保存）
subtype.py           # サブタイプ別平均ベクトルの UMAP
confusion_mtx.py     # 施設間距離行列（補正前後）
dendrogram.py        # 施設間距離の樹形図（補正前後）。生のユークリッド距離の行列・連結・ペアの定量も保存
dataset.py           # データセット構成の円グラフと Table 1 の元データ（table1.csv）
sft_distance_bar.py  # SFT と各サブタイプ間の距離棒グラフ
shift_direction.py   # 群ごとの施設間シフトの向きの一致度（centroid 補正の前提の検証）
shift_bio_axes.py    # 施設間シフト Δ の生物学的な軸（SFT−髄膜腫 / 組織型の組）に沿った成分 r と共分散を考慮した帰無。Fig 4e の元（out/shift_bio_axes/）
shift_estimation.py  # 平行移動のシフト推定の実用面: 症例構成の切り分け（組織型を合わせたシフト Δ*）と、新施設から何例あれば推定できるか（部分抽出のシミュレーション）。Fig S4 の元
shift_composition.py # 組成を揃えた平行移動（paper1/v4 の Supplementary）: 髄膜腫だけの平均の差と、12 サブタイプの差の等しい重みの平均をずれにして、長さ・cos・樹形図の 3 つの数（Table S2 と同じ数え方）・最近傍重心法を今の平行移動と並べる（out/shift_composition/）
harmonization.py     # 補正の効き具合の指標（ASW・LISI、補正なし / centroid / GAN）
meanpool.py          # 平均プーリングのスライド埋め込み（TITAN の対照）: build で h5 を作り、analyze で Fig 4・Table S3 と同じ指標を出す。Table S4 の元（幾何の数値は Results 本文）
paper_color.py       # スライドごとの組織の平均色（CIELAB と Ruifrok–Johnston の H/E、32 パッチ）。Fig 2c の元（{paper.dir}/{version}/color/slide_color.csv。置き場は config の paper.dir）
stain_response.py    # 埋め込みの施設間シフト方向 u への射影 s と、スライドの H/E 染色バランス（log H/E）の対応。施設内相関・施設差の色による説明割合・応答曲線・補正（GAN/Macenko）による Δs と色変化の対応（out/stain_response/）
figs/                # 論文の図表を out/ の解析結果から組み立てる（重い計算はしない）
  __init__.py        # 図表番号の唯一の定義。置き場 × 版ごとの登録表 REGISTRY（キー "{paper.dir}/{paper.version}": paper1/v4 = 1 本目（髄膜腫と SFT、既定。2026-12-05 に本文と Supplementary を縮めた版: Table 2 は補正なしの 2 行、Supplementary の表は 2 つ = assignment_checks と subtype_correspondence、図は 5 つで流れ図が S1。版の分岐は figs.V3_LAYOUT / V4_LAYOUT）、paper1/v3 = 圧縮の前の版（2026-12-04 に補正の記述と図表を絞った版: Table 1・2 ＋ Fig 1〜3（Fig 3 は樹形図 3 段）、Supplementary は Table S1〜S8・Fig S1〜S4）、paper1/v2 = その前の版（Neuro-Oncology Advances 向けの初版、比較のため残す。2026-12-04 に Neuro-Oncology Advances 向けに図表 6 点: Table 1・2 ＋ Fig 1〜4、Supplementary は Table S1〜S8・Fig S1〜S4）、paper1/v1 = 1 本目の初版（比較のため残す）、paper0/v3・paper0/v4 = 2026-12-03 までの版（凍結））
  # --- paper0/v4（paper0/v4/figures.md 先頭の仕様。出力は paper0/v4/{fig,tables}/。2 本目の出発点）---
  cohort_tumours.py  # Table 1: 腫瘍 × 施設の枚数と患者数（out/cohort_table/table1_counts.csv）
  meningioma_subtype_counts.py  # Table S1: 髄膜腫のサブタイプ別の枚数と患者数
  meningioma_scaffold.py  # Fig 2: 髄膜腫で足場（パッチ / 髄膜腫だけの UMAP / 補正法の比較 / 樹形図 補正なし・GAN・平行移動。out/method_compare_meningioma/）
  tumour_shift_arrows.py  # Fig 3: 12 群の矢印と群ごとの cos（基準は髄膜腫だけのずれ。shift_transfer.py --reference meningioma の出力と groups.csv）
  transfer_structure.py   # Fig 4: 構造が移る（髄膜腫 12 組・グリオーマ 3 組の樹形図、推定元ごとの組の数、鑑別の腫瘍）。transfer_structure_preview.py を 12 組の定義で本番にしたもの
  borrowed_scaling.py  # Fig 5: 倍率を含む補正を借りると何が動くか（観察として示す。a 一覧の表 / b 中心の距離・c 近傍の混ざりの散布図 39 通り / d 群ごとの倍率 / e 倍率を掛ける中心）
  encoder_panels.py  # Fig 6: エンコーダの基礎精度・ずれの向き・組の数・施設差の大きさと借りた後に残る割合
  diagnosis_retrieval.py  # Fig 7: 参照コホートへの診断名の検索（グリオーマ・リンパ腫・転移・SFT の 1 位・5 位以内と誤差線、グリオーマ 3 群の内訳、3 群の混同行列）。誤差線は transfer_uncertainty.py retrieval_tumours
  design_preview.py  # Fig 1 の下書き（プレビュー、登録していない）: 2 施設 × 5 腫瘍の格子（枚数は out/cohort_table/ から）、埋め込みの流れ、「借りる」の模式図（合成の点群）→ {paper.dir}/{version}/fig/_preview_design.*（これまでの出力は paper0/v4/fig）
  shift_mismatch.py  # Fig S1: 腫瘍を食い違わせた対照（5 × 5、基準は髄膜腫だけのずれ）
  combat_recentred.py  # Fig S2: Fig 5 の対照。借りた ComBat の中心を当て先で取り直す（中心の距離・近傍の混ざり）
  estimation_sample_size.py  # Fig S3: ずれの推定に要る枚数（a 髄膜腫の院内 n 枚 → グリオーマに残る施設差、b 6 群の自身の n 枚 対 借りる。out/transfer_sample_size/）
  meningioma_methods.py  # Table S2: 髄膜腫の補正法の比較（全指標、out/method_compare_meningioma/summary.csv）
  sft_cross_site.py  # Table S3: SFT 対 髄膜腫の施設間分類（4 条件、out/nc/binary/。セルの作り方は v3 の performance.py の関数）
  scale_origin_table.py  # Table S4: 倍率を掛ける中心の全数値と分解（out/_diagnostics/scale_origin/）
  ebrains_composition.py  # Table S5: EBRAINS 側の構成を変えた感度（out/shift_transfer/composition.csv、髄膜腫だけのずれとの cos）
  uncertainty_checks.py  # Table S6: 主要な指標の区間、検索の 1 位一致の区間と McNemar、当てはめと評価の分離、SFT と同じ枚数での確認（out/transfer_uncertainty/）
  acquisition_conditions.py  # Table S7: 撮像と標本の条件（out/acquisition/、型番は記録のまま）
  transfer_corrections_all.py  # Supplementary Data 1（CSV だけ）: 借りた補正の全数値（当て先 × 推定元 × 4 法）→ tables/dataS1_*.csv。番号は figs/__init__.py の SUPP_DATA
  # --- paper0/v3 と paper1/v1・v2・v3 で登録される ---
  common.py          # 出力先・共通スタイル・保存
  tissue.py / umap_harmonization.py / shift_geometry.py / classification.py / subtype_structure.py / pathology_checks.py  # 図（内容名）
  umap_held_out.py   # Fig 7a–b（held-out 症例）の描画。pathology_checks.py から呼ぶ（単体では登録しない）
  cohort.py          # 表
  subtype_distance_heatmap.py / sft_distance.py / histotype.py / shift_sample_size.py  # Supplementary の図
  performance.py / histotype_performance.py / method_comparison.py / meanpool_comparison.py / stat6_groups.py  # Supplementary の表
  stat6_separation.py  # Supplementary の表（paper1/v2・v3）: STAT6 を染めた症例の中での SFT 対 髄膜腫（AUC・感度・特異度・PPV・NPV、逆向きの PPV・NPV、STAT6 記載あり対なしの AUC）。out/stat6_within_stained/ を読んで組むだけ
  misassigned_cases.py # Supplementary の図（paper1/v2・v3）: 診断と反対側に割り当てられた院内の症例の組織像。out/misassigned_cases/ を読んで組むだけ（パッチの差し替えは PICK）
  sft_side_histology.py # 本文の図（paper1/v4）: SFT 側に割り当てられた院内の髄膜腫だけを、弱拡大 ＋ パッチ 3 枚で小さく並べる。misassigned_cases の draw() と同じ材料・同じ選び方（Supplementary の図の a・b の左 3 枚）
  sft_separation.py    # 本文の図（paper1/v2・v3）: SFT と髄膜腫の分離と STAT6 の記載（a UMAP 補正なし、b 院内の距離の差を STAT6 の 4 群で、c EBRAINS の距離の差を SFT / Anaplastic / ほかの髄膜腫で。b の印は misassigned_cases の図の段）。既存の出力を読んで数を突き合わせるだけ
  excluded_patient_histology.py  # 本文の図（paper1/v2・v3）: 除外した EBRAINS の 1 患者の 3 枚の UMAP 上の位置と HE（out/excluded_patient/ を読んで組むだけ。パッチの差し替えは PICK）
  subtype_dendrograms.py  # 本文の図（paper1/v3 だけ）: サブタイプの構造。UMAP 3 枚（a–c）と樹形図 3 段（d–f）を補正なし / 平行移動 / ComBat で（見出しの数は髄膜腫の 12 群の数え方）。5 条件の UMAP と指標は umap_harmonization
  subtype_alignment.py # 本文の図（paper1/v2 だけ。v3 では subtype_dendrograms に置き換えた）: サブタイプの構造。UMAP と樹形図を補正なし / 平行移動の 2 条件で（4 条件の樹形図は subtype_structure、5 条件の UMAP は umap_harmonization）
  alt_slides.py        # Supplementary の表（paper1/v2・v3）: 同じ症例の別の HE 標本での距離の差と割り当て（out/alt_slides/slides.csv の 5 症例 19 枚のうち、解析に用いる標本を対応表 slide_override.table で指定している症例を除いた 3 症例 13 枚。症例番号は出さない）
  subtype_structure_checks.py  # Supplementary の表（paper1/v2・v3）: サブタイプの構造の確認（out/review_noa_checks/ を並べるだけ）
  stat6_recorded.py    # Supplementary の表（paper1/v3 だけ。2026-12-04 の表の整理）: STAT6 の記載で分けた院内の標本。群ごとの値 ＋ 2 群を見分ける AUC（stat6_separation と stat6_groups をまとめたもの。補正なし）
  subtype_correspondence.py  # Supplementary の表（paper1/v3 だけ）: 施設をまたいだサブタイプの対応。樹形図の感度分析 ＋ 最も近い群の数と偶然の水準（dendrogram_sensitivity と subtype_structure_checks の中段をまとめたもの）
                       # paper1/v4 の Supplementary の表は 2 つ（assignment_checks = 本文が引く 17 行で、Table 2 から移した補正ありの 4 条件を含む。subtype_correspondence = 全群の 3 行 × 5 条件）。stat6_recorded と sft_side_meningiomas は v4 では登録を外した（v3 用に残す）
                       # paper1/v3 の Supplementary の表は 4 つ（assignment_checks = 割り当ての確認に k 近傍法を入れたもの、stat6_recorded、sft_side_meningiomas、subtype_correspondence）。
                       # knn_performance / stat6_separation / stat6_groups / alt_slides / dendrogram_sensitivity / subtype_structure_checks は v3 では登録を外した（v2 用に残す）
  stat6_positions.py / excluded_patient.py / classification.py  # paper1/v2 では 2026-12-04 に登録を外した（上の 3 つの図に置き換えた。スクリプトは残す）
  cohort_grades.py     # Table 1（paper1/v2・v3）: cohort の表に、記録にある grade の内訳を足したもの（out/robustness_checks/grade_counts.csv）
  assignment_checks.py / sft_side_meningiomas.py / dendrogram_sensitivity.py  # Supplementary の表（paper1/v2・v3）: out/robustness_checks/ を読んで組むだけ
  cohort_flow.py           # 2 コホートの流れ図（paper1/v3 の Supplementary。out/review_noa_v3c_checks/cohort_flow.csv を読んで箱を描くだけ。院内の列はコホートの箱から始め、CSV の上流の行 listed / not_selected は読まない）。paper1/v3 の assignment_checks は、パッチ埋め込みの単純平均の行と、除外した 1 患者を含めた場合の行も同じ出力から足す
  meanpool_geometry.py  # 参考用（登録していない。figs.all では作らない）
  transfer_structure_preview.py  # プレビュー（登録していない）: 転移テストの「対の再構成」樹形図（TITAN、平行移動、段 = Δ の推定元）→ {paper.dir}/{version}/fig/_preview_transfer_structure.*（これまでの出力は paper0/v4/fig）。transfer_correction.py の後に uv run python -m figs.transfer_structure_preview
  slides_asno.py     # ASNO 発表用のスライド（登録していない。16:9・英語、補正なし / GAN / 平行移動の 3 条件だけ、v3 の Fig 2・3・5 と同じ入力を読むだけ）→ {paper.dir}/share/asno/（これまでの出力は paper0/share/asno/）（01 施設差の UMAP、02a/b GAN のパッチと色、03 3 条件の UMAP と施設差、04 対の回復の樹形図、05 まとめ。発表者向けの README.md は手書き）。uv run python -m figs.slides_asno
  all.py             # 自分の出力を掃除してから全部作る
utils/
  loader.py          # load_config / load_data（各スクリプトが共通利用）。環境変数 MENINGIOMA_SFT_CONFIG で別の config を読める（感度分析）
  cohort.py          # 院内の症例の表（cohort.csv）を当てる apply_cohort と、転移テストの埋め込みキャッシュを manifest に揃える align_rows（症例を減らした manifest はキャッシュの行を引く）
  display.py         # 色・順序・略称ヘルパー（ordered_subtypes / subtype_color_map / make_abbrev 等）
```

## 環境構築

```bash
# 依存パッケージのインストール（wsi-toolbox を GitHub から取得）
uv sync

# config.yaml は .gitignore 対象。テンプレートをコピーしてパスなどを設定する
cp config.example.yaml config.yaml
```

## フロー

### 実行順

```bash
uv run python gan.py       # GAN 補正パッチを patch-level embedding に変換して gan/ に書き出し
uv run python macenko.py all             # 色正規化: EBRAINS から目標を推定（fit）→ 目視用 preview → patho2 を正規化してエンコード（run）
uv run python titan.py     # patch-level を slide-level に集約（original / gan の 2 variant）
uv run python titan.py --variants macenko  # macenko variant の slide-level 集約
uv run python centroid.py  # slide-level を施設間で重心補正し centroid variant HDF5 を生成
uv run python combat.py    # ComBat（共変量なし）→ combat/
uv run python combat.py --covariates subtype   # 組織型を共変量にした ComBat → combat_cov/（査読対応の参考。combat/ は触らない）

# 以下は順不同（可視化・評価）
uv run python nc.py             # 施設間分類（最近傍重心法、訓練不要）。combat.py / affine.py の後
uv run python nc.py --aggregator mean   # 同じ分類を平均プーリングの埋め込みで（対照、meanpool.py build の後）。出力は out/meanpool/nc/
uv run python knn.py            # 同じ分類をスライド単位の k 近傍法で（最近傍重心法の対照）。出力は out/knn/binary/
uv run python held_out_case.py  # コホートから除外した held-out スライド（config の held_out）を両施設の SFT / 髄膜腫の重心に当てる症例検討。出力は out/held_out_case/
uv run python stat6_case.py     # patho2 の STAT6 の状態別の記述統計（Supplementary 用）。出力は out/stat6/ と data/patho2/stat6_status.csv。プレビュー図は uv run python -m figs.stat6_preview
uv run python lp.py             # 参考（線形プローブ）
uv run python lp_bootstrap.py   # lp.py の後
uv run python umap_plot.py
uv run python subtype.py
uv run python confusion_mtx.py
uv run python dendrogram.py
uv run python dendrogram_bootstrap.py   # dendrogram.py と独立。Table S2 の区間（患者単位の復元抽出 1,000 回、Table S2 と同じ数え方）。出力は out/dendrogram/pairs_bootstrap.csv
uv run python sft_distance_bar.py
uv run python shift_direction.py
uv run python shift_bio_axes.py     # Δ の生物学的な軸に沿った成分（Fig 4e）。出力は out/shift_bio_axes/
uv run python shift_estimation.py   # 平行移動のシフト推定（症例構成の切り分け・推定に要る例数）。出力は out/shift_estimation/
uv run python shift_composition.py  # 組成を揃えた平行移動（Supplementary の 1 文）。出力は out/shift_composition/
uv run python harmonization.py
uv run python -u meanpool.py all   # 平均プーリングの対照（build は NFS から全パッチ埋め込みを読むので 10〜20 分）
uv run python stain_response.py    # paper_color.py / macenko.py の slide_color.csv と meanpool.py build の後。TITAN と平均プーリングの両方
uv run python dataset.py   # 他スクリプトと独立。任意のタイミングで実行可

# グリオーマ（平行移動 Δ の転移テスト用。髄膜腫+SFT コホートとは別の h5 の木。どちらも既存はスキップするので途中から再開できる）
uv run python -u titan_batch.py --dry-run                  # EBRAINS_embeddings の対象と順番（グリオーマ → 残り）
uv run python -u titan_batch.py                            # 学生が作った CONCH 特徴（3,121 本）に TITAN を書く（約 2 秒/本）
uv run python -u patho2_gliomas_extract.py --dry-run       # 院内の HE 判定の監査（out/patho2_gliomas/slides.csv）
uv run python -u patho2_gliomas_extract.py                 # 院内 A/G/O/L/M の HE 全部を抽出（約 30–45 秒/枚）。--groups A G O で群を、--cases で症例を絞れる
uv run python -u patho2_gliomas_review.py thumbs           # HE 全部のサムネイル（out/patho2_gliomas/review/thumbs/、4 分）
uv run python -u patho2_gliomas_review.py serve            # tmux の担当 window で。http://127.0.0.1:8765/ で代表を選ぶ → data/patho2_gliomas/representatives.csv
uv run python transfer_manifest.py --build-cohort          # 1 回だけ。院内の症例の表（data/patho2_gliomas/cohort.csv、作り直しは --force）
uv run python transfer_manifest.py                         # 代表を選び終えてから。転移テストの全スライド一覧と埋め込みの揃い具合（out/transfer/manifest.csv）
uv run python transfer_correction.py                       # transfer_manifest.py の後。3 法 × 推定元 × 当て先（--encoder prism は PRISM が揃ってから。埋め込みはキャッシュ、--reload で読み直し）
uv run python transfer_rare_target.py                      # 4 エンコーダの transfer_correction.py と shift_transfer.py の後（その出力と突き合わせる、数秒）。髄膜腫だけのずれで SFT を補正（out/transfer/rare_target_*）
uv run python -u prism_extract.py --dry-run                # Virchow → PRISM の対象と状態（manifest の h5_prism）
uv run python -u prism_extract.py                          # tmux の担当 window で。EBRAINS → 院内の順に 2,301 枚（1〜3 分/枚、数日）。--sites / --families で絞れる
uv run python atlas_retrieval.py                           # 参照コホートへの診断名の検索（参照 = EBRAINS 全体、out/atlas/）。埋め込みはキャッシュ（--reload で読み直し）。--min-n で参照のクラスの最小枚数（既定以外は出力名に _min{n}）、--encoder prism は抽出後
uv run python dispersion_ratio.py                          # shift_transfer.py の後。ばらつきの比は腫瘍をまたいで共有されるか（out/dispersion_ratio/、Supplementary 用）
uv run python shift_transfer.py                            # 代表を選び終えてから。Δ の向きの群・科による違い（out/shift_transfer/）。埋め込みはキャッシュ（--reload で読み直し）
uv run python shift_transfer.py --reference meningioma     # v4 Fig 3 用: 基準を髄膜腫だけのずれにした矢印・食い違いの行列・腫瘍どうしの差の軸との cos だけ（out/shift_transfer/reference_meningioma/）
uv run python -u transfer_meanpool.py build                # transfer_manifest.py の後。平均プーリング埋め込みのキャッシュ（out/transfer/embeddings_meanpool.npy。NFS から features を読む）
uv run python shift_transfer.py --encoder meanpool         # 同様に transfer_correction.py / dispersion_ratio.py --encoder meanpool（集約器の対照。出力は meanpool/ か *_meanpool）
uv run python transfer_umap.py                             # transfer_correction.py（埋め込みのキャッシュ）の後。5 科の UMAP（out/transfer_umap/）
uv run python transfer_sample_size.py                      # 同。枚数 n・種類数 k vs 転移の指標（out/transfer_sample_size/。--summary-only で CSV から図だけ）
uv run python transfer_rare_crossover.py                   # 4 エンコーダの transfer_correction.py・transfer_rare_target.py・atlas_retrieval.py の後（その出力と突き合わせる）。自前の n 枚 vs 借りる Δ の交点（約 40 分、Virchow の平均が半分以上、--n-jobs 12）
MENINGIOMA_SFT_CONFIG=$PWD/out/_sensitivity/flagged_excluded/config.yaml uv run python shift_transfer.py   # 感度分析（TITAN）: config.yaml の写しで output_dir を out/_sensitivity/flagged_excluded、patho2_gliomas.exclude_flagged を true にし（主解析のキャッシュは symlink で読むだけ）、transfer_manifest.py → shift_transfer.py → transfer_correction.py → transfer_rare_target.py --encoders titan を同じ環境変数で回す。主解析の out/ は書かない
uv run python transfer_color.py build --workers 4           # transfer_manifest.py の後。全スライドの色（h5 のパッチ画素か元 WSI。NFS を読むので 4 並列まで、途中から再開できる。約 4 時間）
uv run python transfer_color.py analyze                     # build と transfer_correction.py（埋め込みのキャッシュ）の後（out/transfer_color/）
uv run python shift_time.py                                # 論文には出さない。院内の Δ の経年安定性（out/shift_time/、--plot-only で図だけ）
# PRISM 側（prism_extract.py が全部終わってから。順番どおりに）
uv run python transfer_manifest.py                         # 流し直す（prism 列が True になる）
uv run python shift_transfer.py --encoder prism            # --bootstrap patients も。embeddings_prism.npy のキャッシュを作る（out/shift_transfer/prism/）
uv run python dispersion_ratio.py --encoder prism          # *_prism
uv run python transfer_correction.py --encoder prism       # 上 2 本の後（受け入れ確認がその出力を読む）
uv run python atlas_retrieval.py --encoder prism           # --min-n 20 も。参照は PRISM のある 22 診断に縮む
uv run python atlas_retrieval.py --atlas-slides prism      # TITAN を同じ 22 診断の参照で（*_titan_on_prism*）
uv run python transfer_sample_size.py --encoder prism      # 約 20 分（out/transfer_sample_size/prism/）
uv run python -u transfer_meanpool.py build --source virchow --workers 4   # Virchow のパッチ平均（PRISM の集約器の対照）→ embeddings_meanpool_virchow.npy。prism_extract.py の後。4 並列まで、途中から再開できる、約 1.5 時間
uv run python shift_transfer.py --encoder meanpool_virchow # --bootstrap patients も（out/shift_transfer/meanpool_virchow/）
uv run python dispersion_ratio.py --encoder meanpool_virchow   # *_meanpool_virchow
uv run python transfer_correction.py --encoder meanpool_virchow # 上 2 本の後（受け入れ確認がその出力を読む）
uv run python encoder_baseline.py                          # 各 --encoder の transfer_correction.py の後（埋め込みのキャッシュと correction_{encoder}.csv を読むだけ、数秒）。施設内の基礎精度（out/encoder_baseline/）
uv run python encoder_comparison.py                        # 各 --encoder の解析（shift_transfer / transfer_correction / dispersion_ratio / atlas_retrieval（--atlas-slides prism も）/ transfer_sample_size）の後。4 エンコーダの横並び（out/encoder_comparison/）。atlas_retrieval / transfer_sample_size は CONCH の平均・Virchow の平均では回していないので空欄
uv run python encoder_comparison.py --reference meningioma # v4 Fig 6d 用: 施設差の相対的な大きさだけを髄膜腫だけのずれで出し直す（out/encoder_comparison/reference_meningioma/site_gap.csv。ほかの出力は書かない）

# 論文用の図表（上の出力を使う）。出力は paper.dir/{paper.version}/{fig,tables}/（paper.dir の既定は paper1/ = Sync 直下 paper1/ への symlink。paper0/ = 2026-12-03 までの原稿、凍結）、
# ファイル名は番号付き（例 fig3_umap_harmonization.png）。番号は figs/__init__.py だけで決まる
uv run python -m figs.all
uv run python -m figs.umap_harmonization   # 1 つだけ作る場合
# 投稿用（英語版）の図: パネル記号を大文字、図の中の綴りを米国式にして fig_en/（PNG、ファイル名は fig/ と同じ）と submission/fig/（組織像を含む図は 178 mm 幅で 600 dpi の TIFF・LZW・RGB、
# ほかは EPS ＋ 透明度を使う図は PDF も）に出す。表は作らず fig/・tables/ は触らない。仕上がりの幅での最小の文字の大きさをログに出す（figs/common.py の save）
MENINGIOMA_SFT_FIGS=submission uv run python -m figs.all
```


### 前提

- **施設数は 2 つであること**（`site_a` / `site_b` は `config.example.yaml` のプレースホルダ名。実際の施設名に置き換えて使う）。3 施設以上には対応していない。
- 以下が済んでいること。

```
NDPIファイル
  ├─ [wsi_gan] ─────────────→ HDF5 key: cache/{size}/gan/patches   (GAN補正済みパッチ)
  └─ [wsi-toolbox] ─────────→ HDF5 key: {tile_model}/features      (original patch emb)
```
[wsi_gan]: https://github.com/S-murakami1/wsi_gan
[wsi-toolbox]: https://github.com/technoplasm/wsi-toolbox

- CSV と HDF5 は `config.yaml` で指定したパスに置くこと。

```yaml
label:
  site_a:
    label:   path/to/site_a/case_labels.csv
    subtype: path/to/site_a/case_subtypes.csv
    patient: path/to/site_a/case_patients.csv   # 任意（下記）
  site_b:
    label:   path/to/site_b/case_labels.csv
    subtype: path/to/site_b/case_subtypes.csv
embedding:
  site_a:
    original:   path/to/site_a/embedding   # HDF5 ファイル群のディレクトリ
    centroid:   path/to/centroid/site_a    # centroid.py が書き出す先
    gan:        path/to/gan/site_a         # gan.py が書き出す先
    tile_model: conch15_768                # wsi-toolbox のモデル名（HDF5 キーのプレフィックス）
  site_b:
    original:   path/to/site_b/embedding
    centroid:   path/to/centroid/site_b
    gan:        path/to/gan/site_b
    tile_model: conch15_768
```
- `patient`（`case_id,patient_id`）は任意。患者単位のブートストラップ（`lp_bootstrap._load_patients` を使う `nc.py`・`knn.py`・`dendrogram_bootstrap.py`・`robustness_checks.py`・`review_noa_checks.py`・`stat6_within_stained.py`）、Table 1 の患者数（`dataset.py`）、`lp.py` の train/val split に使い、無い施設は 1 症例 = 1 患者とみなす。EBRAINS は 1 患者に複数スライド（再発標本など）があるため必須で、`annotation.csv` の `uuid` 先頭 8 桁（= case_id）→ `pat_id` で作る。院内（patho2）も同じ患者の再発などの標本を含むので指定する（`data/patho2/patients.csv`: case_id, patient_id, source。581 枚・539 患者（2026-12-05 に 4 検体を足した）。病理部門の一覧の氏名と生年月日の照合から作った匿名の対応表、2026-12-04。それより前の出力は院内を 1 症例 = 1 患者として計算している）。
- HDF5 ファイルは **variant ごとに別ディレクトリ**（`embedding.*.original` / `.gan` / `.centroid`）に配置する。3 variant は同じキー `{tile_model}/aggregates/titan/feature` に slide embedding を書くため、同一 HDF5 に共存させられない。

```
original/{case}.h5     ← 前処理ツール ([wsi_gan] / [wsi-toolbox]) の出力
├── cache/{gan.patch_size}/
│   ├── gan/patches       [wsi_gan]      → gan.py が読む
│   └── gan/coordinates   [wsi_gan]      → gan.py が読む
└── {tile_model}/
    ├── features          [wsi-toolbox]  → titan.py が読む
    ├── coordinates       [wsi-toolbox]  → titan.py が読む
    └── aggregates/titan/feature         ← titan.py が書く      → 解析が読む

gan/{case}.h5          ← gan.py + titan.py の出力
└── {tile_model}/
    ├── features                         ← gan.py が書く        → titan.py が読む
    ├── coordinates                      ← gan.py が書く        → titan.py が読む
    └── aggregates/titan/feature         ← titan.py が書く      → 解析が読む

centroid/{case}.h5     ← centroid.py の出力
└── {tile_model}/
    └── aggregates/titan/feature         ← centroid.py が書く   → 解析が読む
```

- `{gan.patch_size}` / `{tile_model}` は config の値に展開される（例: `cache/512/gan/patches`, `conch15_768/features`）

## 概略図

```
┌──────────────────────────────────┐
│  dataset.py                      │
│  subtype CSV → 円グラフ          │
└──────────────────────────────────┘

HDF5: cache/{size}/gan/patches
      │
      ▼
┌──────────────────────────────────────────────────────────┐
│  gan.py  — GAN補正パッチを tile model でエンコード       │
│  → {tile_model}/features  (GAN patch-level embedding)    │
└──────────────────────────────────────────────────────────┘
      │  GAN patch emb            original patch emb
      │                           (wsi-toolbox 済み)
      └───────────────┬───────────────────┘
                      ▼
┌──────────────────────────────────────────────────────────┐
│  titan.py  — TITAN で slide-level にアグリゲート         │
│  {tile_model}/features → {tile_model}/aggregates/titan   │
│  variants: original / gan                                │
└──────────────────────────────────────────────────────────┘
                      │
                      ▼  slide-level embedding (HDF5)
┌──────────────────────────────────────────────────────────┐
│  centroid.py  — 施設間重心補正                           │
│  → 補正済み slide embedding を centroid variant HDF5 に  │
│    書き出し（配置は embedding.*.centroid で指定）        │
│  → PCA 3パネル / シフトノルム棒グラフ / ASW 評価         │
└──────────────────────────────────────────────────────────┘
                      │  (original / centroid / gan)
                      ▼
┌──────────────────────────────────────────────────────────┐
│  lp.py  — Linear Probe 交差データセット評価              │
│  施設 A→B と B→A の双方向 × 3 variant (original /        │
│  centroid / gan) を比較                                  │
│  → confusion_matrix{,_norm}.png / metrics.csv /          │
│    comparison.csv / checkpoints/ / logs/                 │
└──────────────────────────────────────────────────────────┘
                      │
                      ▼  
──── slide-level embedding を使った各種解析 ────────────────
  umap_plot.py          補正前後の UMAP プロット
  subtype.py            サブタイプ別平均ベクトルの UMAP
  confusion_mtx.py      施設間距離行列（補正前後）
  dendrogram.py         施設間距離の樹形図（補正前後）
  sft_distance_bar.py   SFT と各サブタイプ間の距離棒グラフ
  shift_direction.py    群ごとの施設間シフトの向き（全体シフトとの cos、例数を揃えた帰無と比較）
  shift_estimation.py   平行移動のシフト推定（組織型を合わせたシフト Δ* との比較、新施設の部分抽出で推定したときの精度）
  shift_transfer.py     Δ の向きは腫瘍の科を越えて同じか（髄膜腫サブタイプ / SFT / グリオーマ 3 群 / DLBCL / 転移のシフトの cos 行列、ノイズ補正つき）
  harmonization.py      施設差の補正の効き具合（ASW・iLISI / cLISI）
```
