# Meningioma_SFT

髄膜腫と孤在性線維性腫瘍（SFT）の WSI を、病理基盤モデル（CONCH v1.5 → TITAN）のスライド埋め込みで
解析し、施設差（院内 `patho2` と公開データ `ebrains`）の形と補正を調べる。学生（山田）の研究を ken が
引き取って論文化している（2026-10〜）。

## 単一情報源

- 構成・実行順: `README.md`
- 原稿の置き場と約束: `paper1/README.md`
- 図表の構成（Fig / Table ごとの主張・パネル・数値・状態）: `paper1/v4/figures.md`
- 論文の骨組み（段落ごとの要素）と未決の一覧: `paper1/v4/outline.md`（v3 までの経緯と NOA の枠、BTP に出し直す手順は `paper1/v3/outline.md`）
- 解析の判断の記録（試したこと・数字・決めたこと）: `paper1/decisions.md`
- `paper0/` は 2026-12-03 までの原稿と記録（凍結。v1〜v4、decisions.md）。
- 別論文の種: `out/ideas/`

## データ

- `data`・`out`・`paper0`・`paper1` は `~/Sync/Projects/Meningioma_SFT/{data,out,paper0,paper1}` への symlink（git 管理外、Syncthing 同期）。原稿は `paper1/`（1 本目: 髄膜腫と SFT。現行は v4。v3 は圧縮の前の版（2026-12-05 の模擬査読を受けた版）、v2 は Neuro-Oncology Advances 向けの初版、v1 は初版で、比較のため残す）。`paper0/` は 2026-12-03 までの原稿（凍結。それまでの `paper/` を改名）。図表の出力先は config の `paper.dir` / `paper.version`（既定 paper1 / v4）。
- 入力の original h5 は NFS（`/mnt/server42/個人用/山田/...`）への symlink。**NFS 上の既存ファイルは上書き・削除・リネームしない。** 新規作成が要るときは ken に確認。
- **解析が読む院内の original は `data/patho2/embedding_cohort/`**（config の `embedding.patho2.original`）。`slide_override.py link` が張る symlink の集まりで、NFS の original h5（`data/patho2/embedding`）と、採用スライドを差し替えた症例の h5 を束ねる。差し替えの対応表は `data/patho2/slide_overrides.csv` の 1 か所（case_id, wsi_path, note）。差し替え先の h5（パッチ画素つき、数 GB）は `~/.local/share/meningioma_sft/slide_overrides/`（Sync の外）、埋め込みだけの写しが `data/patho2/slide_overrides/`。差し替えたら `slide_override.py` の docstring の順に作り直す。
- **院内コホートは 581 枚**（2026-12-05）。学生のコホート 577 枚に、全スライド画像があるのに入っていなかった髄膜腫の 4 検体を足した（ken の決定。経緯は `paper1/decisions.md`、原稿には書かない）。足した検体は NFS に h5 もラベルも無いので、標本は `data/patho2/slide_overrides.csv`（`slide_override.py` が h5 を作る）、ラベルは Sync 側の写し `data/patho2/label_cohort/case_{labels,subtypes}_n581.csv`（config の `label.patho2`。NFS の `data/patho2/label/` の 577 行 ＋ 4 行）、患者・年齢と性別・症例の表は `data/patho2/patients.csv`・`data/patho2/demographics.csv`・`paper1/patho2_cases.xlsx` に行がある。倍率の表 `out/acquisition/slide_metadata.csv` にも行を足してある。
- 院内の STAT6 の状態は、報告書から読んだ値（NFS の `__archive/all_cases_updated_n1721.csv`、読むだけ）に、標本の見直しの対応表 `data/patho2/stat6_review.csv`（case_id, stat6_nuclear, source, note）を上書きして決める（`stat6_case.py`）。source は slide review（診断時に染めた標本を見直した）か same patient（その標本に STAT6 は無いが、同じ患者の別の標本が核陽性）。院内の SFT は 22 枚とも SFT_STAT6pos で、図表では 1 群（2026-12-04）。見直しを足したら `stat6_case.py` → `stat6_within_stained.py` → `figs.all` の順に作り直す。
- 生成物（`centroid` / `gan` / `combat` / `affine_*` の h5、`out/`）は Sync 側の実体。
- `config.yaml` は git 管理外。新しい設定キーは `config.example.yaml` にも足す。

## 解析の約束

- **院内の髄膜腫の grade は、病理報告書の記載があればその値、無ければ診断名から定める**（Chordoid 2、Rhabdoid 3 など。規則は `utils/grade.py` の 1 か所。NOS で記載も無いものは不明。ken 2026-12-05）。**Atypical と Anaplastic は、報告書の記載によらず診断名の grade（2、3）**（ken 2026-12-17）。記録のまま出して表に「記載なし」を並べ、脚注で言い訳する形にしない。SFT は補わない。記載のままの数（`out/robustness_checks/grade_counts.csv`）は paper1/v3 以前の表だけが使う。

- **評価は最近傍重心法（`nc.py`、訓練不要）に統一。** 線形プローブ（`lp.py`）は参考扱い（数字は decisions.md）。
- 補正の表示名とコード上の名前: 平行移動 = `centroid`、相似変換 = `affine_free`（正しい倍率・参考 = `affine_oracle`）、ComBat = `combat`、GAN = `gan`、色正規化（Macenko）= `macenko`。**表示名は `utils/display.py` の 1 か所**、コード上の名前・出力パスは変えない。
- 条件の集合と並び: `utils/display.py` の `CONDITIONS_FULL`（補正なし → GAN → ComBat → 平行移動。樹形図・分類など）、`CONDITIONS_FIG3`（FULL ＋ Macenko、UMAP と補正の比較の図だけ。並びは 補正なし → Macenko → GAN → ComBat → 平行移動）、`CONDITIONS_CORE`、Supplementary 用は `CONDITIONS_SUPP*`（FIG3 に相似変換を足す）。Macenko は組織像と色の図の色の分布にも 4 群目として出す。図の番号は版ごとに変わるので、`figs/__init__.py` の登録表と各版の `figures.md` を見る。
- 画像レベルの補正は 2 つ（GAN・Macenko）とも patho2 → EBRAINS の向きだけ。Macenko の目標は EBRAINS 全スライドから推定した 1 組（`out/macenko/target.npz`）で、スライドごとには合わせない。
- スライドエンコーダは TITAN のみ。集約器の対照として CONCH パッチ埋め込みの単純平均（`meanpool.py`、`data/{site}/meanpool/{variant}/`、`load_data(..., aggregator="mean")`）を Supplementary の表だけに出す（幾何の数値は Results 本文）。本文の図表は TITAN。paper1/v2 以後では 2026-12-04 にこの表（`meanpool_comparison`）と施設差の解析の図表を登録から外した（2 本目に回す。`figs/__init__.py` の `P1_V2_UNREGISTERED`）。paper1/v3 では、パッチ埋め込みの単純平均での SFT 対 髄膜腫の判定（`nc.py --aggregator mean` → `out/meanpool/nc/binary/`）だけを Supplementary Table S1 の行と本文の 1 文に出す（査読者役が毎回求めたため、2026-12-04）。採用スライドを差し替えたら `meanpool.py build` と `nc.py --aggregator mean` も流し直す。
- 施設 `ebrains` が基準（reference、補正しない側）。GAN は patho2 → EBRAINS の向きだけを使う（元コード: https://github.com/S-murakami1/wsi_gan、その設定のまま）。
- 乱数は固定（seed 42）、学習は決定的。患者単位で分割・復元抽出する（config の `label.<site>.patient`。EBRAINS は `data/ebrains/patients.csv`、patho2 は `data/patho2/patients.csv`）。**patho2 は 1 症例 = 1 患者ではない**: 581 枚は 539 患者の標本で、同じ患者の再発などの検体が別の病理番号で入っている（SFT は 22 枚・16 患者）。対応表は病理部門の一覧の氏名と生年月日の照合から作った匿名の番号（2026-12-04。作り方と限界は `paper1/decisions.md`）。氏名入りの一覧は repo にも Sync にも置かない。原稿では院内も「枚（標本）と患者」で書く。

## 図表

- 論文用の図表は `figs/` が作る。**ファイル名は内容名**（`figs/umap_harmonization.py` 等）、**番号は `figs/__init__.py` の `MAIN` / `TABLES` / `SUPP` / `SUPP_TABLES` だけで決まる**。`uv run python -m figs.all` で全部作り直す。
- 解析スクリプトが `out/` に CSV 等を出し、`figs/` は読んで組むだけ（重い計算をしない）。
- 本番に入れるか未定のものは**プレビュー**（`_preview_` で始まる名前、`figs/*_preview.py`）。使わないものは ken が `_unused/` に移す。**`_unused` を根拠として参照しない**（参照するのは「使わない」と明示するときだけ）。根拠に使う結果は解析の出力（`out/<解析>/`）に置く。
- 図を変えたら Read で目視し、変えていないはずの図表はハッシュで不変を確認する。

## 書き方

- 原稿は日本語・pandoc markdown。主張は控えめに（「平行移動で十分」「補正どうしの差は決定的でない」）。
- 投稿先の候補から Scientific Reports は外す（ken の希望）。
- 限界に書くのは、研究の設計から来る、結論の及ぶ範囲の制約だけ（ken 2026-12-05）。自分たちの手続きの不確かさの告白や憶測（「〜がありうる」）、査読への先回りの但し書き、結果の繰り返しは書かない。事実は方法か Supplementary Methods に書く。院内コホートは「教室がルーチンで行っている脳腫瘍レビューに上がった検体のうち、期間中に髄膜腫または SFT と診断されたもの」とだけ書き、網羅・漏れ・分母には触れない。
- Supplementary は、本文が引くものと再現に要る設定だけ（ken 2026-12-05）。Methods と Results の合計は本文より短く。本文の主張に要る数字は本文に置く。
- 1 本目（paper1/v4）の投稿先の第 1 候補は Neuro-Oncology Advances、だめなら Brain Tumor Pathology（ken 決定 2026-12-04）。本文の `<!-- NOA:begin to-supp -->` / `<!-- NOA:begin drop -->` 〜 `<!-- NOA:end -->` は、BTP に出し直すときに Supplementary に戻す・削る部分の印（`paper1/v4/assemble.py --target btp` で印を除いた字数。手順は `paper1/v3/outline.md`）。NOA 向けに本文へ足すときは同じ印で挟む。

## git

- このリポジトリは commit / push してよい（ken 了承済み）。`git add` は明示パスのみ。
- 依存の wsi-toolbox は GitHub の commit を `uv.lock` で固定。wsi-toolbox 側のバージョンは上げない（bump は ken がリリース時に行う）。
