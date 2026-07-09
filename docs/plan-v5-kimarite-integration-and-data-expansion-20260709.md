# v5 決まり手概念導入 + 追加データ拡張 コーディング計画 2026-07-09

この文書は、競艇3連単確率モデル v5 に対する次期改善のコーディング計画書です。
自然言語は日本語、構造はPython風の安定した記述を優先します。

```python
LLMContext(
    document_id="docs/plan-v5-kimarite-integration-and-data-expansion-20260709.md",
    project="競艇3連単確率モデル v5",
    base_model="A6 full_rank/shared Plackett-Luce",
    base_feature_dim=305,
    upstream_docs=[
        "docs/prob-model-v5-seven-venue-validation-llm-context-20260709.md",
        "ボートレースの決まり手と枠番別侵入形態.md",
    ],
    goal=[
        "決まり手(kimarite)概念の特徴量化がtrifecta_log_lossを改善するか検証する",
        "決まり手を導入する場合の重み付け・統合方法を設計する",
        "ウェブから収集可能な追加データ候補を優先度付きで整理する",
    ],
    invariant_inherited=[
        "oddsは確率モデル入力に使わない",
        "120通りの3連単確率を必ず出し、race単位で合計1を維持する",
        "feature_history_policy は v5_asof_default_fixed のまま固定する",
        "場別独立baselineは維持し、全場poolingは未採用",
        "paired race-level bootstrap CI が負側に収まる場合のみ非baseline採用",
    ],
)
```

---

## 1. 背景と現状整理

### 1.1 モデルの現状

- v5はA6 Plackett-Luce (full_rank/shared)、305次元、場別独立baseline。
- 直近の7場検証(2025-08..2025-12)では、環境変数(季節・風・潮汐)候補のうち
  **丸亀 `G2_tide_near_low_gate` のみがCI負側で採用候補**。他6場はbaseline維持。
- これまでの改善軸は **気象・風向・潮汐** に集中しており、
  「レースがどういう力学で決まるか」という **戦型構造(決まり手)** は未導入。

### 1.2 決まり手資料から得られた核心的知見

添付資料「ボートレースの決まり手と枠番別侵入形態」(47レース層化サンプル)の要点:

```python
KimariteEvidence(
    sample="2018-03-21..2026-07-05 の47レース(公式結果ページ準拠)",
    key_findings={
        "勝ち枠×決まり手": "χ²=66.83, p=1.63e-8, Cramér's V=0.688 (非常に強い連関)",
        "1枠勝利": "16/16が逃げ (OR=671.0, Fisher p=1.13e-11)",
        "2枠勝利": "まくり55.6% / 差し33.3% / 逃げ11.1%",
        "3枠勝利": "まくり差し83.3%",
        "4枠勝利": "まくり差し62.5%",
        "3-6枠×まくり差し": "OR=162.27, p=9.61e-9",
        "侵入形態三分類×決まり手": "χ²=10.77, p=0.096, V=0.338 (単独では弱い)",
        "枠→コース遷移": "1-3枠はほぼ元位置維持、変動は4-6枠側(6枠→4-5コース等)",
    },
    caveat=[
        "n=47の観測サンプルであり母集団推定ではない",
        "非枠なり6件は高格付けレースに偏り、深イン不利の一般化は不可",
        "侵入角度の数値は公式テキストに存在せず、Δコース代理変数のみ",
    ],
)
```

### 1.3 最重要の設計上の含意

**決まり手はレース後にしか確定しない事後ラベルである。**
したがって `kimarite` をそのまま入力特徴量にすることはリーク(未来情報混入)であり、
`v5_asof_default_fixed` に違反する。導入経路は次の3つに限定される:

1. **as-of集計特徴量**: 選手・場・コースごとの過去決まり手率(発走前に確定している履歴)
2. **補助タスク(auxiliary task)**: 決まり手を副次目的として同時予測し、表現学習を正則化
3. **潜在構造(latent decomposition)**: 1着確率を決まり手タイプ別に分解し、
   2着・3着の条件付き分布を決まり手タイプに依存させる

このうち3が本質的に3連単に効く理由は、資料の知見が示す通り
**「どの決まり手で1着が決まったか」が2着・3着の並びを強く規定する**からである:

```python
KimariteConditionalStructure(
    hypothesis="決まり手タイプは trifecta の2着・3着分布の潜在クラスとして機能する",
    examples={
        "逃げ": "1着=1コース。2着は2/3コースの差し損ね・壁艇が優勢",
        "まくり(4カド)": "1コースは沈みやすく、まくった艇の外側・後続ダッシュ勢が連に絡む",
        "差し(2コース)": "1コースが2着に残りやすい",
        "まくり差し(3-4)": "内と外の中間が抜け、1コースの3着残りと外連動が混在",
    },
    current_model_gap=(
        "A6 shared PLは stage共通utilityで2着・3着を導出するため、"
        "『1着の決まり方』に応じた2着以降の分布シフトを表現できない"
    ),
)
```

つまり決まり手導入の期待値は、1着確率の改善よりも
**3連単の下位着順構造(条件付き分布)の改善**にある。primary metricが
`trifecta_log_loss` である以上、ここは投資対効果が高い候補。

---

## 2. 決まり手導入は改善するか: 考察

### 2.1 改善が期待できる根拠

| # | 根拠 | 効き方 |
|---|---|---|
| 1 | 勝ち枠×決まり手 V=0.688 の強連関 | 決まり手履歴はコース別勝ちパターンの安定した要約統計になる |
| 2 | 決まり手は選手のスタイル(イン逃げ型/自在型/まくり屋)を反映 | 現在の勝率系特徴では潰れる「同勝率でも戦型が違う」選手を分離 |
| 3 | 場別の決まり手分布差(公式場データにも掲載) | 場別独立baselineと整合的。丸亀=潮、江戸川=風のように「戦型が立つ場」を特定可能 |
| 4 | 2着・3着の条件付き構造(1.3節) | trifecta_log_loss に直接作用する数少ない構造的レバー |
| 5 | 環境変数×決まり手の交互作用 | 追い風=差し有利/向かい風=まくり有利は定説。既存wind_vectorとのゲート交互作用が組める |

### 2.2 改善しない・害になるリスク

| # | リスク | 対策 |
|---|---|---|
| 1 | 決まり手率は勝率・コース別成績と強く相関し、305次元に対する追加情報が小さい | ablation(S3方式 leave-one-in)で純増分を先に測る |
| 2 | 選手×コース×決まり手のセルは希薄(1選手あたり年間数十走) | 経験ベイズ縮約(shrinkage)を必須にする(4.2節) |
| 3 | 事後ラベル由来の集計は as-of 境界を誤るとリークする | feature_store生成時にrace日時未満の履歴のみ集計、既存policyのユニットテストを流用 |
| 4 | 7場検証の教訓: 追加変数の大半はCIが0を跨ぐ | 期待値管理。採用ゲートは既存significance_policyのまま緩めない |
| 5 | 補助タスク・潜在構造は学習の複雑化を招く | Phase順に段階導入し、単純なas-of特徴で効かなければ深追いしない |

### 2.3 結論(事前見立て)

```python
PriorAssessment(
    expectation=(
        "as-of決まり手率の単純追加だけではCIが0を跨ぐ公算が高い"
        "(既存7場検証で環境変数がほぼ全滅した経緯と同じ力学)。"
        "改善の本命は (a) 決まり手×環境ゲートの交互作用と "
        "(b) 決まり手潜在クラスによる下位着順の条件付け。"
    ),
    go_no_go=(
        "Phase 1(集計特徴)で1場でもΔLL改善方向が観測されれば Phase 2/3 へ進む。"
        "全場で悪化方向ならPhase 3(潜在構造)のみ小規模PoCで打ち切り判定。"
    ),
)
```

---

## 3. 特徴量設計

### 3.1 決まり手の元データ

公式「競走成績ダウンロード」(K系ファイル)の各レース行に決まり手テキストが含まれる。
既存feature_store `v5_2014_2025` の元データに決まり手列が既にあるかを最初に確認し、
無ければK系ファイルのパーサ拡張から始める(7.1節 Phase 0)。

```python
KimariteRawSchema(
    per_race=[
        "race_id", "race_date", "venue_code", "race_no",
        "kimarite",           # 逃げ/差し/まくり/まくり差し/抜き/恵まれ
        "entry_order",        # スタート情報の並び 例: '123456'
        "is_entry_fixed",     # 進入固定フラグ
        "winner_regno", "winner_waku", "winner_course",
    ],
    derived_per_boat=[
        "actual_course",      # entry_orderから展開
        "delta_course",       # actual_course - waku (前付け/深イン代理変数)
    ],
)
```

### 3.2 特徴量グループ(既存 DerivedUtilityFeatureGroups への追加)

```python
KimariteFeatureGroups(
    # --- Group K1: 選手×コースの as-of 決まり手プロファイル ---
    racer_course_kimarite_profile=[
        # 対象選手が「今回の進入想定コース」で1着を取ったときの決まり手構成比
        # (rolling window、経験ベイズ縮約後)
        "kmr_nige_rate_course",        # 逃げ率 (コース1でのみ実質意味)
        "kmr_sashi_rate_course",       # 差し率
        "kmr_makuri_rate_course",      # まくり率
        "kmr_makurizashi_rate_course", # まくり差し率
        "kmr_win_rate_course",         # 当該コース1着率(分母の信頼度シグナル)
        "kmr_n_starts_course_log",     # log(1+出走数): 縮約強度の明示入力
    ],

    # --- Group K2: 選手の被決まり手耐性(守備側プロファイル) ---
    racer_defense_profile=[
        "kmr_lost_to_sashi_rate",      # 1コース時に差されて敗れた率
        "kmr_lost_to_makuri_rate",     # 1コース時にまくられて敗れた率
        "kmr_wall_success_rate",       # 3コース時に壁として機能し1着艇が逃げた率(カベ代理)
    ],

    # --- Group K3: 場×コースの決まり手事前分布(場baseline整合) ---
    venue_course_kimarite_prior=[
        "venue_kmr_nige_rate_c1",
        "venue_kmr_makuri_rate_c4",       # カドまくり指標
        "venue_kmr_makurizashi_rate_c345",
        # 場別独立モデルなので場内では定数に近いが、季節・rolling windowで変動する
    ],

    # --- Group K4: 進入変位(枠→コース)の as-of 傾向 ---
    entry_behavior_profile=[
        "entry_delta_course_mean",     # 過去のΔコース平均(前付け癖/外流れ癖)
        "entry_maetsuke_rate",         # Δ<0(内側奪取)率
        "entry_fixed_flag",            # 当該レースが進入固定か(番組表から発走前に既知)
        "entry_expected_course",       # 枠+Δ傾向から推定する想定進入コース
    ],

    # --- Group K5: 決まり手×環境の交互作用ゲート(既存ゲート方式を踏襲) ---
    kimarite_env_interaction=[
        "kmr_makuri_rate_x_wind_perpendicular",   # 向かい風・横風でまくり屋が立つ仮説
        "kmr_sashi_rate_x_wind_parallel",         # 追い風で差し有利の定説
        "kmr_nige_rate_x_near_low_tide",          # 丸亀G2ゲートとの複合(採用候補場のみ)
        "kmr_makuri_rate_x_roughness",
    ],
)
```

設計方針:

- **K1/K2が主役、K3は場モデルの季節変動吸収、K4は進入不確実性の入力化、K5は本命の交互作用。**
- 1グループあたり4〜6次元に抑え、既存の「小さなグループを場別にsweepする」運用に合わせる。
- `entry_expected_course` は既存 `start_uncertainty` (大村でテスト済み)と役割が近いため、
  共線性チェックの上でどちらかに寄せる。

### 3.3 リーク防止仕様

```python
AsOfPolicy(
    rule="race_datetime 未満に確定した決まり手履歴のみ集計対象",
    window_months=[12, 24],            # 既存 latest24 と揃える。12は感度分析
    exclusion=[
        "当該レース自身",
        "同日同節の未来レース",
    ],
    test=(
        "feature_store生成テストに『2025-08のレース行は2025-08以降の"
        "決まり手を一切参照しない』assertion を追加"
    ),
)
```

---

## 4. 重み付け・統合方法

「どういった重さで追加するか」への回答。3層で制御する。

### 4.1 層1: 特徴量内部の重み = 経験ベイズ縮約

選手×コース×決まり手のセルは希薄なので、生の比率ではなく縮約推定量を入力にする:

```python
def shrunk_kimarite_rate(k_racer, n_racer, prior_rate, alpha):
    """
    k_racer: 当該選手・当該コースでの該当決まり手勝利数 (as-of)
    n_racer: 同・1着総数 (as-of)
    prior_rate: 場×コースの決まり手事前分布 (Group K3 と同じ集計、または全国値)
    alpha: 事前の擬似観測数 (sweep対象: {5, 10, 20})
    """
    return (k_racer + alpha * prior_rate) / (n_racer + alpha)
```

- `alpha` が実質的な「個人情報 vs 場・コース事前分布」の重みであり、
  既存のcalibration/decay sweepと同列のハイパーパラメータとして場別にsweepする。
- 出走数が少ない選手は自動的に場事前分布へ吸収され、ノイズ増幅を防ぐ。

### 4.2 層2: モデル内の重み = 既存sweep機構への乗せ方

新規に重み機構を発明せず、**7場検証で確立済みのプロトコルをそのまま使う**:

```python
IntegrationPlan(
    mechanism="DerivedUtilityFeatureGroups への追加グループとして sweetspot_sweep に投入",
    l2="既存 l2=1 を継承。K系グループのみ強めのl2({1,3,10})も感度分析",
    calibration_sweep=[1, 3, 6],       # 既存踏襲
    decay_sweep=["none", 12, 48],      # 既存踏襲
    shrinkage_alpha_sweep=[5, 10, 20], # 4.1節の縮約強度
    variant_naming=[
        "KM1_racer_profile_only",          # K1のみ
        "KM2_racer_plus_defense",          # K1+K2
        "KM3_entry_behavior",              # K4のみ
        "KM4_env_interaction",             # K1+K5 (場採用済みゲートと複合)
        "KM5_full_kimarite",               # K1+K2+K3+K4+K5
    ],
    venue_priority=[
        # 検証コスト削減のため全場一斉ではなく、示唆の強い場から
        "15_marugame",   # 唯一の非baseline採用場。K5のtideゲート複合を検証
        "03_edogawa",    # 風・潮が複雑=戦型分岐が大きい仮説
        "14_naruto",     # N1が改善方向だった場。wind×kimariteの複合余地
        "24_omura",      # イン天国=逃げ率極端。K3事前分布の効果が読みやすい
    ],
)
```

### 4.3 層3: 構造的な重み = 補助タスク・潜在クラス(Phase 3のみ)

Phase 1/2で信号が確認できた場合の発展形:

```python
AuxiliaryTaskDesign(
    target="1着艇の決まり手カテゴリ(6値、実務上は逃げ/差し/まくり/まくり差し/その他の5値)",
    loss="L_total = L_trifecta + lambda_kmr * L_kimarite_ce",
    lambda_kmr_sweep=[0.05, 0.1, 0.3],
    note=(
        "lambdaが決まり手情報の学習上の重み。0.1を初期値とし、"
        "trifecta_log_lossを一切悪化させない範囲でのみ許容"
    ),
)

LatentKimariteDecomposition(
    idea=(
        "P(order) = Σ_k P(kimarite=k | winner, context) * P(2nd,3rd | winner, kimarite=k) "
        "の形で下位着順を決まり手潜在クラスで条件付ける"
    ),
    caution=(
        "P4b stage_course_bias が not_recommended_yet とされた経緯と同様、"
        "stage構造の変更は過学習・確率整合性リスクが高い。"
        "120通り合計1の不変条件を満たすことを最初に単体テストで保証する"
    ),
    gate="Phase 1/2 で少なくとも1場のCIが負側に入った場合のみ着手",
)
```

---

## 5. 検証計画

```python
ValidationPlan(
    protocol="既存7場検証と完全同一",
    train_window_months=24,
    test_months=["2025-08", "2025-09", "2025-10", "2025-11", "2025-12"],
    primary_metric="trifecta_log_loss",
    significance="paired race-level bootstrap CI 負側のみ採用",
    diagnostics=[
        "top1/top3 log_loss (副次)",
        "決まり手別サブグループLL: 逃げ決着レース vs 非逃げ決着レースでのΔLL分解",
        "  → 非逃げ決着レースでの改善が大きければ1.3節の仮説を支持",
        "コース別1着calibrationカーブ(K1が1着側だけ動かしていないかの確認)",
    ],
    ablation="S3 leave-one-in 方式でK1..K5を単独投入し純増分を測る",
    integrity_check="全variantで120通り出力と確率合計1のassertionを通過させる",
)
```

採用判定フロー:

```mermaid
flowchart TD
    A[Phase 0: K系パーサ+決まり手テーブル整備] --> B[Phase 1: KM1-KM3 を優先4場でsweep]
    B --> C{どこかの場で改善方向?}
    C -- No --> Z[打ち切り: 決まり手は診断用途に留める]
    C -- Yes --> D[Phase 2: KM4/KM5 交互作用+alpha sweep]
    D --> E{CI負側の場あり?}
    E -- Yes --> F[candidate registryへ正式化]
    E -- No --> G{改善方向は再現?}
    G -- Yes --> H[Phase 3: 補助タスク/潜在クラスPoC]
    G -- No --> Z
```

---

## 6. 追加データ候補(ウェブ収集可能な範囲)

決まり手以外で精度改善に寄与しうるデータの棚卸し。
**リーク安全性(発走前に確定するか)** と **取得コスト** で優先度付けした。

### 6.1 優先度A: 高価値・取得容易・リーク安全

| データ | 内容 | 取得元 | 期待される効き方 |
|---|---|---|---|
| 直前情報: 展示タイム | 周回展示のラップ・展示タイム | 公式「直前情報」ページ | 当日のモーター実勢。モーター2連率より鮮度が高い |
| 直前情報: スタート展示 | 展示進入コース・展示ST | 同上 | `entry_expected_course`(K4)の実測版。進入予測を大幅に強化 |
| 直前情報: チルト角度 | 各艇のチルト設定 | 同上 | チルト跳ね=まくり志向のシグナル。決まり手特徴と相乗 |
| 部品交換情報 | ピストン・リング等の交換 | 公式直前情報/番組表 | モーター調整の転換点検出 |
| 選手体重・調整重量 | 当日体重 | 公式直前情報 | 軽量=行き足有利の微小シグナル |
| F/L・平均ST | フライング/出遅れ数、コース別平均ST | 公式番組表・期別成績 | `start_uncertainty`の精緻化。既にあれば拡充 |

### 6.2 優先度B: 価値あり・取得または設計コスト中

| データ | 内容 | 取得元 | 備考 |
|---|---|---|---|
| 期別成績ファイル(ファン手帳データ) | 全選手のコース別成績・決まり手率の半期集計 | 公式「レーサー期別成績ダウンロード」 | K1特徴の公式集計版。自前as-of集計とのクロスチェックにも使える |
| 節間成績 | 当節のレース別着順・ST | 公式結果ページ(節単位) | 「節の中で仕上がってきた」動的シグナル。as-of集計の粒度を日次→レース次に |
| 進入固定戦フラグ | 番組表の進入固定明示 | 公式番組表(B系ファイル) | K4の`entry_fixed_flag`。番組表由来なので完全に発走前確定 |
| モーター履歴の縦持ち | モーター番号×節ごとの成績履歴 | K系/B系ファイルから自前構築 | モーター2連率(点)を履歴(線)にする。整備巧者との交互作用 |
| 気象の高分解能化 | アメダス10分値・風向の細粒度 | 気象庁 | 既存wind_vectorの入力品質改善。新規性は低いが堅実 |

### 6.3 優先度C: 検討価値はあるが慎重に

| データ | 内容 | 懸念 |
|---|---|---|
| 艇国データバンク等の集計値 | 選手別・場別の加工済み統計 | 独自集計のため定義が公式と非互換。robots/規約確認必須。自前集計で代替可能なら不要 |
| SNS・予想サイトのテキスト | 現地情報・調整評 | ノイズ大、as-of保証が困難。オッズ歪み検出側では将来価値あり |
| リプレイ映像の画像解析 | 進入深さ・角度の定量化 | 資料2が指摘する「侵入角度の数値化」の本丸だが、コスト極大。Phase外 |
| オッズ時系列 | 締切前オッズの推移 | **確率モデルへは不変条件で禁止**。ただし後段のオッズ歪み検出モデル用に**収集だけは今から開始する価値が高い**(蓄積に時間がかかるため) |

### 6.4 データ収集の実務メモ

```python
DataAcquisitionNotes(
    official_download=(
        "競走成績・番組表のLZH日次ファイルは公式ダウンロード導線が現存。"
        "旧『競走成績閲覧』は2025-03-05終了のため、日次LZH取得+解凍+固定長パースの"
        "パイプラインを整備する(資料2が到達できなかった全件取り込みに相当)"
    ),
    chokuzen_scraping=(
        "直前情報(展示タイム・展示進入・チルト・部品交換)はダウンロード提供が無く、"
        "公式ページのスクレイピングが必要。取得時刻をレコードに刻印し、"
        "as-of検証可能にする。robots.txtとアクセス間隔に配慮"
    ),
    storage=(
        "feature_store v5 と同形式で data/raw/kimarite/, data/raw/chokuzen/ を新設。"
        "生データとas-of集計を分離し、集計ロジックの再現性を担保"
    ),
)
```

---

## 7. 実装フェーズとタスク分解

### Phase 0: データ基盤(見積: 中)

```python
Phase0_Tasks(
    tasks=[
        "T0.1 既存feature_store元データに決まり手・進入順列が存在するか調査",
        "T0.2 (無ければ) K系ファイルパーサに kimarite / entry_order / entry_fixed 抽出を追加",
        "T0.3 2014-2025 全期間の決まり手テーブルを構築(3.1節スキーマ)",
        "T0.4 資料2の47レースサンプルと突合し、パース正確性を検証",
        "T0.5 記述統計レポート: 場別・コース別・季節別の決まり手分布(資料2の全件版)",
    ],
    deliverable="data/kimarite/kimarite_race_level.parquet + 記述統計レポートmd",
    exit_criteria="47レースサンプルとの突合一致率100%(欠場等の定義差を除く)",
)
```

### Phase 1: as-of集計特徴とベースライン検証(見積: 中)

```python
Phase1_Tasks(
    tasks=[
        "T1.1 K1/K2/K3/K4 のas-of集計を feature_store 生成に追加(リーク防止テスト込み)",
        "T1.2 経験ベイズ縮約(alpha sweep)の実装",
        "T1.3 sweep spec作成: v5_trifecta_{venue}_kimarite_gate_2025.yaml (優先4場)",
        "T1.4 KM1-KM3 variantを既存プロトコルで検証",
        "T1.5 決まり手別サブグループLL分解の診断スクリプト",
    ],
    deliverable="revalidation_report_ja.md (優先4場分)",
    exit_criteria="5章のGo/No-Go判定材料が揃うこと",
)
```

### Phase 2: 環境交互作用と全場展開(見積: 中〜大、Phase 1 Go時のみ)

```python
Phase2_Tasks(
    tasks=[
        "T2.1 KM4/KM5(決まり手×wind/tideゲート)variantの追加",
        "T2.2 丸亀G2採用ゲートとの複合検証(採用済み非baselineとの共存確認)",
        "T2.3 残り3場(桐生・蒲郡・若松)への展開",
        "T2.4 candidate registry正式化(CI負側通過場のみ)",
    ],
)
```

### Phase 3: 構造的導入PoC(見積: 大、Phase 2で強い信号がある場合のみ)

```python
Phase3_Tasks(
    tasks=[
        "T3.1 補助タスク(決まり手分類)付き学習のPoC。lambda sweep",
        "T3.2 決まり手潜在クラスによる下位着順条件付けのPoC",
        "T3.3 確率整合性(120通り合計1)の単体テストを最初に整備",
    ],
    warning="P4b見送りと同じ判断基準を適用。単純特徴で足りるなら着手しない",
)
```

### Phase 4(並行): 追加データ収集基盤(見積: 中)

```python
Phase4_Tasks(
    tasks=[
        "T4.1 直前情報スクレイパ(展示タイム・展示進入・チルト・部品交換)の実装と日次運用",
        "T4.2 オッズ時系列の収集開始(確率モデルには入れない。歪み検出モデル用の先行蓄積)",
        "T4.3 期別成績ファイルの取り込みとK1特徴のクロスチェック",
    ],
    note="T4.1/T4.2は蓄積期間が価値なので、モデル検証と独立に早期着手を推奨",
)
```

---

## 8. リスクと不変条件

```python
RiskRegister(
    r1=Risk(
        name="as-ofリーク",
        mitigation="3.3節のassertion + 既存feature_history_policyテストの流用",
    ),
    r2=Risk(
        name="希薄セルのノイズ増幅",
        mitigation="経験ベイズ縮約を必須化。alpha=0(生比率)はsweepに含めない",
    ),
    r3=Risk(
        name="既存305次元との共線性で改善が見えない",
        mitigation="S3 leave-one-in ablationで純増分を先に確認",
    ),
    r4=Risk(
        name="多重検定によるまぐれ採用",
        mitigation="significance_policy(CI負側)を堅持。variant数もKM1-KM5の5系統に制限",
    ),
    r5=Risk(
        name="直前情報スクレイピングの運用負荷・仕様変更",
        mitigation="取得失敗時は特徴を欠損許容にし、モデルは決まり手系と独立に劣化耐性を持たせる",
    ),
    invariants_restated=[
        "oddsは確率モデル入力に使わない(オッズ収集は歪み検出モデル用の別系統)",
        "120通り・合計1の確率整合性",
        "場別独立baseline維持",
        "feature_history_policy = v5_asof_default_fixed",
    ],
)
```

---

## 9. 要約

1. **決まり手は導入価値あり、ただし事後ラベルなので導入経路はas-of集計・補助タスク・潜在構造の3つに限る。**
   本命は「決まり手が2着・3着構造を規定する」性質を使った3連単条件付き分布の改善。
2. **重み付けは3層構造**: (a) 経験ベイズ縮約alpha(個人vs場事前分布の重み)、
   (b) 既存sweep機構(l2/calibration/decay)への同列投入、(c) 補助損失lambda(Phase 3のみ)。
   新しい重み機構は発明せず、7場検証で確立したCI採用ゲートを堅持する。
3. **追加データの本命は公式「直前情報」**(展示タイム・スタート展示進入・チルト・部品交換)。
   進入予測(K4)と決まり手プロファイル(K1)を実測で裏打ちできる唯一の発走前データ。
   オッズ時系列は確率モデルには入れないが、後段の歪み検出モデル用に**収集だけ即時開始**を推奨。
