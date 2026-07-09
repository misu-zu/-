# v5 直前情報 × 決まり手 データ追加 詳細設計 2026-07-09

この文書は、上位計画書
`docs/plan-v5-kimarite-integration-and-data-expansion-20260709.md`
のうち、次の2ファクターに絞って**データ追加方針を詳細化した設計書**です。

- **ファクターA: 直前情報(beforeinfo)の処理追加**
- **ファクターB: 分布精度向上を目的とした決まり手(kimarite)情報の追加**

自然言語は日本語、構造はPython風の安定した記述を優先します。

```python
LLMContext(
    document_id="docs/design-v5-chokuzen-and-kimarite-data-integration-20260709.md",
    parent_plan="docs/plan-v5-kimarite-integration-and-data-expansion-20260709.md",
    project="競艇3連単確率モデル v5",
    base_model="A6 full_rank/shared Plackett-Luce",
    base_feature_dim=305,
    scope=[
        "FactorA: 直前情報の取得・正規化・特徴量化・as-of統合",
        "FactorB: 決まり手のas-of特徴量化と3連単分布(2着・3着構造)への作用設計",
        "A×B結合: スタート展示進入 → 想定コース → 条件付き決まり手プロファイル",
    ],
    invariant_inherited=[
        "oddsは確率モデル入力に使わない",
        "120通りの3連単確率を必ず出し、race単位で合計1を維持する",
        "feature_history_policy は v5_asof_default_fixed のまま固定する",
        "場別独立baselineは維持する",
        "paired race-level bootstrap CI が負側に収まる場合のみ非baseline採用",
    ],
)
```

---

## 0. 実地調査で確定した前提(2026-07-09 検証済み)

設計に先立ち、公式サイトの直前情報ページを実際に取得して構造を確認した。

```python
EmpiricalFindings(
    probe_date="2026-07-09",
    endpoint="https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={R}&jcd={JCD}&hd={YYYYMMDD}",
    historical_availability={
        "2014-05": "スタブページ(約13KB)。データなし",
        "2015-06": "スタブページ。データなし",
        "2016-06": "スタブページ。データなし",
        "2017-01": "フルページ(約48KB)。スタート展示テーブルあり",
        "2018-03..2026-07": "フルページ。全フィールド確認済み",
    },
    confirmed_fields=[
        "体重", "展示タイム", "チルト", "プロペラ", "部品交換",
        "前走成績", "調整重量",
        "スタート展示(コース / 並び / ST)",
        "気象実測(風速 / 波高 / 水温 ほか)",
    ],
    implication=[
        "直前情報のヒストリカル収集は 2017-01 以降が現実的な下限",
        "feature_store v5_2014_2025 のうち 2014-2016 は直前情報特徴が構造的に欠損する",
        "→ 欠損許容設計(2.6節)が必須。訓練窓24ヶ月なら2019年以降の検証には影響なし",
    ],
)
```

**この可用性境界が本設計全体の第一制約である。**
既存の検証窓(train 24ヶ月 + test 2025-08..2025-12)は2023-08以降のデータしか
使わないため、直前情報は検証プロトコルに対しフル可用。一方、feature_store全体
(2014-2025)を再生成する際は2014-2016が欠損する点をスキーマで明示する。

---

## 1. 全体アーキテクチャ

2ファクターは独立に追加するのではなく、**「進入の解像度」を共通の背骨にして結合する**。

```mermaid
flowchart LR
    subgraph FactorA[ファクターA: 直前情報]
        A1[beforeinfoスクレイパ] --> A2[raw HTML保管]
        A2 --> A3[パース+正規化]
        A3 --> A4[chokuzen_race_level.parquet]
    end
    subgraph FactorB[ファクターB: 決まり手]
        B1[K系競走成績パーサ拡張] --> B2[kimarite_race_level.parquet]
        B2 --> B3[as-of集計+経験ベイズ縮約]
    end
    A4 --> C1[展示ベース想定コース s_hat]
    B3 --> C2[選手×コース 決まり手プロファイル]
    C1 --> D[A×B結合特徴:<br/>想定コースで引く条件付きプロファイル]
    C2 --> D
    A4 --> E[A单独特徴群 C1-C5]
    B3 --> F[B単独特徴群 K1-K5]
    E --> G[sweetspot_sweep 既存プロトコル]
    F --> G
    D --> G
    G --> H[trifecta_log_loss + CI採用ゲート]
```

設計原理:

```python
DesignPrinciples(
    p1="生データと集計を分離: raw保管 → 正規化テーブル → as-of特徴の3層。再現性担保",
    p2="欠損を一級市民として扱う: 直前情報は取得失敗・歴史欠損が構造的に起こる",
    p3="既存sweep/採用ゲートに同列投入: 新しい学習機構は作らない(Phase 3を除く)",
    p4="A×Bの結合点は『想定進入コース』: 展示進入(実測)が枠ベース推定を上書きする",
    p5="決まり手の最終目標は1着精度ではなく3連単の下位着順分布(2着・3着構造)の改善",
)
```

---

## 2. ファクターA: 直前情報の処理追加

### 2.1 データソースと取得設計

```python
ChokuzenAcquisition(
    source=DataSource(
        name="公式 beforeinfo ページ",
        url_template="https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd}&hd={yyyymmdd}",
        coverage="2017-01以降(0節の実地調査で確定)",
        volume_estimate="24場 × 平均約半数開催 × 12R ≈ 約140-170レース/日 ≈ 年間5-6万ページ",
    ),
    modes={
        # 2つの取得モードを最初から分離して実装する
        "backfill": AcquisitionMode(
            purpose="2017-01..現在 のヒストリカル一括取得",
            rate_limit="1req/2-3秒 + ジッター。日次深夜帯に分散実行",
            duration_estimate="約50万ページ ÷ 30k/日 ≈ 3週間程度",
            note="robots.txt準拠、失敗時は指数バックオフ+リトライキュー",
        ),
        "daily": AcquisitionMode(
            purpose="当日運用。締切前の鮮度が価値",
            trigger="各レース発走予定時刻の約15-20分前(直前情報確定後)",
            fallback="取得失敗レースは特徴欠損として処理(2.6節)。予測は継続",
        ),
    },
    raw_storage=RawStorage(
        path="data/raw/chokuzen/{yyyy}/{yyyymmdd}/{jcd}_{rno}.html",
        policy="HTML原文をそのまま保管。パーサ改修時に再パース可能にする",
        metadata="取得UTC時刻・HTTPステータス・ページサイズをmanifest.jsonlに刻印",
    ),
)
```

取得時刻の刻印が重要な理由: **直前情報は発走前に段階的に埋まる**
(展示→展示タイム→チルト確定の順)。as-of検証では「予測時点で本当に見えていたか」を
取得時刻で証明できる形にしておく。バックフィル分は「発走後の完全版」なので、
`is_complete_version=True` フラグで当日取得分と区別する。

### 2.2 正規化スキーマ

```python
ChokuzenSchema(
    table="data/chokuzen/chokuzen_race_level.parquet",
    grain="race_id × waku (6行/レース)",
    race_level_columns=[
        "race_id", "race_date", "venue_code", "race_no",
        "scraped_at_utc", "is_complete_version",
        # 気象実測(直前情報ページ由来。既存の気象特徴とは別系統として保持)
        "bi_weather", "bi_wind_speed_m", "bi_wind_direction_code",
        "bi_wave_height_cm", "bi_water_temp_c", "bi_air_temp_c",
    ],
    boat_level_columns=[
        "waku", "regno",
        # --- 機力・調整系 ---
        "tenji_time_sec",        # 展示タイム 例 6.72
        "tilt_deg",              # チルト角 -0.5..3.0
        "propeller_flag",        # プロペラ交換の有無(新ペラ制度下の表記に追従)
        "parts_exchanged",       # 部品交換リスト(正規化コード列: RING/PISTON/CARB/...)
        "weight_kg",             # 体重
        "adjust_weight_kg",      # 調整重量
        "prev_race_result",      # 前走成績(節内直前走の着順等)
        # --- スタート展示系(A×B結合の核) ---
        "st_tenji_course",       # スタート展示での進入コース 1-6
        "st_tenji_st",           # 展示ST 例 0.12, F表記は負値+フラグ
        "st_tenji_is_f",         # 展示フライングフラグ
    ],
    parsing_rules=[
        "欠場艇は行を残し全計測値をNULL、is_absent=True",
        "展示タイム未計測(出遅れ等)はNULL。0埋め禁止",
        "チルトは場別に許容刻みが異なるため生値のまま保持し正規化は特徴層で行う",
        "部品交換は自由記述に近いため、正規化辞書 parts_dictionary.yaml を別管理",
    ],
    validation=[
        "6行未満のレースはmanifestに理由コード付きで記録",
        "展示タイムの妥当域 [6.3, 7.3] 外は警告(異常値でなく計測法変更の検知が目的)",
        "st_tenji_course の6艇順列整合性チェック",
    ],
)
```

### 2.3 特徴量設計(グループC1-C5)

直前情報の生値は**場・季節・級別で水準が異なる**ため、絶対値でなく
**「そのレース内での相対化」と「選手・モーター履歴に対する差分」**を基本形にする。

```python
ChokuzenFeatureGroups(
    # --- Group C1: 展示タイム相対化(機力実勢) ---
    tenji_relative=[
        "tenji_time_rank_in_race",      # レース内順位 1-6 を [0,1] 化
        "tenji_time_diff_from_best",    # レース内最速との差(秒)
        "tenji_time_z_venue30d",        # 場×直近30日分布でのzスコア(場差・季節水温差を吸収)
        "tenji_vs_motor_expectation",   # 展示タイム − 当該モーターの直近as-of平均展示
                                        #   → 「モーター2連率より鮮度の高い当日実勢」の核
    ],
    # --- Group C2: スタート展示(進入とSTの実測) ---
    start_tenji=[
        "st_tenji_course",              # 展示進入コース(そのまま)
        "st_tenji_course_vs_waku",      # 展示Δコース = 展示コース − 枠番
        "st_tenji_st_value",            # 展示ST(F時は別フラグ+クリップ)
        "st_tenji_st_rank_in_race",     # レース内展示ST順位
        "st_tenji_is_f",
        "st_tenji_st_vs_racer_avg",     # 展示ST − 選手のas-of平均ST(仕上がり差分)
    ],
    # --- Group C3: 調整・整備シグナル ---
    setting_signals=[
        "tilt_deg_normalized",          # 場内許容刻みで正規化したチルト
        "tilt_is_raised",               # チルト跳ね(>標準)フラグ → まくり志向の代理
        "parts_major_exchange_flag",    # 重要部品(ピストン/リング/シリンダ)交換フラグ
        "parts_exchange_count",
        "adjust_weight_kg",
        "weight_vs_racer_median",       # 当日体重 − 選手中央値(減量=行き足の微小シグナル)
    ],
    # --- Group C4: 直前気象実測(既存気象特徴の補正項) ---
    beforeinfo_weather=[
        "bi_wind_parallel", "bi_wind_perpendicular",   # 既存wind_vector定義で再計算
        "bi_wave_height_cm",
        "bi_minus_forecast_wind_gap",   # 直前実測 − 既存特徴の気象値(予報/観測所)の乖離
                                        #   → 乖離が大きい日は既存気象特徴の信頼度が低い
    ],
    # --- Group C5: 節内モメンタム ---
    intra_series_momentum=[
        "prev_race_rank_in_series",     # 前走着順
        "series_mean_rank_so_far",      # 当節ここまでの平均着(as-of)
        "series_tenji_trend",           # 当節の展示タイム推移勾配(仕上がり傾向)
    ],
)
```

設計上の要点:

- **C1の本命は `tenji_vs_motor_expectation`**。モーター2連率(静的・数ヶ月集計)と
  展示タイム(当日実測)の差分は「今日のこのモーターは数字より走る/走らない」を
  最も直接に表す。単なる展示タイム順位より情報量が多い仮説。
- **C2は既存 `start_uncertainty`(大村でテスト済み・不採用)の上位互換候補**。
  枠ベースの不確実性推定に対し、展示進入は実測。共線性を確認の上、
  C2導入時は `start_uncertainty` をvariantから外して比較する。
- **C4は気象特徴の置き換えではなく乖離検知**。7場検証で採用済みの丸亀G2ゲート等は
  既存気象系統のまま維持し、`bi_*` は別ソースであることを接頭辞で明示する。

### 2.4 as-of境界の定義(ファクターA固有)

直前情報は「レース前に確定する」が、**確定タイミングがレース直前**という点で
既存特徴と性質が違う。

```python
ChokuzenAsOfPolicy(
    principle="予測実行時点 t_pred に公開済みの情報のみ使用可",
    two_prediction_modes={
        # モデルの利用シーンを2つに分け、特徴セットを分離する
        "T60_mode": PredictionMode(
            timing="発走約60分前(番組確定後・直前情報公開前)",
            available="C5のみ(前走成績は前レース終了時点で確定)",
            use_case="早期オッズ歪みとの突合・仕込み用",
        ),
        "T15_mode": PredictionMode(
            timing="発走約15分前(直前情報公開後)",
            available="C1-C5 すべて",
            use_case="本線。締切直前の最終予測",
        ),
    },
    backfill_caveat=(
        "バックフィルHTMLは発走後版のため、当日運用で取れる版と内容差が"
        "ないかを運用開始後の突合テストで確認する(展示中止→再展示等の稀ケース)"
    ),
    evaluation=(
        "検証は T15_mode を primary とする。T60_mode は診断のみ。"
        "既存7場検証との比較はどちらも同一レース集合で行う"
    ),
)
```

### 2.5 モデルへの統合と検証

```python
ChokuzenIntegrationPlan(
    mechanism="DerivedUtilityFeatureGroups への追加グループとして sweetspot_sweep に投入",
    variants=[
        "CH1_tenji_only",              # C1のみ: 展示タイム相対化の純増分
        "CH2_start_tenji_only",        # C2のみ: 進入実測の純増分
        "CH3_tenji_plus_start",        # C1+C2
        "CH4_setting_signals",         # C1+C2+C3
        "CH5_full_chokuzen",           # C1-C5
        "CH6_weather_gap",             # C4のみ(採用済み気象ゲート場での乖離補正検証)
    ],
    sweep_params={
        "calibration": [1, 3, 6],
        "decay": ["none", 12, 48],
        "l2": [1, 3],
    },
    venue_priority=[
        "24_omura",     # イン天国 → 展示・進入情報で「逃げ崩れ」を検知できるかが最も読みやすい
        "03_edogawa",   # 気象乖離(C4)の価値が最大の場
        "15_marugame",  # 採用済みG2潮ゲートとの共存確認
        "01_kiryu",     # モーター差が出やすいとされる場でC1を検証
    ],
    significance="既存policy継承: paired race-level bootstrap CI 負側のみ採用",
    diagnostics=[
        "展示タイム最速艇の1着calibrationカーブ",
        "展示進入≠枠なりレースでのΔLL分解(C2が効くべき局面の直接確認)",
        "C4乖離が大きいレース群でのΔLL(乖離検知仮説の検証)",
    ],
)
```

### 2.6 欠損許容設計

```python
MissingnessDesign(
    structural_missing="2014-2016全レース、および取得失敗レース",
    policy=[
        "全C系特徴に paired indicator: {feature}_is_missing を付与",
        "本体値は縮約先(場×コース中央値 or 0)で埋め、indicatorで学習側に欠損を通知",
        "train窓に欠損期間が混ざる場合(長期窓の感度分析時)もモデルが破綻しないことをテスト",
    ],
    runtime_degradation=(
        "当日運用でbeforeinfo取得に失敗した場合、C系特徴を全欠損にして"
        "予測を続行する。ベースライン(305次元)相当の品質に自動フォールバック"
    ),
)
```

---

## 3. ファクターB: 決まり手情報の追加(分布精度向上)

### 3.1 目的の明確化: 「分布精度」とは何を指すか

決まり手導入の目的は1着的中率の向上ではなく、
**3連単120通りの確率分布の形状を正しくすること**である。

```python
DistributionAccuracyGoal(
    problem=(
        "A6 shared PL は stage共通utilityで2着・3着を導くため、"
        "『1着がどう決まったか』による下位着順の分布シフトを表現できない。"
        "例: 1号艇逃げなら2-3コースが2着に残りやすいが、"
        "4カドまくりなら1号艇は3着以下に沈みやすく外側が連動する"
    ),
    evidence=(
        "47レースサンプル: 勝ち枠×決まり手 V=0.688。"
        "1枠勝利=100%逃げ、2枠=まくり/差し、3-4枠=まくり差し中心"
    ),
    target_metrics={
        "primary": "trifecta_log_loss(既存と同一)",
        "diagnostic_decomposition": [
            "L_first: 1着周辺化log loss",
            "L_second_given_first: 1着条件付き2着log loss",
            "L_third_given_12: 1-2着条件付き3着log loss",
            # trifecta_LL = L_first + L_second_given_first + L_third_given_12
            # 決まり手系特徴の改善は主に第2項・第3項に現れるはず。
            # ここが動かず第1項だけ動くなら、決まり手は勝率の焼き直しに過ぎず不採用方向
        ],
    },
)
```

**この3分解診断が本設計の採用判断の中心である。**
既存レポートにtrifecta_log_lossの分解出力を追加する改修を、特徴量実装より先に行う。

### 3.2 元データ構築

```python
KimariteDataConstruction(
    source=DataSource(
        name="公式 競走成績ダウンロード(K系LZH日次ファイル)",
        coverage="feature_store全期間 2014-2025 をカバー可能(直前情報と違い歴史制約なし)",
        note="固定長テキスト。決まり手・進入順・ST・進入固定は結果セクションに含まれる",
    ),
    parser_extension=[
        "T_B0.1 既存K系パーサの出力に kimarite / entry_order / entry_st / is_entry_fixed を追加",
        "T_B0.2 決まり手の6値正規化: 逃げ/差し/まくり/まくり差し/抜き/恵まれ",
        "T_B0.3 欠場・返還・転覆レースの扱い: 決まり手集計に残し進入遷移集計から除外(資料2準拠)",
        "T_B0.4 47レースサンプルとの突合テスト(一致率100%をexit criteria)",
    ],
    table=KimariteTable(
        path="data/kimarite/kimarite_race_level.parquet",
        race_level=["race_id", "kimarite", "entry_order", "is_entry_fixed",
                    "winner_regno", "winner_waku", "winner_course"],
        boat_level=["waku", "regno", "actual_course", "delta_course",
                    "actual_st", "finish_pos"],
    ),
)
```

### 3.3 as-of集計の詳細仕様

上位計画のK1-K5を、集計キーと縮約構造まで確定させる。

```python
KimariteAggregationSpec(
    # ============================================================
    # 攻撃プロファイル(K1): 選手r・コースc・決まり手kの1着率
    # ============================================================
    attack_profile=Aggregation(
        key=("regno", "actual_course", "kimarite"),
        window="rolling 24ヶ月 as-of(既存latest24と整合)。12ヶ月は感度分析",
        estimator="""
            # 3段階の経験ベイズ縮約(hierarchy: 選手 ← 場×コース ← 全国×コース)
            p_national = count(k, c) / count(win, c)                    # 全国コース別
            p_venue    = (count(k, c, v) + a2 * p_national) / (count(win, c, v) + a2)
            p_racer    = (count(k, c, r) + a1 * p_venue) / (count(win, c, r) + a1)
        """,
        sweep={"a1": [5, 10, 20], "a2": [30, 100]},
        note=(
            "場別独立モデルだが集計の事前分布には全国値を使ってよい"
            "(モデル構造ではなく特徴量生成の平滑化であり、baseline独立性を壊さない)"
        ),
    ),
    # ============================================================
    # 守備プロファイル(K2): 選手rがコースcで「決まり手kにやられた」率
    # ============================================================
    defense_profile=Aggregation(
        key=("regno", "actual_course", "kimarite_of_winner"),
        definition="当該選手が2着以下だったレースで、勝者の決まり手がkだった条件付き頻度",
        core_features=[
            "def_lost_to_sashi_c1",    # イン戦で差されやすいか
            "def_lost_to_makuri_c1",   # イン戦でまくられやすいか
            "def_wall_success_c3",     # 3コースで壁として1着艇の逃げを支えた率
        ],
        estimator="攻撃側と同一の3段階縮約",
    ),
    # ============================================================
    # 場×コース事前分布(K3): K1/K2の縮約先を特徴としても出力
    # ============================================================
    venue_prior=Aggregation(
        key=("venue_code", "actual_course", "kimarite"),
        window="rolling 24ヶ月 + 季節区分(冬春/夏秋)別も算出",
        note="場内では準定数だがrolling+季節で変動。丸亀の潮ゲートとの交互作用素材",
    ),
    # ============================================================
    # 進入変位(K4): 枠→実コースの選手別遷移傾向
    # ============================================================
    entry_transition=Aggregation(
        key=("regno", "waku"),
        outputs=[
            "p_course_given_waku[1..6]",   # 選手×枠の実コース分布(6次元、縮約後)
            "delta_course_mean",
            "maetsuke_rate",               # Δ<0率
        ],
        prior="場×枠の遷移行列(資料2の遷移行列の全件版)へ縮約",
    ),
)
```

### 3.4 特徴量のユーティリティへの結線

Plackett-Luce のユーティリティにどう入れるかを艇単位で確定する。

```python
KimariteFeatureWiring(
    per_boat_features=[
        # 自艇の攻撃プロファイル(想定コース s_hat で引く。s_hatは5節参照)
        "kmr_atk_nige(s_hat)", "kmr_atk_sashi(s_hat)",
        "kmr_atk_makuri(s_hat)", "kmr_atk_makurizashi(s_hat)",
        "kmr_atk_confidence = log1p(n_starts(s_hat))",
        # 自艇の守備プロファイル
        "kmr_def_lost_sashi(s_hat)", "kmr_def_lost_makuri(s_hat)",
        # ---- 対戦相互作用(決まり手が本領を発揮する部分) ----
        # 例: 自艇がイン(s_hat=1)のとき、
        #     「2コース艇の差し率」「4コース艇のまくり率」は自艇の逃げ脅威度
        "threat_sashi_from_inner_neighbor",   # 内隣接艇の差し攻撃率
        "threat_makuri_from_cado",            # カド位置艇のまくり攻撃率
        "support_wall_outer_neighbor",        # 外隣接艇の壁成功率(逃げ支援)
    ],
    rationale=(
        "決まり手は本質的に対戦構造(誰が誰をどう抜くか)の情報なので、"
        "自艇の率だけでなく相手艇の率を自艇特徴に畳み込む threat/support 形式が必須。"
        "これはA6の艇独立utilityの枠内で対戦情報を注入する標準手段"
    ),
    dimensionality_budget=(
        "threat/support込みで1艇あたり最大12次元。KM系variantでは"
        "attack系のみ(6次元)から始めて段階追加する"
    ),
)
```

### 3.5 環境交互作用(K5)の確定仕様

```python
KimariteEnvInteraction(
    hypothesis_table={
        # 定説を交互作用として符号仮説付きで明示(検証で符号が逆なら棄却しやすくする)
        "追い風 × 差し率": "追い風はスタート行き過ぎ→差し場発生。sashi脅威度を増幅(+)",
        "向かい風 × まくり率": "向かい風はダッシュ勢加速有利。makuri脅威度を増幅(+)",
        "干潮近傍 × まくり率": "水位低下→安定板なし高速戦→外攻め有利仮説(+/丸亀で検証)",
        "roughness × 逃げ率": "荒れ水面はイン安定性低下。nige信頼度を減衰(-)",
    },
    features=[
        "threat_sashi_x_wind_parallel_pos",
        "threat_makuri_x_wind_parallel_neg",
        "kmr_atk_nige_x_roughness",
        "threat_makuri_x_near_low_tide",     # 丸亀G2ゲート複合専用
    ],
    constraint="交互作用は各場4次元以内。採用済みゲート(丸亀G2)がある場はその変数を優先",
)
```

---

## 4. A×B結合: 想定進入コース s_hat を介した統合

2ファクターの相乗が生まれる結節点。**決まり手プロファイルは「コース」で引く**が、
予測時点で実コースは未確定。その推定精度を直前情報(スタート展示)が引き上げる。

```python
ExpectedCourseEstimator(
    name="s_hat: 発走前の想定進入コース",
    tiers={
        # 利用可能な情報量に応じた3段フォールバック
        "tier1_T15": Estimator(
            inputs=["st_tenji_course (C2, 実測)"],
            rule=(
                "スタート展示の進入をそのまま採用。"
                "展示と本番の進入一致率は極めて高い(本番で稀に変わるのは前付け攻防時)"
            ),
            availability="2017-01以降 + 当日T15モード",
        ),
        "tier2_T60": Estimator(
            inputs=["K4 p_course_given_waku(regno, waku)", "is_entry_fixed(番組表)"],
            rule="進入固定なら waku、そうでなければ選手別遷移分布の argmax + 分布自体も特徴化",
            availability="全期間",
        ),
        "tier3_fallback": Estimator(
            inputs=["waku"],
            rule="枠なり仮定(資料2: 対角率89-98%なので劣化は限定的)",
            availability="常時",
        ),
    },
    combined_features=[
        # s_hat自体の確信度も特徴にする
        "s_hat_course",
        "s_hat_confidence",        # tier1=1.0 / tier2=分布のmax確率 / tier3=場×枠対角率
        "s_hat_disagreement",      # tier1とtier2の不一致フラグ(前付け攻防の予兆)
    ],
    downstream=(
        "K1/K2/threat/support の全プロファイルは s_hat で引く。"
        "→ ファクターAが入るとファクターBの特徴の引き当て精度が上がる、"
        "という一方向の依存であり、AなしでもB(tier2)は成立する"
    ),
)
```

この構造により検証も分離可能になる:

```python
AblationDesign(
    q1="B単独(tier2)で効くか → KM系variant",
    q2="A単独で効くか → CH系variant",
    q3="A×B結合の上乗せ → KMCH系variant(KM×tier1)をq1/q2の勝者に対して検証",
    principle="結合効果は単独効果の確認後にのみ測る。3因子同時導入は判定不能になるため禁止",
)
```

---

## 5. 検証プロトコル(2ファクター共通)

```python
ValidationProtocol(
    inherited="7場検証と完全同一: train24m / test 2025-08..2025-12 / step1m",
    primary_metric="trifecta_log_loss",
    new_diagnostic="3分解: L_first + L_second_given_first + L_third_given_12 (3.1節)",
    variant_matrix={
        # Phase B1(先行): 決まり手はK系ファイルだけで完結するため先に回せる
        "KM1": "K1 attackのみ(tier2 s_hat)",
        "KM2": "K1+K2+threat/support",
        "KM3": "KM2+K5環境交互作用",
        # Phase A1: 直前情報(バックフィル完了後)
        "CH1-CH6": "2.5節の通り",
        # Phase AB: 結合
        "KMCH": "Phase B1/A1の各勝者 × tier1 s_hat",
    },
    adoption_gate="CI負側のみ。variant多重性に対しBenjamini-Hochberg補正を診断併記",
    subgroup_reports=[
        "決まり手別(逃げ決着 vs 非逃げ決着)ΔLL",
        "展示進入≠枠なりレースのΔLL",
        "s_hat_disagreement=TrueレースのΔLL",
    ],
    integrity="全variantで120通り出力・確率合計1のassertion通過",
)
```

期待される判定パターンと解釈:

| 観測 | 解釈 | 次アクション |
|---|---|---|
| KM系でL_second/L_third項が改善 | 決まり手=分布形状仮説を支持 | KM3→KMCH へ前進 |
| KM系でL_first項のみ改善 | 勝率の焼き直し(共線) | K系は次元圧縮して縮小 |
| CH2(展示進入)単独で改善 | 進入実測の価値を確認 | s_hat tier1を標準化 |
| CH1(展示タイム)がCI跨ぎ | モーター2連率と共線の可能性 | `tenji_vs_motor_expectation`のみ残し再検証 |
| KMCH > 単独勝者 | 結合仮説成立 | candidate registry正式化 |

---

## 6. 実装フェーズ(2ファクター統合版)

上位計画のPhase 0-4を、本設計の依存関係で再編する。
**BはK系ファイルだけで完結するため先行、Aはバックフィルのリードタイムがあるため並行開始。**

```python
IntegratedRoadmap(
    phase_B0=Phase(
        name="決まり手データ基盤",
        tasks=["K系パーサ拡張", "kimarite_race_level構築(2014-2025)",
               "47レース突合テスト", "記述統計レポート(場×コース×季節の決まり手分布全件版)"],
        depends_on=[],
    ),
    phase_A0=Phase(
        name="直前情報収集基盤(並行開始)",
        tasks=["beforeinfoスクレイパ実装(backfill/dailyの2モード)",
               "raw保管+manifest", "パーサ+chokuzen_race_level構築",
               "バックフィル起動(2017-01..現在、約3週間)"],
        depends_on=[],
        note="バックフィル進行中もB系検証は進められる",
    ),
    phase_diag=Phase(
        name="3分解診断の実装(最優先の小タスク)",
        tasks=["trifecta_LLのL_first/L_second/L_third分解を既存レポートに追加"],
        depends_on=[],
        rationale="全variantの採用判断がこれに依存するため何よりも先に入れる",
    ),
    phase_B1=Phase(
        name="決まり手as-of特徴+KM系検証",
        tasks=["3段階縮約集計", "threat/support結線", "tier2 s_hat",
               "KM1-KM3を優先4場(丸亀/江戸川/鳴門/大村)でsweep"],
        depends_on=["phase_B0", "phase_diag"],
    ),
    phase_A1=Phase(
        name="直前情報特徴+CH系検証",
        tasks=["C1-C5特徴生成(欠損indicator込み)", "T15/T60モード分離",
               "CH1-CH6を優先4場(大村/江戸川/丸亀/桐生)でsweep"],
        depends_on=["phase_A0(バックフィル完了)", "phase_diag"],
    ),
    phase_AB=Phase(
        name="結合検証",
        tasks=["tier1 s_hat実装", "KMCH variant検証", "CI通過場のcandidate registry正式化"],
        depends_on=["phase_B1", "phase_A1"],
        gate="B1/A1の少なくとも一方で改善方向が確認できた場合のみ",
    ),
    phase_ops=Phase(
        name="当日運用化(採用が決まった場のみ)",
        tasks=["daily取得の運用監視", "取得失敗時フォールバックのE2Eテスト",
               "T15予測パイプラインの締切前実行スケジューラ"],
        depends_on=["phase_AB"],
    ),
)
```

```mermaid
gantt
    dateFormat  X
    axisFormat  %s
    section ファクターB
    B0 決まり手データ基盤          :b0, 0, 2
    B1 KM系検証                    :b1, after b0, 3
    section 共通
    diag 3分解診断                 :d1, 0, 1
    section ファクターA
    A0 スクレイパ+バックフィル     :a0, 0, 4
    A1 CH系検証                    :a1, after a0, 3
    section 結合
    AB KMCH結合検証                :ab, after b1 a1, 2
    ops 当日運用化                 :after ab, 2
```

---

## 7. リスクと対策(2ファクター固有)

```python
RiskRegister(
    A_risks=[
        Risk("公式ページのHTML構造変更でパーサ破損",
             mitigation="raw HTML保管により再パース可能。構造ハッシュ監視で変更を即検知"),
        Risk("バックフィルのアクセス負荷・ブロック",
             mitigation="1req/2-3秒+ジッター+夜間分散。middleware経由の分散は行わず正攻法のみ"),
        Risk("バックフィル版(発走後)と当日版の内容差",
             mitigation="運用開始後、同一レースの両版を突合するshadowテストを2週間実施"),
        Risk("2014-2016欠損によるtrain分布シフト",
             mitigation="欠損indicator+検証窓は2023-08以降のため直接影響なし。長期窓感度分析で監視"),
    ],
    B_risks=[
        Risk("決まり手率が既存勝率系と共線で純増分ゼロ",
             mitigation="3分解診断でL_second/L_third項を監視。L_firstのみ動くなら縮小"),
        Risk("threat/support特徴の組合せ爆発",
             mitigation="内隣接・カド・外隣接の3関係のみに限定(全対全にしない)"),
        Risk("縮約alpha多重sweepによるまぐれ採用",
             mitigation="a1/a2はKM1で決めて以降固定。variantごとの再sweepは禁止"),
    ],
    AB_risks=[
        Risk("s_hat誤りが決まり手プロファイルの誤引き当てを増幅",
             mitigation="s_hat_confidence/disagreementを特徴に含め、モデル自身に不確実性を通知"),
    ],
    invariants_restated=[
        "oddsは確率モデル入力に使わない",
        "120通り・合計1の確率整合性",
        "場別独立baseline / v5_asof_default_fixed",
        "CI負側のみ採用のゲートを堅持",
    ],
)
```

---

## 8. 要約

1. **ファクターA(直前情報)**: 公式beforeinfoは**2017-01以降取得可能と実地確認済み**。
   backfill/dailyの2モード取得 → raw保管 → 正規化 → C1-C5特徴群
   (展示タイム相対化・スタート展示・調整シグナル・気象乖離・節内モメンタム)。
   本命は `tenji_vs_motor_expectation`(当日機力実勢)と `st_tenji_course`(進入実測)。
   T60/T15の2予測モードでas-of境界を明示し、欠損はindicator付きで一級市民として扱う。

2. **ファクターB(決まり手)**: 目的は**3連単分布の形状改善**であり、採用判断は
   trifecta_LLの**3分解(L_first / L_second|first / L_third|12)**で行う——
   L_second/L_third項が動かなければ勝率の焼き直しとして縮小する。
   特徴は3段階経験ベイズ縮約(選手←場×コース←全国×コース)の攻撃/守備プロファイルに加え、
   **threat/support形式で相手艇の決まり手率を自艇特徴に畳み込む**のが構造上の要点。

3. **A×B結合**: 結節点は**想定進入コース s_hat**。tier1(展示実測)→tier2(選手別遷移分布)
   →tier3(枠なり仮定)の3段フォールバックで、Aが入るとBの引き当て精度が上がる
   一方向依存として設計。単独効果(KM系/CH系)を先に確定させてから結合(KMCH)を測る。

4. **順序**: 3分解診断の実装が最優先 → B系(K系ファイルのみで完結)先行 →
   A系バックフィル(約3週間)を並行 → 結合検証 → 採用場のみ当日運用化。
