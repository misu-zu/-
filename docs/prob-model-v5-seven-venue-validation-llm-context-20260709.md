# v5 seven-venue validation LLM context 2026-07-09

この文書は、v5 `strength_mixed` 検証フェーズのLLM向け引き継ぎメモです。  
自然言語は日本語、構造はPython風の安定した記述を優先します。

```python
LLMContext(
    document_id="docs/prob-model-v5-seven-venue-validation-llm-context-20260709.md",
    project="競艇3連単確率モデル v5",
    segment="strength_mixed = mixed + low_mixed",
    evaluation_window="2025-08..2025-12",
    feature_store="data/feature_store/v5_2014_2025",
    base_model="A6 full_rank/shared Plackett-Luce",
    base_feature_dim=305,
    invariant=[
        "oddsは確率モデル入力に使わない",
        "120通りの3連単確率を必ず出し、race単位で合計1を維持する",
        "historical_actual_eval は研究評価モードとして明示する",
        "feature_history_policy は v5_asof_default_fixed のまま固定する",
        "場別独立baselineは維持し、全場poolingは未採用",
    ],
)
```

## 最終採用map

```python
CurrentAdoptionMap(
    status="2026-07-09時点の3連単focused検証後map",
    primary_metric="trifecta_log_loss",
    significance_policy="paired race-level bootstrap CI が負側に収まる場合のみ非baseline採用",
    venue_candidates={
        "01_kiryu": Candidate(
            primary="latest24 baseline_best",
            auxiliary=["L1_season_only は診断候補"],
            decision="baseline維持",
            reason="season_only は改善方向だがCIが0を跨ぐ",
        ),
        "03_edogawa": Candidate(
            primary="latest24 baseline_best",
            auxiliary=["E3_tide_falling_or_near_low_gate"],
            decision="baseline維持",
            reason="E3は最小LLだがCIが0を跨ぐ",
        ),
        "07_gamagori": Candidate(
            primary="latest24 baseline_best",
            auxiliary=["G4_venue_specific"],
            decision="baseline維持",
            reason="G4は最小LLだがCIが0を跨ぐ。蒲郡は潮無効",
        ),
        "14_naruto": Candidate(
            primary="latest24 baseline_best",
            auxiliary=["N1_season_wind cal3/decay48"],
            decision="baseline維持",
            reason="全体3連単CIが0を跨ぐ。mixed/special/09-12Rでは追加確認価値あり",
        ),
        "15_marugame": Candidate(
            primary="G2_tide_near_low_gate",
            auxiliary=["G4_tide_falling_or_near_low_gate"],
            decision="非baseline採用候補",
            reason="G2/G4とも3連単LLのCIが負側に収まる。G2が主、G4が補助",
        ),
        "20_wakamatsu": Candidate(
            primary="L0_current cal1/decay12",
            auxiliary=[],
            decision="baseline維持",
            reason="追加season/wind/tide/tauは採用水準に達しない",
        ),
        "24_omura": Candidate(
            primary="latest24 baseline_best / standard L0",
            auxiliary=["O2_season_wind cal6/decay48"],
            decision="baseline維持",
            reason="O2は最小LLだが改善幅が小さくCIが0を跨ぐ",
        ),
    },
)
```

## 全場結果サマリ

| 場 | 主採用 | 最良非baseline / 補助候補 | 3連単LL | Δ3連単LL | CI95 | 判定 |
|---|---|---|---:|---:|---|---|
| 桐生 `01` | baseline | `L1_season_only` | `4.055820` | `-0.001079` | `[-0.003076, 0.001151]` | CI crosses zero、保留 |
| 江戸川 `03` | baseline | `E3_tide_falling_or_near_low_gate` | `4.124563` | `-0.000459` | `[-0.002335, 0.001485]` | CI crosses zero、診断のみ |
| 蒲郡 `07` | baseline | `G4_venue_specific` | `3.769336` | `-0.000183` | `[-0.004826, 0.004028]` | CI crosses zero、診断のみ |
| 鳴門 `14` | baseline | `N1_season_wind cal3/decay48` | `4.180938` | `-0.005168` | `[-0.012341, 0.000659]` | CI crosses zero、条件付き再検証対象 |
| 丸亀 `15` | `G2_tide_near_low_gate` | `G4_tide_falling_or_near_low_gate` | `3.962939` | `-0.003366` | `[-0.005778, -0.000981]` | 採用候補 |
| 若松 `20` | `L0_current cal1/decay12` | `W1_season_wind` | `3.909476` | `0.000000` | baseline | baseline維持 |
| 大村 `24` | baseline | `O2_season_wind cal6/decay48` | `3.785371` | `-0.000244` | `[-0.002689, 0.002312]` | CI crosses zero、診断のみ |

注意:

- 丸亀 `G4_tide_falling_or_near_low_gate` もCI負側で通過しているが、LLは `G2` より弱いため補助候補。
- 鳴門 `N1` はtop3 loglossでは有意改善しているが、今回の主目的は3連単なので正式採用しない。
- 若松の表では主採用がbaselineであり、`W1` は比較上の最小追加候補にすぎない。

## 検証suiteの流れ

```python
ValidationFlow(
    S1_S2_S5=ValidationSuite(
        output_dir="data/models/v5-validation-seven-venue-2025",
        result="全env-stage暫定候補は有意性またはgateで落ち、全7場baseline_bestへ戻した",
        role="採用判定の初期gate",
    ),
    S3_leave_one_in=ValidationSuite(
        output_dir="data/models/v5-validation-seven-venue-2025",
        result={
            "kiryu": "season_only に弱い改善信号",
            "marugame": "tide_only に明確な説明信号",
            "wakamatsu": "wind_only はごく小さい改善",
            "omura": "wind_only はごく小さい改善",
        },
        role="採用mapは変更せず、次の3連単focused候補を作るための診断",
    ),
    trifecta_focused=ValidationSuite(
        result="丸亀G2のみ非baseline採用候補。その他はbaseline維持",
        role="S3やenv-stageのヒントを3連単主目的に絞って再検証",
    ),
)
```

## 使用した変数グループ

```python
DerivedUtilityFeatureGroups(
    season_cyclic=[
        "season_sin",
        "season_cos",
        "month_sin",
        "month_cos",
        "is_winter_spring",
        "night_flag",
    ],
    wind_vector=[
        "wind_parallel",
        "wind_perpendicular",
        "abs_wind_parallel",
        "abs_wind_perpendicular",
    ],
    tide_core=[
        "tide_level_cm_at_ref",
        "tide_dh_30m_cm_per_h",
        "tide_abs_dh_30m",
        "tide_phase_sign",
        "near_high_tide",
        "near_low_tide",
    ],
    wind_tide_interaction=[
        "wind_parallel_x_tide_dh",
        "wind_perp_x_tide_dh",
        "wind_tide_conflict",
    ],
    roughness=[
        "roughness",
    ],
    venue_specific=[
        "wind_parallel_x_is_winter_spring",
        "roughness_x_is_winter_spring",
        "wind_tide_conflict_x_is_winter_spring",
        "start_uncertainty",
    ],
    season_mid_wind_gate=[
        "mid_wind_x_season_sin",
        "mid_wind_x_season_cos",
        "mid_wind_x_month_sin",
        "mid_wind_x_month_cos",
        "mid_wind_x_is_winter_spring",
        "mid_wind_x_night_flag",
    ],
    tide_falling_gate=[
        "falling_tide_level_cm_at_ref",
        "falling_tide_dh_30m_cm_per_h",
        "falling_tide_abs_dh_30m",
        "falling_near_high_tide",
        "falling_near_low_tide",
    ],
    tide_near_low_gate=[
        "near_low_tide_level_cm_at_ref",
        "near_low_tide_dh_30m_cm_per_h",
        "near_low_tide_abs_dh_30m",
        "near_low_tide_phase_sign",
    ],
    tide_low_level_signal=[
        "low_tide_level_inverse_cm",
    ],
    tide_falling_or_near_low_gate=[
        "falling_or_near_low_tide_level_cm_at_ref",
        "falling_or_near_low_tide_dh_30m_cm_per_h",
        "falling_or_near_low_tide_abs_dh_30m",
        "falling_or_near_low_near_low_tide",
    ],
)
```

## 場別に今回テストした変数

```python
VenueValidationVariables(
    kiryu={
        "tide": "使用しない",
        "tested_groups": [
            "season_cyclic",
            "season_mid_wind_gate",
        ],
        "tested_variants": [
            "L1_season_only",
            "K1_mid_wind_season_gate",
            "K2_season_plus_mid_wind_gate",
        ],
        "result": "season_onlyは診断候補。mid-wind gateは上回らない",
    },
    edogawa={
        "tested_groups": [
            "wind_vector",
            "tide_near_low_gate",
            "tide_falling_or_near_low_gate",
            "wind_vector + tide_core + wind_tide_interaction",
            "wind_vector + tide_core + wind_tide_interaction + roughness + tau",
        ],
        "tau_features": [
            "tau__roughness",
            "tau__wind_tide_conflict",
            "tau__tide_abs_dh_30m",
            "tau__mid_wind_flag",
            "tau__high_wind_flag",
            "tau__is_winter_spring",
        ],
        "result": "E3が最小LLだがCI crosses zero。baseline維持",
    },
    gamagori={
        "tide": "使用しない",
        "tested_groups": [
            "wind_vector",
            "season_cyclic + wind_vector",
            "season_cyclic + wind_vector + venue_specific + tau",
        ],
        "tau_features": [
            "tau__high_wind_flag",
            "tau__extreme_wind_flag",
            "tau__abs_wind_parallel",
            "tau__abs_wind_perpendicular",
        ],
        "result": "G4が最小LLだがCI crosses zero。baseline維持",
    },
    naruto={
        "tested_groups": [
            "season_cyclic + wind_vector",
            "tide_falling_or_near_low_gate",
            "wind_vector + tide_core + wind_tide_interaction",
            "wind_vector + tide_core + wind_tide_interaction + roughness + tau",
        ],
        "tau_features": [
            "tau__high_wind_flag",
            "tau__roughness",
            "tau__wind_tide_conflict",
            "tau__tide_abs_dh_30m",
            "tau__is_winter_spring",
        ],
        "result": "N1 cal3/decay48は強い改善方向だがCI crosses zero。条件付き追加確認対象",
    },
    marugame={
        "tested_groups": [
            "tide_core",
            "tide_falling_gate",
            "tide_near_low_gate",
            "tide_low_level_signal",
            "tide_falling_or_near_low_gate",
        ],
        "result": "G2 near-low tide gateを主採用候補。G4 falling-or-near-lowを補助候補",
    },
    wakamatsu={
        "tested_groups": [
            "season_cyclic + wind_vector",
            "tide_falling_or_near_low_gate",
            "wind_vector + tide_core + wind_tide_interaction",
            "season_cyclic + wind_vector + tide_core + wind_tide_interaction + roughness + tau",
            "season_cyclic + wind_vector + tide_core + wind_tide_interaction + roughness + venue_specific + tau",
        ],
        "tau_features": [
            "tau__high_wind_flag",
            "tau__extreme_wind_flag",
            "tau__roughness",
            "tau__tide_abs_dh_30m",
            "tau__summer_flag",
            "tau__high_wind_x_summer_flag",
        ],
        "result": "追加変数は悪化または不確実。L0_current cal1/decay12を維持",
    },
    omura={
        "tested_groups": [
            "season_cyclic",
            "season_cyclic + wind_vector",
            "tide_falling_or_near_low_gate",
            "season_cyclic + wind_vector + tide_core + roughness + venue_specific + tau",
        ],
        "tau_features": [
            "tau__start_uncertainty",
            "tau__roughness",
            "tau__tide_abs_dh_30m",
            "tau__is_winter_spring",
            "tau__high_wind_flag",
        ],
        "result": "O2 season_windが最小LLだがCI crosses zero。start_uncertainty tauは不採用",
    },
)
```

## 検証条件

```python
CommonValidationSettings(
    train_window_months="主に24",
    test_horizon_months=1,
    step_months=1,
    test_months=["2025-08", "2025-09", "2025-10", "2025-11", "2025-12"],
    l2=1,
    epochs=700,
    objective_mode="full_rank",
    stage_utility_mode="shared",
    environment_phase_mode="historical_actual_eval",
    feature_history_policy="v5_asof_default_fixed",
    probability_integrity="全focused検証で120通りと確率合計1は通過",
)
```

場別のcalibration/decay:

| 場 | focused spec | calibration | decay |
|---|---|---:|---|
| 桐生 | `v5_trifecta_kiryu_season_gate_2025.yaml` | `6` | `none` |
| 江戸川 | `v5_trifecta_edogawa_tide_wind_gate_2025.yaml` | `3` | `none` |
| 蒲郡 | `v5_trifecta_gamagori_wind_gate_2025.yaml` | `6` | `none` |
| 鳴門 | `v5_trifecta_naruto_wind_tide_gate_2025.yaml` | `1,3` | `none,48` |
| 丸亀 | `v5_trifecta_marugame_tide_gate_2025.yaml` | `6` | `12` |
| 若松 | `v5_trifecta_wakamatsu_wind_tide_gate_2025.yaml` | `1` | `12` |
| 大村 | `v5_trifecta_omura_wind_start_gate_2025.yaml` | `6` | `none,48` |

## ソース一覧

```python
SourceFiles(
    memory=[
        "memory/archive/ARCHIVE-20260708-prob-model-v5-trifecta-focused-wakamatsu-omura-and-seven-venue-map.md",
        "memory/archive/ARCHIVE-20260708-prob-model-v5-trifecta-focused-candidate-map-through-naruto.md",
        "memory/archive/ARCHIVE-20260708-prob-model-v5-trifecta-focus-gamagori-edogawa.md",
        "memory/archive/ARCHIVE-20260708-prob-model-v5-trifecta-focus-marugame-kiryu.md",
        "memory/archive/ARCHIVE-20260707-prob-model-v5-validation-suites-seven-venue.md",
        "memory/archive/ARCHIVE-20260707-prob-model-v5-s3-feature-ablation-seven-venue.md",
    ],
    reports=[
        "data/models/v5-validation-seven-venue-2025/validation_report_ja.md",
        "data/models/v5-validation-seven-venue-2025/s3_feature_ablation_report_ja.md",
        "data/models/v5-trifecta-focus-revalidation-2025/revalidation_report_ja.md",
        "data/models/v5-trifecta-focus-next2-revalidation-2025/revalidation_report_ja.md",
        "data/models/v5-trifecta-focus-naruto-revalidation-2025/revalidation_report_ja.md",
        "data/models/v5-trifecta-focus-naruto-n1-confirmation-2025/confirmation_report_ja.md",
        "data/models/v5-trifecta-focus-wakamatsu-omura-revalidation-2025/revalidation_report_ja.md",
    ],
    implementation=[
        "src/kyotei_prediction/sweetspot_sweep.py",
    ],
    specs=[
        "config/sweep_specs/v5_trifecta_kiryu_season_gate_2025.yaml",
        "config/sweep_specs/v5_trifecta_edogawa_tide_wind_gate_2025.yaml",
        "config/sweep_specs/v5_trifecta_gamagori_wind_gate_2025.yaml",
        "config/sweep_specs/v5_trifecta_naruto_wind_tide_gate_2025.yaml",
        "config/sweep_specs/v5_trifecta_marugame_tide_gate_2025.yaml",
        "config/sweep_specs/v5_trifecta_wakamatsu_wind_tide_gate_2025.yaml",
        "config/sweep_specs/v5_trifecta_omura_wind_start_gate_2025.yaml",
    ],
)
```

## 次にやるなら

```python
NextActionCandidates(
    recommended=[
        "丸亀G2/G4をcandidate registryへ正式化し、run-sweetspot-sweepの入力から選択できるようにする",
        "鳴門N1を mixed / special / race_no 09-12 に絞った条件付きgateとして追加検証する",
    ],
    not_recommended_yet=[
        "全場環境変数の一括採用",
        "S4 partial pooling",
        "oddsを確率モデル入力に入れること",
        "P4b stage_course_biasへ進むこと",
    ],
)
```
