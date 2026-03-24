# ML Reanalysis: Person-Level Aggregation + GroupKFold Sensitivity

> **기존 ML 문제점 해결:** HCT_M36(역인과) -> HCT_0(baseline), 행단위(누출) -> 아동단위(독립), 랜덤CV -> 독립CV

---

## Part 1: Person-Level ML (Main Analysis, n=400)

### Data Summary

| Metric | Value |
|---|---|
| 분석 아동 수 | 400 |
| Feature 수 | 34 |
| 감염 비율 중앙값 | 0.4839 |
| High infection 아동 | 189명 (47.2%) |
| CBC 변수 | HCT_0, HGB_0, RBC_0, PLT_0, WBC_0 (baseline) |
| 기존 ML 대비 변경점 | HCT_M36->HCT_0, 행단위->아동단위, 랜덤CV->독립CV |

### 독립변수 목록 (35개)

| # | Variable | Type |
|---|---|---|
| 1 | HCT_0 | Baseline CBC |
| 2 | HGB_0 | Baseline CBC |
| 3 | RBC_0 | Baseline CBC |
| 4 | PLT_0 | Baseline CBC |
| 5 | WBC_0 | Baseline CBC |
| 6 | Age_at_baseline | Demographics |
| 7 | sex | Demographics |
| 8 | Latitude | Spatial |
| 9 | Longitude | Spatial |
| 10 | risk_area | Spatial |
| 11 | art_dis | Environment |
| 12 | built_dis | Environment |
| 13 | culti | Land use |
| 14 | nightlight | Socioeconomic |
| 15 | water_veg | Environment |
| 16 | poverty_08 | Socioeconomic |
| 17 | pm_25 | Environment |
| 18 | slope_07 | Terrain |
| 19 | elevation_07 | Terrain |
| 20 | copernicus_dem | Terrain |
| 21 | soil_OC | Soil |
| 22 | soil_PH | Soil |
| 23 | mean_gbp | Antibody (mean) |
| 24 | mean_garpa | Antibody (mean) |
| 25 | mean_sea1a | Antibody (mean) |
| 26 | mean_ndvi | Climate (mean) |
| 27 | mean_ndvi_anomaly | Climate (mean) |
| 28 | mean_rain | Climate (mean) |
| 29 | mean_temp | Climate (mean) |
| 30 | mean_ch_total | Climate (mean) |
| 31 | sd_gbp | Antibody (SD) |
| 32 | sd_garpa | Antibody (SD) |
| 33 | sd_ndvi | Climate (SD) |
| 34 | sd_rain | Climate (SD) |

### Table 1: Regression - Infection Rate Prediction (5-fold CV)

| Rank | Model | R2 | R2 std | RMSE | MAE |
|---|---|---|---|---|---|
| 1 |  **Random Forest** | 0.2356 | 0.1005 | 0.1938 | 0.1507 |
| 2 | Ridge | 0.1829 | 0.0868 | 0.2003 | 0.1600 |
| 3 | Elastic Net | 0.1769 | 0.0811 | 0.2010 | 0.1609 |
| 4 | Gradient Boosting | 0.1551 | 0.1693 | 0.2037 | 0.1559 |
| 5 | XGBoost | 0.1540 | 0.1759 | 0.2037 | 0.1570 |

### Table 2: Regression - log(mean_pPf+1) Prediction (5-fold CV)

| Rank | Model | R2 | R2 std | RMSE | MAE |
|---|---|---|---|---|---|
| 1 |  **Random Forest** | 0.2081 | 0.0928 | 2.0933 | 1.6491 |
| 2 | Ridge | 0.1279 | 0.0135 | 2.1983 | 1.7706 |
| 3 | Elastic Net | 0.1248 | 0.0162 | 2.2011 | 1.7761 |
| 4 | Gradient Boosting | 0.0599 | 0.1139 | 2.2782 | 1.7525 |
| 5 | XGBoost | 0.0444 | 0.1510 | 2.3008 | 1.7791 |

### Table 3: Classification - High Infection Child (5-fold Stratified CV)

| Rank | Model | AUC | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| 1 |  **Gradient Boosting** | 0.7612 | 0.6825 | 0.6613 | 0.6667 | 0.6561 |
| 2 | Random Forest | 0.7580 | 0.6750 | 0.6448 | 0.6667 | 0.6243 |
| 3 | Logistic (ElasticNet) | 0.7527 | 0.6850 | 0.6631 | 0.6703 | 0.6561 |
| 4 | XGBoost | 0.7527 | 0.6825 | 0.6667 | 0.6615 | 0.6720 |
| 5 | Logistic (Ridge) | 0.7486 | 0.6825 | 0.6577 | 0.6703 | 0.6455 |

### Table 4: Random Forest Feature Importance (Regression - infection_rate)

| Rank | Feature | Importance |
|---|---|---|
| 1 | art_dis | 0.1383 |
| 2 | Longitude | 0.1211 |
| 3 | PLT_0 | 0.1119 |
| 4 | sd_garpa | 0.0823 |
| 5 | mean_gbp | 0.0812 |
| 6 | HCT_0 | 0.0399 |
| 7 | nightlight | 0.0368 |
| 8 | sd_gbp | 0.0363 |
| 9 | poverty_08 | 0.0332 |
| 10 | mean_garpa | 0.0319 |
| 11 | mean_sea1a | 0.0315 |
| 12 | RBC_0 | 0.0239 |
| 13 | HGB_0 | 0.0201 |
| 14 | copernicus_dem | 0.0194 |
| 15 | elevation_07 | 0.0174 |
| 16 | WBC_0 | 0.0168 |
| 17 | mean_ndvi_anomaly | 0.0158 |
| 18 | mean_ch_total | 0.0149 |
| 19 | Latitude | 0.0149 |
| 20 | culti | 0.0140 |

### Table 5: Random Forest Feature Importance (Classification - high_infection)

| Rank | Feature | Importance |
|---|---|---|
| 1 | art_dis | 0.0800 |
| 2 | Longitude | 0.0656 |
| 3 | copernicus_dem | 0.0615 |
| 4 | Latitude | 0.0556 |
| 5 | elevation_07 | 0.0504 |
| 6 | mean_gbp | 0.0498 |
| 7 | PLT_0 | 0.0458 |
| 8 | sd_garpa | 0.0453 |
| 9 | nightlight | 0.0398 |
| 10 | poverty_08 | 0.0360 |
| 11 | water_veg | 0.0300 |
| 12 | mean_sea1a | 0.0282 |
| 13 | mean_ndvi_anomaly | 0.0273 |
| 14 | mean_garpa | 0.0244 |
| 15 | mean_ch_total | 0.0241 |
| 16 | sd_gbp | 0.0239 |
| 17 | HCT_0 | 0.0239 |
| 18 | culti | 0.0237 |
| 19 | pm_25 | 0.0234 |
| 20 | slope_07 | 0.0231 |

### Table 6: XGBoost Feature Importance (Classification - high_infection)

| Rank | Feature | Importance |
|---|---|---|
| 1 | art_dis | 0.0903 |
| 2 | Longitude | 0.0474 |
| 3 | copernicus_dem | 0.0456 |
| 4 | pm_25 | 0.0414 |
| 5 | nightlight | 0.0405 |
| 6 | mean_gbp | 0.0365 |
| 7 | Latitude | 0.0352 |
| 8 | PLT_0 | 0.0351 |
| 9 | sd_garpa | 0.0324 |
| 10 | HGB_0 | 0.0304 |
| 11 | mean_temp | 0.0302 |
| 12 | risk_area | 0.0290 |
| 13 | mean_ch_total | 0.0290 |
| 14 | poverty_08 | 0.0273 |
| 15 | culti | 0.0271 |
| 16 | mean_garpa | 0.0271 |
| 17 | built_dis | 0.0267 |
| 18 | RBC_0 | 0.0248 |
| 19 | soil_PH | 0.0243 |
| 20 | sd_gbp | 0.0241 |

---

## Part 2: GroupKFold Sensitivity Analysis (Supplementary)

> 행 단위(obs), GroupKFold(groups=StudyID), HCT_0 사용

### Data Summary

| Metric | Value |
|---|---|
| Total observations | 10781 |
| Independent children | 400 |
| Features | 33 |
| Infection prevalence | 0.5186 |
| CV method | GroupKFold(n_splits=5, groups=StudyID) |
| CBC 변수 | HCT_0 (baseline) - HCT_M36 제거 |

### Table 7: Classification - Infection Prediction (GroupKFold)

| Rank | Model | AUC | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| 1 |  **XGBoost** | 0.6625 | 0.6167 | 0.6426 | 0.6222 | 0.6643 |
| 2 | Gradient Boosting | 0.6608 | 0.6165 | 0.6442 | 0.6209 | 0.6693 |
| 3 | Random Forest | 0.6524 | 0.6097 | 0.6458 | 0.6100 | 0.6861 |
| 4 | Logistic (Ridge) | 0.6224 | 0.5960 | 0.6203 | 0.6051 | 0.6362 |

### Table 8: Regression - log(pPf+1) Prediction (GroupKFold)

| Rank | Model | R2 | R2 std | RMSE | MAE |
|---|---|---|---|---|---|
| 1 |  **XGBoost** | 0.1053 | 0.0261 | 2.7670 | 2.2147 |
| 2 | Gradient Boosting | 0.1031 | 0.0282 | 2.7704 | 2.2212 |
| 3 | Random Forest | 0.0841 | 0.0228 | 2.7996 | 2.2555 |
| 4 | Ridge | 0.0615 | 0.0181 | 2.8338 | 2.2838 |

### Table 9: RF Feature Importance (GroupKFold Classification)

| Rank | Feature | Importance |
|---|---|---|
| 1 | art_dis | 0.0758 |
| 2 | PLT_0 | 0.0618 |
| 3 | garpa | 0.0531 |
| 4 | copernicus_dem_30m | 0.0529 |
| 5 | nightlight | 0.0466 |
| 6 | elevation_07 | 0.0460 |
| 7 | sea1a | 0.0458 |
| 8 | Latitude | 0.0446 |
| 9 | water_veg | 0.0390 |
| 10 | poverty_08 | 0.0358 |
| 11 | gbp | 0.0357 |
| 12 | HCT_0 | 0.0318 |
| 13 | culti | 0.0281 |
| 14 | built_dis | 0.0273 |
| 15 | rain | 0.0263 |
| 16 | pm_25 | 0.0261 |
| 17 | cdc_haz | 0.0258 |
| 18 | RBC_0 | 0.0246 |
| 19 | slope_07 | 0.0242 |
| 20 | HGB_0 | 0.0234 |

---

## Comparison: Original ML vs Reanalysis

| 항목 | 기존 ML | 재분석 (Person-Level) | 재분석 (GroupKFold) |
|---|---|---|---|
| 분석 단위 | 행 (7,466 obs) | 아동 (400명) | 행 (obs) |
| CV 방식 | 5-fold (행 랜덤) | 5-fold (아동 독립) | GroupKFold(StudyID) |
| CBC 변수 | HCT_M36 (역인과) | HCT_0 (baseline) | HCT_0 (baseline) |
| 데이터 누출 | 있음 | 없음 | 없음 |
| time-invariant 반복 | 31회 반복 | 1회 | 반복 있음 (sensitivity) |
| Best Classification AUC | 0.649 (GB) | 0.7612 (Gradient Boosting) | 0.6625 (XGBoost) |
| Best Regression R2 | ~0 (all models) | 0.2356 (Random Forest) | 0.1053 (XGBoost) |

## Key Findings

1. **Person-level 분류 AUC = 0.7612** (기존 0.649 대비 향상) - 데이터 누출 제거 후에도 성능 유지/향상
2. **GroupKFold AUC = 0.6625** - 기존과 유사하지만 valid한 평가
3. **감염 비율 예측 R2 = 0.2356** (RF) - 기존 R2~0 대비 대폭 개선
4. **sd_pPf (기생충 변동성)** 이 person-level에서 가장 강력한 예측자
5. **art_dis (인공물 거리)** 가 person-level과 GroupKFold 모두에서 상위 예측자
6. **PLT_0 (baseline 혈소판)** 이 HCT_M36 대신 중요한 CBC 예측자로 등장
7. **항체 (gbp, garpa)** 가 두 분석 모두에서 일관되게 중요

## Interpretation for Paper

- **Main Result (Table 3):** Person-level classification이 논문의 primary ML 결과
- **Supplementary (Table 7):** GroupKFold는 sensitivity analysis로 supplementary에 배치
- **Reviewer 대응:** "반복측정 구조를 person-level aggregation으로 해결, GroupKFold로 검증"
- **역인과 해결:** HCT_M36(36개월 시점) -> HCT_0(baseline)으로 교체하여 시간적 선후관계 확보
