import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

def perform_lmm_analysis():
    """
    LASSO로 선택된 변수들을 사용하여 선형 혼합 모델(LMM)을 구축하고 결과를 출력합니다.
    """
    try:
        # --- 1. 데이터 로드 및 전처리 (LASSO와 동일) ---
        filepath = 'final_data_merged_with_mara.csv'
        print(f"데이터를 로드합니다: '{filepath}'")
        df = pd.read_csv(filepath)
        print("데이터 로드 완료.")

        # 종속변수(Y) 및 그룹 변수(StudyID) 설정
        df['pPf_log'] = np.log1p(df['pPf'])
        
        # 분석에 사용할 최종 데이터프레임 생성
        df_lmm = df[['StudyID', 'pPf_log']].copy()

        # 독립변수(X) 전처리
        cols_to_drop = [
            'StudyID', 'Date', # ... (이전과 동일한 불필요 변수 목록) ...
            'FID_Kenyasublocations', 'OBJECTID', 'AREA', 'PERIMETER', 
            'KENSUBS_ID', 'KENSUBS_1', 'KENSUBS__1', 'SLID', 'SLNAME', 'LOCID', 'LOCNAME', 
            'DIVID', 'DIVNAME', 'DISTID', 'DISTNAME', 'PROVID', 'PROVNAME', 'CONSTITUEN', 
            'CONSTI_COD', 'Location', 'Division', 'FID_One_01092023_XYTableToPoint5', 
            'NEAR_FC', 'pPf', 'pPf_log', 'MSmalaria_num', 'Smalaria_num', 'MSmalaria_any', 'Smalaria_any', 
            'pPf_pos_num', 'mPf_pos_num', 'pPf_pos_any', 'mPf_pos_any', 'OBJECTID_1', 'Shape_Leng'
        ]
        X = df.drop(columns=cols_to_drop, errors='ignore')
        
        # 결측치 처리
        valid_indices = df['pPf'].notna()
        df_lmm = df_lmm.loc[valid_indices].reset_index(drop=True)
        X = X.loc[valid_indices].reset_index(drop=True)

        # 더미 변수 변환 및 결측치 채우기
        X = pd.get_dummies(X, drop_first=True, dtype=float)
        X = X.fillna(X.mean())
        
        # LASSO가 선택한 변수 목록
        lasso_selected_features = [
            'art_dis', 'Effective_Cation_Exchange_Capacity_predicted_mean_at_0_20_cm_depth',
            'built_dis', 'Carbon_total_standard_deviation_at_20_50_cm_depth',
            'ndvi_std_anomaly', 'rain', 'ndvi_mean', 'pH_predicted_mean_at_0_20_cm_depth',
            'Silt_content_standard_deviation_at_20_50_cm_depth', 'ch_total',
            'Potassium_extractable_standard_deviation_at_0_20_cm_depth',
            'Calcium_extractable_predicted_mean_at_20_50_cm_depth',
            'Silt_content_standard_deviation_at_0_20_cm_depth',
            'Carbon_total_standard_deviation_at_0_20_cm_depth',
            'Carbon_organic_predicted_mean_at_20_50_cm_depth',
            'Silt_content_predicted_mean_at_0_20_cm_depth', 'sex',
            'Iron_extractable_standard_deviation_at_20_50_cm_depth',
            'Nitrogen_total_standard_deviation_at_0_20_cm_depth', 'temp',
            'nightlight', 'Stone_content_standard_deviation_at_20_50_cm_depth'
        ]
        
        # df_lmm에 LASSO 선택 변수들만 추가
        for col in lasso_selected_features:
            if col in X.columns:
                df_lmm[col] = X[col]
            else:
                # 만약 더미변수화 등으로 컬럼명이 변경된 경우를 대비 (예: sex -> sex_M)
                # 실제 데이터에 맞게 아래 부분을 수정해야 할 수 있습니다.
                print(f"Warning: '{col}' not found, potential dummy variable issue.")

        print("\nLMM 분석을 위한 데이터 준비 완료.")

        # --- 2. LMM 모델 공식(formula) 정의 ---
        # formula: 종속변수 ~ 고정효과 변수들 + (임의효과 | 그룹변수)
        fixed_effects = " + ".join(lasso_selected_features)
        formula = f"pPf_log ~ {fixed_effects}"

        print("LMM 모델을 훈련합니다...")
        
        # --- 3. LMM 모델 훈련 ---
        # groups는 데이터를 그룹화할 변수(StudyID)를 지정합니다.
        model = smf.mixedlm(formula, df_lmm, groups=df_lmm["StudyID"])
        results = model.fit()
        
        print("모델 훈련 완료.")

        # --- 3. 유사 R-squared 계산 ---
        print("\n유사 R-squared를 계산합니다...")
        
        # 고정 효과(fixed effects)에 의해 설명되는 분산 (VarF)
        Xb = np.dot(model.exog, results.fe_params)
        var_f = np.var(Xb)

        # 임의 효과(random effects)에 의해 설명되는 분산 (VarR)
        # 결과표의 Group Var 값과 동일
        var_r = float(results.cov_re.iloc[0])

        # 잔차 분산 (VarE)
        # 결과표의 Scale 값과 동일
        var_e = results.scale
        
        # Marginal R-squared 계산
        r_squared_marginal = var_f / (var_f + var_r + var_e)
        
        # Conditional R-squared 계산
        r_squared_conditional = (var_f + var_r) / (var_f + var_r + var_e)

        # --- 4. 결과 출력 ---
        print("\n--- 선형 혼합 모델(LMM) 분석 결과 ---")
        print(results.summary())
        
        print("\n--- 모델 설명력 (Pseudo R-squared) ---")
        print(f"Marginal R-squared (고정 효과 설명력): {r_squared_marginal:.4f} ({r_squared_marginal:.1%})")
        print(f"Conditional R-squared (고정+임의 효과 설명력): {r_squared_conditional:.4f} ({r_squared_conditional:.1%})")

    except FileNotFoundError:
        print(f"\n[오류] '{filepath}' 파일을 찾을 수 없습니다.")
    except Exception as e:
        print(f"\n분석 중 예상치 못한 오류가 발생했습니다: {e}")

# --- 분석 실행 ---
if __name__ == '__main__':
    perform_lmm_analysis()