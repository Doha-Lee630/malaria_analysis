import pandas as pd
import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

def perform_lasso_regression():
    """
    LASSO 회귀분석을 수행하여 다중공선성을 제어하고 변수를 선택합니다.
    """
    try:
        # --- 1. 데이터 로드 및 전처리 ---
        filepath = 'final_data_merged_with_mara.csv'
        print(f"데이터를 로드합니다: '{filepath}'")
        df = pd.read_csv(filepath)
        print("데이터 로드 완료.")

        # 종속변수(Y) 설정 및 로그 변환
        Y = np.log1p(df['pPf'])

        # 독립변수(X)에서 불필요한 변수들 제거
        cols_to_drop = [
            'StudyID', 'Date', # ... (이전과 동일한 불필요 변수 목록) ...
            'FID_Kenyasublocations', 'OBJECTID', 'AREA', 'PERIMETER', 
            'KENSUBS_ID', 'KENSUBS_1', 'KENSUBS__1', 'SLID', 'SLNAME', 'LOCID', 'LOCNAME', 
            'DIVID', 'DIVNAME', 'DISTID', 'DISTNAME', 'PROVID', 'PROVNAME', 'CONSTITUEN', 
            'CONSTI_COD', 'Location', 'Division', 'FID_One_01092023_XYTableToPoint5', 
            'NEAR_FC', 'pPf', 'MSmalaria_num', 'Smalaria_num', 'MSmalaria_any', 'Smalaria_any', 
            'pPf_pos_num', 'mPf_pos_num', 'pPf_pos_any', 'mPf_pos_any', 'OBJECTID_1', 'Shape_Leng'
        ]
        X = df.drop(columns=cols_to_drop, errors='ignore')

        # 결측치 처리
        valid_indices = df['pPf'].notna()
        Y = Y[valid_indices].reset_index(drop=True)
        X = X.loc[valid_indices].reset_index(drop=True)

        # 더미 변수 변환
        X = pd.get_dummies(X, drop_first=True, dtype=float)
        X = X.fillna(X.mean())
        
        # 변수 이름 저장
        feature_names = X.columns

        # --- 2. 독립변수 표준화 (Standard Scaling) ---
        # LASSO, Ridge 등 페널티 기반 모델에는 필수적인 전처리 과정입니다.
        print("\n독립변수를 표준화합니다...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # --- 3. LassoCV를 이용한 모델 훈련 및 최적 alpha 찾기 ---
        print("LassoCV를 사용하여 교차검증으로 최적의 alpha를 찾고 모델을 훈련합니다...")
        # cv=20은 20-fold cross-validation을 의미합니다.
        lasso_cv = LassoCV(cv=20, random_state=42, max_iter=100000)
        lasso_cv.fit(X_scaled, Y)
        
        print("모델 훈련 완료.")
        
        # --- 4. 결과 출력 ---
        print(f"\n- 최적의 alpha: {lasso_cv.alpha_:.6f}")

        # 회귀계수가 0이 아닌, 즉 LASSO가 최종 선택한 변수들을 추출합니다.
        selected_coeffs = lasso_cv.coef_
        selected_features = feature_names[selected_coeffs != 0]
        selected_coeffs = selected_coeffs[selected_coeffs != 0]

        print(f"- LASSO가 선택한 변수의 개수: {len(selected_features)}")

        # 결과를 보기 좋게 데이터프레임으로 만듭니다.
        results = pd.DataFrame({
            'Variable': selected_features,
            'Coefficient': selected_coeffs
        }).sort_values(by='Coefficient', ascending=False)
        
        print("\n--- LASSO 회귀분석 최종 선택 변수 및 회귀계수 ---")
        print(results.to_string())

    except FileNotFoundError:
        print(f"\n[오류] '{filepath}' 파일을 찾을 수 없습니다.")
        print("이 파이썬 스크립트와 CSV 파일이 동일한 폴더에 있는지 확인해주세요.")
    except Exception as e:
        print(f"\n분석 중 예상치 못한 오류가 발생했습니다: {e}")

# --- 분석 실행 ---
if __name__ == '__main__':
    perform_lasso_regression()