import pandas as pd
import re
from collections import Counter
import os

# --- 설정 부분 ---
# 사용자가 변환할 파일 이름입니다. 'new.csv'로 미리 설정해두었습니다.
# 스크립트와 같은 폴더에 파일을 두어야 합니다.
INPUT_FILENAME = 'new.csv' 

# 변환 후 저장될 파일 이름입니다.
OUTPUT_FILENAME = 'transformed_data.csv'
# -----------------


def transform_data(input_file, output_file):
    """
    Wide format 데이터를 Long format으로 변환하는 함수.
    """
    # 1. 파일 존재 여부 확인
    if not os.path.exists(input_file):
        print(f"❌ 오류: '{input_file}' 파일을 찾을 수 없습니다.")
        print("스크립트와 동일한 폴더에 파일이 있는지, 파일 이름이 정확한지 확인해주세요.")
        return

    print(f"'{input_file}' 파일을 읽고 있습니다...")
    
    try:
        # 2. CSV 파일 읽기
        # 파일 인코딩을 'cp949' 또는 'utf-8'로 시도합니다.
        try:
            df_wide = pd.read_csv(input_file, encoding='utf-8')
        except UnicodeDecodeError:
            df_wide = pd.read_csv(input_file, encoding='cp949')
        
        # 이전 파일과 같이 상위 2줄을 건너뛸 필요가 있다면 아래 라인의 주석을 해제하세요.
        # df_wide = pd.read_csv(input_file, skiprows=2, encoding='cp949')

        print("✅ 파일 읽기 완료.")
    except Exception as e:
        print(f"❌ 파일을 읽는 중 오류가 발생했습니다: {e}")
        return

    print("데이터 변환을 시작합니다...")
    try:
        # 3. 변환할 변수(stubnames)를 동적으로 찾습니다.
        # (예: ht0, ht2... -> 'ht'를 찾아냄)
        stubs = []
        prefixes = [re.match(r'([^\d\W]+[^\d]*)(\d+)$', col) for col in df_wide.columns]
        prefix_counts = Counter([p.group(1) for p in prefixes if p])
        
        # 두 번 이상 나타나는 변수들을 변환 대상으로 선택합니다.
        stubs = [prefix for prefix, count in prefix_counts.items() if count > 1]
        
        if not stubs:
            print("❌ 오류: 변환할 컬럼을 찾지 못했습니다. 컬럼 이름이 '변수명+숫자' 형식인지 확인해주세요.")
            return
            
        print(f"✔️ 변환 대상 변수를 찾았습니다 (예: {stubs[:5]}...).")

        # 4. wide 포맷에서 long 포맷으로 데이터 변환
        # 고정되는 기준 컬럼(id_vars)을 식별합니다.
        value_vars = [col for col in df_wide.columns if any(col.startswith(s) for s in stubs)]
        id_vars = [col for col in df_wide.columns if col not in value_vars]
        
        df_long = pd.wide_to_long(
            df_wide,
            stubnames=stubs,
            i=id_vars,
            j='week', # 새로 생성될 시간 컬럼 (주)
            sep='',
            suffix='\\d+'
        ).reset_index()
        
        # 5. 결과 정렬
        if 'StudyID' in df_long.columns:
            df_long = df_long.sort_values(by=['StudyID', 'week']).reset_index(drop=True)

        # 6. 결과 파일로 저장
        df_long.to_csv(output_file, index=False, encoding='utf-8-sig')
        
        print("\n---")
        print("🎉 **데이터 변환이 성공적으로 완료되었습니다!** 🎉")
        print(f"결과가 '{output_file}' 파일로 저장되었습니다.")

    except Exception as e:
        print(f"❌ 데이터 처리 중 오류가 발생했습니다: {e}")


# --- 스크립트 실행 ---
if __name__ == "__main__":
    transform_data(INPUT_FILENAME, OUTPUT_FILENAME)