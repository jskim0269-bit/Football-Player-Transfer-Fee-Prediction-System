import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="축구 이적료 예측 시스템", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load('football_value_model.pkl')

try:
    model = load_model()
except FileNotFoundError:
    st.error("오류: 모델 파일이 없습니다. 먼저 train_model.py를 실행하여 모델을 학습시켜주세요.")
    st.stop()

st.title("⚽ 축구 선수 적정 이적료 예측 시스템")
st.markdown("데이터 기반 머신러닝(랜덤 포레스트)을 통해 거품 없는 실제 시장 가치를 산출합니다.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("신체 및 기본 정보")
    age = st.slider("나이 (Age)", 16, 45, 25)
    overall = st.slider("종합 능력치 (Overall)", 40, 99, 75)

with col2:
    st.subheader("세부 퍼포먼스")
    pace = st.slider("스피드 (Pace)", 20, 99, 70)
    passing = st.slider("패스 능력 (Passing)", 20, 99, 70)

st.divider()

if st.button("적정 이적료 산출하기", type="primary", use_container_width=True):
    input_data = pd.DataFrame({'Age': [age], 'Overall': [overall], 'Pace': [pace], 'Passing': [passing]})
    prediction = model.predict(input_data)[0]
    
    st.success("분석 완료!")
    st.metric(label="AI 예측 적정 시장 가치", value=f"€ {prediction:,.0f}")