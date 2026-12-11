import streamlit as st
import pandas as pd
import joblib
from tensorflow import keras

st.set_page_config(page_title="당뇨 위험 미리보기", page_icon="🩺")


@st.cache_resource
def load_assets():
    model = keras.models.load_model("model.keras")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


model, scaler = load_assets()

st.title("🩺 당뇨 위험 미리보기")
st.caption("⚠️ 진단이 아닌 참고용입니다.")
st.write("건강검진 수치 8개를 입력하면 당뇨 위험도(%)와 단계를 알려 줍니다.")

col1, col2 = st.columns(2)
with col1:
    pregnancies = st.number_input("임신 횟수", min_value=0, max_value=17, value=1, step=1)
    glucose = st.number_input("혈당 (Glucose)", min_value=0.0, max_value=199.0, value=100.0)
    blood_pressure = st.number_input("혈압 (BloodPressure)", min_value=0.0, max_value=122.0, value=70.0)
    skin = st.number_input("피부두께 (SkinThickness)", min_value=0.0, max_value=99.0, value=20.0)
with col2:
    insulin = st.number_input("인슐린 (Insulin)", min_value=0.0, max_value=846.0, value=80.0)
    bmi = st.number_input("BMI", min_value=0.0, max_value=67.1, value=25.0)
    dpf = st.number_input("당뇨 가족력 지수 (DiabetesPedigreeFunction)",
                          min_value=0.078, max_value=2.42, value=0.4, format="%.3f")
    age = st.number_input("나이", min_value=21, max_value=81, value=30, step=1)

st.caption("정상 범위의 수치를 입력해 주세요. 범위를 벗어나면 입력되지 않습니다.")

if st.button("위험도 확인하기"):
    columns = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
               "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
    x = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin,
                       insulin, bmi, dpf, age]], columns=columns)
    x_scaled = scaler.transform(x)
    pct = float(model.predict(x_scaled, verbose=0)[0][0]) * 100

    st.subheader(f"당뇨 위험도: {pct:.1f}%")
    st.progress(min(int(pct), 100))

    if pct < 40:
        st.success("단계: 낮음")
    elif pct <= 60:
        st.warning("단계: 보통")
        st.warning("판단이 애매한 구간입니다. 재검사를 권장합니다.")
    else:
        st.error("단계: 높음")

    st.info("결과와 관계없이 걱정되면 가까운 보건소나 병원에서 상담하세요.")
