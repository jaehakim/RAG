import streamlit as st
import pandas as pd
import numpy as np

# 앱 제목 설정
st.title('나의 첫 Streamlit 대시보드 🚀')

# 사이드바 위젯
st.sidebar.header('설정')
data_size = st.sidebar.slider('데이터 개수 선택', 10, 100, 50)

# 데이터 생성
chart_data = pd.DataFrame(
    np.random.randn(data_size, 3),
    columns=['A', 'B', 'C']
)

# 데이터 출력 및 차트 표시
st.subheader('데이터 요약')
st.write(chart_data.describe())

st.subheader('라인 차트 시각화')
st.line_chart(chart_data)

# 사용자 입력 받기
name = st.text_input('이름을 입력하세요')
if st.button('인사하기'):
    st.success(f'안녕하세요, {name}님! Streamlit의 세계에 오신 것을 환영합니다.')



