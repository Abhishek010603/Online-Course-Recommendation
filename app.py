import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Online Course Recommendation System",
    layout="centered"
)

st.title("🎓 Online Course Recommendation System")

# -----------------------------
# Load Data (FIXED)
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "online_course_recommendation_v2.xlsx")

@st.cache_data
def load_data():
    return pd.read_excel(DATA_PATH)   # ✅ STRING PATH

df = load_data()

# -----------------------------
# Preprocessing
# -----------------------------
df['certification_offered'] = df['certification_offered'].map({'Yes': 1, 'No': 0})
df['study_material_available'] = df['study_material_available'].map({'Yes': 1, 'No': 0})

df['difficulty_level'] = df['difficulty_level'].map({
    'Beginner': 1,
    'Intermediate': 2,
    'Advanced': 3
})

df['popularity_score'] = (
    df['rating'] * 0.7 +
    df['enrollment_numbers'].rank(pct=True) * 0.3
)

# -----------------------------
# Model
# -----------------------------
features = [
    'course_duration_hours',
    'certification_offered',
    'difficulty_level',
    'course_price',
    'feedback_score',
    'study_material_available'
]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[features])

model = NearestNeighbors(metric='cosine', algorithm='brute')
model.fit(scaled_features)

# -----------------------------
# Recommendation Function
# -----------------------------
def recommend(course_name, top_n=5):
    match = df[df['course_name'].str.lower() == course_name.lower()]
    if match.empty:
        return pd.DataFrame()

    idx = match.index[0]
    _, indices = model.kneighbors(
        scaled_features[idx].reshape(1, -1),
        n_neighbors=top_n + 10
    )

    recs = df.iloc[indices.flatten()[1:]]
    recs = recs.sort_values(by=['popularity_score', 'rating'], ascending=False)

    return recs[['course_name', 'difficulty_level', 'course_price', 'rating']].head(top_n)

# -----------------------------
# UI
# -----------------------------
course = st.selectbox(
    "Select a course",
    sorted(df['course_name'].unique())
)

if st.button("Recommend"):
    result = recommend(course)
    st.dataframe(result)