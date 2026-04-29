import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD


st.set_page_config(page_title="CineMatch AI", layout="wide")

st.markdown("""
    <style>
    
    .stApp {
        background-color: #0e1117;
    }
    
    
    h1, h2, h3, p, span, label, .stMarkdown {
        color: #ffffff !important;
    }


    
    [data-testid="stSidebar"] {
        background-color: #1a1c23 !important;
    }
    [data-testid="stSidebar"] .stMarkdown p, 
    [data-testid="stSidebar"] span, 
    [data-testid="stSidebar"] label {
        color: #ffffff !important;
        font-weight: bold !important;
    }
    
    
    .stButton>button {
        background: linear-gradient(45deg, #7b2ff7, #f107a3);
        color: white !important;
        font-weight: bold !important;
        border-radius: 10px;
        border: 2px solid #ffffff;
        padding: 10px 20px;
        font-size: 18px;
    }

    
    .movie-card {
        background-color: #1c1f26;
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #bb86fc;
        margin-bottom: 10px;
    }
    .card-title {
        color: #ffd700 !important; /* Gold title */
        font-weight: bold;
        font-size: 1.2rem;
    }
    </style>
    """, unsafe_allow_html=True)




@st.cache_data
def load_and_prep_data():
    try:
        movies = pd.read_csv('movies.csv')
        ratings = pd.read_csv('ratings.csv')
        matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating').fillna(0)
        sparsity = (1 - (ratings.shape[0] / (matrix.shape[0] * matrix.shape[1]))) * 100
        return movies, ratings, matrix, sparsity
    except:
        return None, None, None, None

movies_df, ratings_df, util_matrix, sparsity_val = load_and_prep_data()

if movies_df is None:
    st.error("❌ FILES MISSING: Put 'movies.csv' and 'ratings.csv' in this folder!")
    st.stop()



st.markdown('<h1 style="color:#bb86fc !important;">🎬 CineMatch: AI Movie Recommender</h1>', unsafe_allow_html=True)



st.sidebar.markdown("<h2 style='color:#bb86fc;'>📊 Data Stats</h2>", unsafe_allow_html=True)
st.sidebar.write(f"**Matrix Sparsity:** {sparsity_val:.2f}%")


col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 1. Select a Movie")
    selected_movie = st.selectbox("Type to search...", movies_df['title'].values)
    
    st.markdown("### 2. Personalize")
    user_id = st.number_input("Enter your User ID (1-610):", min_value=1, max_value=610, value=1)
    
    run_btn = st.button(" GENERATE RECOMMENDATIONS")


if run_btn:
    with col2:
        

        st.markdown("### 🔍 Movies Similar to Your Pick")
        movie_id = movies_df[movies_df['title'] == selected_movie]['movieId'].values[0]
        
        item_sim = cosine_similarity(util_matrix.T)
        item_sim_df = pd.DataFrame(item_sim, index=util_matrix.columns, columns=util_matrix.columns)
        
        similar_ids = item_sim_df[movie_id].sort_values(ascending=False).iloc[1:6]
        
        for mid, score in similar_ids.items():
            title = movies_df[movies_df['movieId'] == mid]['title'].values[0]
            st.markdown(f"""
                <div class="movie-card">
                    <span class="card-title">🎥 {title}</span><br>
                    <span style="color:white;">Match Score: {score:.2f}</span>
                </div>
            """, unsafe_allow_html=True)

        


        st.markdown(f"### 🌟 Top Picks for User #{user_id}")
        svd = TruncatedSVD(n_components=12)
        matrix_reduced = svd.fit_transform(util_matrix)
        preds = np.dot(matrix_reduced, svd.components_)
        
        user_preds = pd.Series(preds[user_id-1], index=util_matrix.columns)
        top_preds = user_preds.sort_values(ascending=False).head(5)
        
        for mid, pred_score in top_preds.items():
            title = movies_df[movies_df['movieId'] == mid]['title'].values[0]
            st.success(f"⭐ {title}")