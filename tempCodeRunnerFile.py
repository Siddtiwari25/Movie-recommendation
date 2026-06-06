import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import glob
import random

# --- PAGE CONFIG ---
st.set_page_config(page_title="CineMatch AI Pro", page_icon="🎬", layout="wide")

# --- CINEMATIC CSS ---
st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); color: white; }
    .main-title {
        font-size: 60px !important; font-weight: 800 !important; text-align: center;
        color: #fff; text-shadow: 0px 0px 30px #ff0080; margin-bottom: 0px;
        animation: fadeInDown 1s ease-out;
    }
    .sub-title { text-align: center; color: #bbb; font-size: 20px; margin-bottom: 40px; }
    .badge-movie { background: #007bff; color: white; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: bold; }
    .badge-web { background: #8a2be2; color: white; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: bold; }
    .badge-tv { background: #28a745; color: white; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: bold; }
    .movie-card {
        background: rgba(255, 255, 255, 0.07); backdrop-filter: blur(15px);
        border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 20px;
        padding: 20px; text-align: center; transition: all 0.3s ease;
        height: 180px; display: flex; flex-direction: column;
        justify-content: center; animation: slideUp 0.6s ease-out forwards; opacity: 0;
    }
    .movie-card:hover {
        transform: translateY(-10px); background: rgba(255, 255, 255, 0.15);
        box-shadow: 0px 10px 30px rgba(255, 0, 128, 0.3); border-color: #ff0080;
    }
    .movie-name { font-size: 18px; font-weight: bold; color: #fff; margin-bottom: 10px; }
    .movie-score { font-size: 14px; color: #ff0080; font-weight: bold; }
    @keyframes fadeInDown { from { opacity: 0; transform: translateY(-30px); } to { opacity: 1; transform: translateY(0); } }
    @keyframes slideUp { from { opacity: 0; transform: translateY(50px); } to { opacity: 1; transform: translateY(0); } }
    .stButton>button {
        background: linear-gradient(45deg, #ff0080, #7928ca); color: white;
        border: none; border-radius: 20px; padding: 10px 20px; font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# --- DATA ENGINE ---
@st.cache_data
def load_data():
    current_dir = os.path.dirname(__file__)
    csv_files = glob.glob(os.path.join(current_dir, "*.csv"))
    if not csv_files: 
        st.error("❌ No CSV files found in the folder!")
        st.stop()

    all_dfs = []
    for f in csv_files:
        try:
            all_dfs.append(pd.read_csv(f))
        except:
            pass
    
    if not all_dfs:
        st.error("❌ Could not read any CSV files.")
        st.stop()

    df = pd.concat(all_dfs, ignore_index=True)
    df.columns = df.columns.str.strip().str.lower()
    
    # --- ULTIMATE TITLE DETECTION ---
    title_col = None
    # 1. Check for exact matches
    for alt in ['title', 'movie name', 'series title', 'name']:
        if alt in df.columns:
            title_col = alt
            break
    
    # 2. If not found, search for any column containing "title" or "name"
    if not title_col:
        for col in df.columns:
            if 'title' in col or 'name' in col:
                title_col = col
                break
    
    # 3. Last Resort: Use the first column in the CSV
    if not title_col:
        title_col = df.columns[0]
        st.warning(f"⚠️ Could not find a title column. Using '{title_col}' as title.")

    # Rename whatever we found to 'title'
    df = df.rename(columns={title_col: 'title'})
    df = df.fillna('')

    # Smart Categorization
    type_col = next((col for col in df.columns if col in ['type', 'category']), None)
    if type_col:
        df['content_type'] = df[type_col].astype(str).str.title()
    else:
        def guess_type(row):
            text = (str(row['title']) + " " + str(row.get('genres', '')) + " " + str(row.get('genre', ''))).lower()
            if any(w in text for w in ['series', 'season', 'webseries']): return 'Webseries'
            if any(w in text for w in ['tv serial', 'daily', 'soap']): return 'TV Serial'
            return 'Movie'
        df['content_type'] = df.apply(guess_type, axis=1)

    # Tags for AI
    content_cols = ['genres', 'cast', 'directors', 'overview', 'genre', 'director', 'synopsis']
    existing_cols = [col for col in content_cols if col in df.columns]
    df['tags'] = df[existing_cols].astype(str).agg(' '.join, axis=1).str.lower()
    
    return df.drop_duplicates(subset=['title']).reset_index(drop=True)

@st.cache_resource 
def compute_similarity(df):
    tfidf = TfidfVectorizer(stop_words='english')
    matrix = tfidf.fit_transform(df['tags'])
    return cosine_similarity(matrix)

# --- APP LOGIC ---
st.markdown('<div class="main-title">🎬 CineMatch AI Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Premium Content Discovery Engine</div>', unsafe_allow_html=True)

try:
    df = load_data()
    sim_matrix = compute_similarity(df)

    tab1, tab2 = st.tabs(["🎯 AI Recommendations", "🌐 Explore Library"])

    with tab1:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            cat_list = ["All"] + sorted(df['content_type'].unique().tolist())
            category = st.selectbox("🎯 Select Category:", cat_list)
            
            all_genres = []
            for g in df['genres'].astype(str) if 'genres' in df.columns else df['genre'].astype(str) if 'genre' in df.columns else ['']:
                all_genres.extend(g.split(','))
            unique_genres = sorted(list(set([g.strip() for g in all_genres if g])))
            genre_filter = st.selectbox("🎭 Filter by Genre (Optional):", ["All"] + unique_genres)

            f_df = df if category == "All" else df[df['content_type'] == category]
            
            if f_df.empty:
                st.warning("No content available in this category.")
            else:
                selected_movie = st.selectbox("🔍 Search for a title:", f_df['title'].values)

                if st.button('✨ Find Perfect Matches'):
                    st.balloons()
                    idx = df[df['title'] == selected_movie].index[0]
                    scores = sim_matrix[idx]
                    movie_list = sorted(list(enumerate(scores)), reverse=True, key=lambda x: x[1])[1:15]
                    
                    final_recs = []
                    for m_idx, score in movie_list:
                        m_genre = df.iloc[m_idx].get('genres', '') if 'genres' in df.columns else df.iloc[m_idx].get('genre', '')
                        if genre_filter == "All" or genre_filter in m_genre:
                            final_recs.append((m_idx, score))
                        if len(final_recs) == 5: break

                    st.markdown(f"<h3 style='text-align: center; margin-top: 30px;'>Top Matches for <b>{selected_movie}</b></h3>", unsafe_allow_html=True)
                    
                    cols = st.columns(5)
                    for i, (m_idx, score) in enumerate(final_recs):
                        with cols[i]:
                            row = df.iloc[m_idx]
                            badge = "badge-movie" if row['content_type'] == 'Movie' else "badge-web" if row['content_type'] == 'Webseries' else "badge-tv"
                            st.markdown(f"""
                                <div class="movie-card" style="animation-delay: {i*0.1}s;">
                                    <span class="{badge}">{row['content_type']}</span>
                                    <div class="movie-name">{row['title']}</div>
                                    <div class="movie-score">Match: {round(score*100, 1)}%</div>
                                </div>
                            """, unsafe_allow_html=True)
                            with st.expander("View Details"):
                                st.write(f"**Genre:** {row.get('genres', row.get('genre', 'N/A'))}")
                                st.write(f"**Cast:** {row.get('cast', 'N/A')}")
                                st.write(f"**Plot:** {row.get('overview', row.get('synopsis', 'No summary available.'))}")

    with tab2:
        st.markdown("### 🎲 Random Discovery")
        if st.button("Surprise Me!"):
            random_movie = df.sample(1).iloc[0]
            st.success(f"You should watch: **{random_movie['title']}**")
            st.info(f"Genre: {random_movie.get('genres', random_movie.get('genre', 'N/A'))} | Type: {random_movie['content_type']}")
            st.write(random_movie.get('overview', random_movie.get('synopsis', 'No plot available.')))
        
        st.markdown("---")
        st.markdown("### 📚 Full Library")
        st.dataframe(df[['title', 'content_type']], use_container_width=True)

except Exception as e:
    st.error(f"Critical System Error: {e}")
    st.info("Tip: Check if your CSV file is corrupted or empty.")

st.sidebar.markdown("## 🛠️ Control Center")
st.sidebar.write("🚀 **Engine:** TF-IDF + Cosine Similarity")
st.sidebar.write("📦 **Data:** Adaptive Auto-Detection")
st.sidebar.write("🎨 **Theme:** Glassmorphism 2.0")