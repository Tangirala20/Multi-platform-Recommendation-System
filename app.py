import streamlit as st
import pandas as pd
import json
import os
import re
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Transformer AI Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# =====================================================
# FILES
# =====================================================

USER_FILE = "users.json"
WATCH_HISTORY_FILE = "watch_history.json"

# =====================================================
# SESSION STATE
# =====================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "full_name" not in st.session_state:
    st.session_state.full_name = ""

if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "login"

# =====================================================
# CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-image: url("https://images.unsplash.com/photo-1489599849927-2ee91cede3ba");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

.main::before {
    content: "";
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: rgba(0,0,0,0.82);
    z-index: -1;
}

.title {
    text-align: center;
    font-size: 60px;
    color: white;
    font-weight: bold;
    margin-top: 20px;
    font-family: Georgia;
}

.subtitle {
    text-align: center;
    color: #d3d3d3;
    font-size: 22px;
    margin-bottom: 30px;
}

.card {
    background-color: rgba(20,20,20,0.92);
    padding: 15px;
    border-radius: 15px;
    text-align: center;
    color: white;
    margin-bottom: 20px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.5);
}

.stButton > button {
    width: 100%;
    background-color: #e50914;
    color: white;
    border: none;
    border-radius: 8px;
    font-size: 15px;
    font-weight: bold;
    padding: 10px;
}

label {
    color: white !important;
    font-size: 18px !important;
    font-weight: bold !important;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    df = pd.read_csv("movies.csv")

    df.columns = df.columns.str.strip().str.lower()

    df.fillna("", inplace=True)

    return df

df = load_data()

# =====================================================
# REMOVE JIO
# =====================================================

if 'platform' in df.columns:
    df = df[df['platform'] != "jio"]

# =====================================================
# CLEAN DATA
# =====================================================

df['title'] = df['title'].astype(str)

df['type'] = (
    df['type']
    .astype(str)
    .str.strip()
    .str.lower()
)

df['genres'] = (
    df['genres']
    .astype(str)
    .str.strip()
    .str.lower()
)

df['platform'] = (
    df['platform']
    .astype(str)
    .str.strip()
    .str.lower()
)

df['cast'] = df['cast'].astype(str)

df['overview'] = df['overview'].astype(str)

# =====================================================
# FEATURES
# =====================================================

df['combined_features'] = (

    df['genres'] + ' ' +

    df['cast'] + ' ' +

    df['overview']
)

# =====================================================
# TRANSFORMER MODEL
# =====================================================

@st.cache_resource
def load_transformer_model():

    model = SentenceTransformer(
        'all-MiniLM-L6-v2'
    )

    return model

model = load_transformer_model()

# =====================================================
# EMBEDDINGS
# =====================================================

@st.cache_data
def create_embeddings(features):

    embeddings = model.encode(
        features.tolist(),
        show_progress_bar=True
    )

    return embeddings

movie_embeddings = create_embeddings(
    df['combined_features']
)

# =====================================================
# SIMILARITY MATRIX
# =====================================================

similarity = cosine_similarity(
    movie_embeddings
)

# =====================================================
# USERS
# =====================================================

def load_users():

    if os.path.exists(USER_FILE):

        with open(USER_FILE, "r") as f:

            return json.load(f)

    return {}

def save_users(users):

    with open(USER_FILE, "w") as f:

        json.dump(users, f, indent=4)

# =====================================================
# CLEAN NAME
# =====================================================

def clean_name(name):

    cleaned = re.sub(
        r'[^a-zA-Z ]',
        '',
        name
    )

    cleaned = cleaned.strip()

    if cleaned == "":

        return "User"

    return cleaned.title()

# =====================================================
# WATCH HISTORY
# =====================================================

def load_watch_history():

    if os.path.exists(WATCH_HISTORY_FILE):

        with open(WATCH_HISTORY_FILE, "r") as f:

            return json.load(f)

    return {}

def save_watch_history(username, movie):

    history = load_watch_history()

    if username not in history:

        history[username] = []

    if movie not in history[username]:

        history[username].append(movie)

    with open(WATCH_HISTORY_FILE, "w") as f:

        json.dump(
            history,
            f,
            indent=4
        )

# =====================================================
# POSTERS
# =====================================================

poster_dict = {

    "dark":
    "https://image.tmdb.org/t/p/w500/5LozIKyjwJmQ3RlYzZOmx3x7L4x.jpg",

    "stranger things":
    "https://image.tmdb.org/t/p/w500/49WJfeN0moxb9IPfGn8AIqMGskD.jpg",

    "money heist":
    "https://image.tmdb.org/t/p/w500/reEMJA1uzscCbkpeRJeTT2bjqUp.jpg",

    "deadpool":
    "https://image.tmdb.org/t/p/w500/fSRb7vyIP8rQpL0I47P3qUsEKX3.jpg",

    "black panther":
    "https://image.tmdb.org/t/p/w500/uxzzxijgPIY7slzFvMotPv8wjKA.jpg",

    "vikings":
    "https://image.tmdb.org/t/p/w500/bQLrHIRNEkE3PdIWQrZHynQZazu.jpg",

    "the boys":
    "https://image.tmdb.org/t/p/w500/stTEycfG9928HYGEISBFaG1ngjM.jpg",

    "daredevil":
    "https://image.tmdb.org/t/p/w500/QWbPaDxiB6LW2LjASknzYBvjMj.jpg",

    "bridgerton":
    "https://image.tmdb.org/t/p/w500/luoKpgVwi1E5nQsi7W0UuKHu2Rq.jpg",

    "black mirror":
    "https://image.tmdb.org/t/p/w500/7PRddO7z7mcPi21nZTCMGShAyy1.jpg",

    "1899":
    "https://image.tmdb.org/t/p/w500/q2fY4kMXKoGv4CQf310MCxpXlRI.jpg",

    "you":
    "https://image.tmdb.org/t/p/w500/oANi0vEE92nuijiZQgPZ88FSonz.jpg",

    "the witcher":
    "https://image.tmdb.org/t/p/w500/cZ0d3rtvXPVvuiX22sP79K3Hmjz.jpg",

    "house of the dragon":
    "https://image.tmdb.org/t/p/w500/z2yahl2uefxDCl0nogcRBstwruJ.jpg",

    "friends":
    "https://image.tmdb.org/t/p/w500/2koX1xLkpTQM4IZebYvKysFW1Nh.jpg",

    "suits":
    "https://image.tmdb.org/t/p/w500/vQiryp6LioFxQThywxbC6TuoDjy.jpg",

    "grey's anatomy":
    "https://image.tmdb.org/t/p/w500/daSFbrt8QCXV2hSwB0hqYjbj681.jpg"
}

def fetch_poster(title):

    title = title.lower().strip()

    return poster_dict.get(

        title,

        "https://via.placeholder.com/300x450.png?text=No+Image"
    )

# =====================================================
# GOOGLE LINK
# =====================================================

def get_watch_link(title):

    search_title = title.replace(
        " ",
        "+"
    )

    return (
        f"https://www.google.com/search?q=watch+{search_title}"
    )

# =====================================================
# RECOMMEND
# =====================================================

def recommend(
    platform,
    content_type,
    genre
):

    filtered_df = df[

        (df['platform'] == platform)

        &

        (df['type'] == content_type)

        &

        (df['genres'].str.contains(genre))
    ]

    recommendations = []

    for idx in filtered_df.index:

        similarity_scores = list(
            enumerate(similarity[idx])
        )

        similarity_scores = sorted(

            similarity_scores,

            key=lambda x: x[1],

            reverse=True
        )

        for movie in similarity_scores:

            movie_index = movie[0]

            recommended = df.iloc[movie_index]

            if (

                recommended['platform'] == platform

                and

                recommended['type'] == content_type

                and

                genre in recommended['genres']

                and

                recommended['title']
                not in [
                    x['title']
                    for x in recommendations
                ]
            ):

                recommendations.append(
                    recommended
                )

            if len(recommendations) == 3:

                break

        if len(recommendations) == 3:

            break

    return recommendations

# =====================================================
# PERSONALIZED RECOMMEND
# =====================================================

def personalized_recommend(username):

    history = load_watch_history()

    if username not in history:

        return []

    watched = history[username]

    recommendations = []

    for movie_title in watched[-5:]:

        if movie_title not in df['title'].values:

            continue

        idx = df[
            df['title'] == movie_title
        ].index[0]

        sim_scores = list(
            enumerate(similarity[idx])
        )

        sim_scores = sorted(

            sim_scores,

            key=lambda x: x[1],

            reverse=True

        )[1:15]

        for score in sim_scores:

            movie_idx = score[0]

            movie = df.iloc[movie_idx]

            if (

                movie['title'] not in watched

                and

                movie['title']
                not in [
                    x['title']
                    for x in recommendations
                ]
            ):

                recommendations.append(movie)

            if len(recommendations) == 6:

                break

    return recommendations[:6]

# =====================================================
# LOGIN / SIGNUP
# =====================================================

if not st.session_state.logged_in:

    st.markdown(
        '<div class="title">Transformer AI Recommendation System</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Netflix Style Transformer Recommendation Engine</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns([3,1,1,3])

    with col2:

        if st.button("Login"):

            st.session_state.auth_mode = "login"

    with col3:

        if st.button("Signup"):

            st.session_state.auth_mode = "signup"

    users = load_users()

    # LOGIN

    if st.session_state.auth_mode == "login":

        st.subheader("Login")

        username = st.text_input("Username")

        password = st.text_input(
            "Password",
            type="password"
        )

        if st.button("Login Now"):

            if (

                username in users

                and

                users[username]["password"] == password
            ):

                st.session_state.logged_in = True

                st.session_state.username = username

                st.session_state.full_name = users[
                    username
                ]["name"]

                st.rerun()

            else:

                st.error(
                    "Invalid Username or Password"
                )

    # SIGNUP

    else:

        st.subheader("Signup")

        full_name = st.text_input("Full Name")

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=100
        )

        email = st.text_input("Email")

        new_user = st.text_input("Create Username")

        new_password = st.text_input(
            "Create Password",
            type="password"
        )

        if st.button("Create Account"):

            if new_user in users:

                st.error(
                    "User already exists"
                )

            else:

                users[new_user] = {

                    "name": full_name,

                    "age": age,

                    "email": email,

                    "password": new_password
                }

                save_users(users)

                st.success(
                    "Account Created Successfully"
                )

# =====================================================
# HOME
# =====================================================

else:

    col1, col2 = st.columns([8,1])

    with col1:

        st.markdown(
            f'<div class="title">Welcome {clean_name(st.session_state.full_name)}</div>',
            unsafe_allow_html=True
        )

    with col2:

        if st.button("Logout"):

            st.session_state.logged_in = False

            st.rerun()

    # =====================================================
    # PERSONALIZED SECTION
    # =====================================================

    st.subheader("Personalized Recommendations")

    personalized = personalized_recommend(
        st.session_state.username
    )

    if len(personalized) > 0:

        cols = st.columns(3)

        for idx, movie in enumerate(personalized):

            with cols[idx % 3]:

                st.image(
                    fetch_poster(movie['title']),
                    use_container_width=True
                )

                st.markdown(
                    f"""
                    <div class="card">

                    <h3>{movie['title']}</h3>

                    <p><b>Genre:</b>
                    {movie['genres'].title()}</p>

                    <p><b>Cast:</b>
                    {movie['cast'].title()}</p>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

    # =====================================================
    # FILTERS
    # =====================================================

    st.subheader("Choose Preferences")

    platforms = sorted(
        df['platform'].unique()
    )

    platform = st.selectbox(
        "Select Platform",
        platforms
    )

    content_type = st.selectbox(
        "Select Type",
        sorted(df['type'].unique())
    )

    genres = sorted(

        df[
            (df['platform'] == platform)

            &

            (df['type'] == content_type)
        ]['genres']

        .dropna()

        .astype(str)

        .unique()
    )

    genre_options = [

        g.title()

        for g in genres

        if g.strip() != ""
    ]

    selected_genre = st.selectbox(
        "Select Genre",
        genre_options
    )

    selected_genre = selected_genre.lower()

    # =====================================================
    # RECOMMENDATIONS
    # =====================================================

    if st.button("Get Recommendations"):

        recommendations = recommend(

            platform,

            content_type,

            selected_genre
        )

        cols = st.columns(3)

        for idx, movie in enumerate(recommendations):

            with cols[idx]:

                st.image(
                    fetch_poster(movie['title']),
                    use_container_width=True
                )

                st.markdown(
                    f"""
                    <div class="card">

                    <h3>{movie['title']}</h3>

                    <p><b>Platform:</b>
                    {movie['platform'].title()}</p>

                    <p><b>Genre:</b>
                    {movie['genres'].title()}</p>

                    <p><b>Cast:</b>
                    {movie['cast'].title()}</p>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

                watch_link = get_watch_link(
                    movie['title']
                )

                st.markdown(
                    f"""
                    <a href="{watch_link}" target="_blank">
                        <button style="
                            width:100%;
                            background-color:#e50914;
                            color:white;
                            border:none;
                            padding:10px;
                            border-radius:8px;
                            font-size:16px;
                            font-weight:bold;
                            cursor:pointer;
                        ">
                            Watch Now
                        </button>
                    </a>
                    """,
                    unsafe_allow_html=True
                )

                save_watch_history(
                    st.session_state.username,
                    movie['title']
                )