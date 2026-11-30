
import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Personalized News Recommendation",
    page_icon="📰",
    layout="wide"
)

st.title("📰 Personalized Content Recommendation System")

st.write(
    "Discover news articles based on your reading interests "
    "using NLP and content-based filtering."
)

# ---------------------------------
# LOAD SAVED FILES
# ---------------------------------

@st.cache_resource
def load_data():

    tfidf_matrix = joblib.load(
        "models/tfidf_matrix.pkl"
    )

    articles = joblib.load(
        "models/articles_data.pkl"
    )

    user_profiles = joblib.load(
        "models/user_profiles.pkl"
    )

    user_consumed_articles = joblib.load(
        "models/user_consumed_articles.pkl"
    )

    article_click_counts = joblib.load(
        "models/article_click_counts.pkl"
    )

    return (
        tfidf_matrix,
        articles,
        user_profiles,
        user_consumed_articles,
        article_click_counts
    )


try:
    (
        tfidf_matrix,
        articles,
        user_profiles,
        user_consumed_articles,
        article_click_counts
    ) = load_data()

except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()


# ---------------------------------
# PREPARE ARTICLE POPULARITY
# ---------------------------------

if "popularity" not in articles.columns:

    articles["popularity"] = (
        articles["article_id"]
        .map(article_click_counts)
        .fillna(0)
    )


# ---------------------------------
# PERSONALIZED RECOMMENDATIONS
# ---------------------------------

def recommend_articles(user_id, top_n=5):

    if user_id not in user_profiles:
        return None

    user_profile = user_profiles[user_id]

    if user_profile is None:
        return None

    similarity_scores = cosine_similarity(
        user_profile,
        tfidf_matrix
    ).flatten()

    consumed_articles = user_consumed_articles.get(
        user_id, set()
    )

    recommendations = articles[
        [
            "article_id",
            "title",
            "category",
            "subcategory",
            "popularity"
        ]
    ].copy()

    recommendations["similarity_score"] = similarity_scores

    recommendations = recommendations[
        ~recommendations["article_id"].isin(consumed_articles)
    ]

    recommendations = recommendations.sort_values(
        by="similarity_score",
        ascending=False
    )

    return recommendations.head(top_n).reset_index(drop=True)


# ---------------------------------
# COLD-START RECOMMENDATIONS
# ---------------------------------

def cold_start_recommendations(categories=None, top_n=5):

    available_articles = articles.copy()

    if categories:
        available_articles = available_articles[
            available_articles["category"].isin(categories)
        ]

    recommendations = available_articles.sort_values(
        by=["popularity", "article_id"],
        ascending=[False, True]
    )

    return recommendations[
        [
            "article_id",
            "title",
            "category",
            "subcategory",
            "popularity"
        ]
    ].head(top_n).reset_index(drop=True)


# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.header("Recommendation Settings")

recommendation_type = st.sidebar.radio(
    "Choose recommendation type",
    [
        "Personalized Recommendations",
        "New User Recommendations"
    ]
)

top_n = st.sidebar.slider(
    "Number of recommendations",
    min_value=1,
    max_value=5,
    value=5
)


# ---------------------------------
# PERSONALIZED RECOMMENDATIONS UI
# ---------------------------------

if recommendation_type == "Personalized Recommendations":

    st.subheader("Personalized News Recommendations")

    user_id = st.text_input(
        "Enter your User ID",
        placeholder="Example: U12345"
    )

    if st.button("Get Recommendations"):

        if not user_id.strip():

            st.warning("Please enter a User ID.")

        elif user_id not in user_profiles:

            st.error("User ID not found in the dataset.")

        elif user_profiles[user_id] is None:

            st.warning(
                "This user has no reading history. "
                "Please use New User Recommendations."
            )

        else:

            recommendations = recommend_articles(
                user_id,
                top_n
            )

            if recommendations.empty:

                st.warning("No unseen articles available.")

            else:

                st.success("Recommendations generated successfully!")

                for index, row in recommendations.iterrows():

                    st.markdown("---")

                    st.markdown(
                        f"### {index + 1}. {row['title']}"
                    )

                    st.write(
                        f"**Category:** {row['category']}"
                    )

                    st.write(
                        f"**Subcategory:** {row['subcategory']}"
                    )

                    st.metric(
                        "Similarity Score",
                        f"{row['similarity_score']:.4f}"
                    )

                    st.caption(
                        f"Article ID: {row['article_id']}"
                    )


# ---------------------------------
# COLD-START UI
# ---------------------------------

else:

    st.subheader("Recommendations for New Users")

    st.write(
        "Choose your preferred news category "
        "or explore the most popular articles."
    )

    categories = sorted(
        articles["category"].dropna().unique().tolist()
    )

    selected_categories = st.multiselect(
        "Select your interests",
        categories
    )

    if st.button("Explore Articles"):

        recommendations = cold_start_recommendations(
            selected_categories,
            top_n
        )

        if recommendations.empty:

            st.warning("No articles found for the selected categories.")

        else:

            st.success("Popular articles generated successfully!")

            for index, row in recommendations.iterrows():

                st.markdown("---")

                st.markdown(
                    f"### {index + 1}. {row['title']}"
                )

                st.write(
                    f"**Category:** {row['category']}"
                )

                st.write(
                    f"**Subcategory:** {row['subcategory']}"
                )

                st.write(
                    f"**Popularity:** {int(row['popularity'])} clicks"
                )

                st.caption(
                    f"Article ID: {row['article_id']}"
                )


# ---------------------------------
# FOOTER
# ---------------------------------

st.markdown("---")

st.caption(
    "Developed using Python, NLP, TF-IDF, "
    "Cosine Similarity and Streamlit."
)
