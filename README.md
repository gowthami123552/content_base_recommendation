
# Personalized Content Recommendation System

## Project Overview

The Personalized Content Recommendation System is an NLP-based application that recommends relevant news articles to users based on their reading history and interests.

The system uses TF-IDF feature extraction and Cosine Similarity to identify articles that are similar to a user's previously clicked articles.

It generates the Top 5 personalized article recommendations and provides a popularity-based recommendation strategy for new users.

## Problem Statement

Users consume a large amount of online content every day. Finding relevant articles among thousands of available articles can be difficult.

This project aims to build a personalized recommendation system that understands user interests and suggests relevant articles automatically.

## Objectives

- Analyze news articles and user interaction data.
- Clean and preprocess textual data.
- Extract text features using TF-IDF.
- Build user profiles using reading history.
- Calculate similarity using Cosine Similarity.
- Generate Top 5 personalized recommendations.
- Evaluate recommendations using Precision@5 and Recall@5.
- Handle new users using a cold-start strategy.

## Dataset

Dataset: Microsoft News Dataset (MIND)

Files used:

- news.tsv
- behaviors.tsv

### News Dataset Features

| Column | Description |
|---|---|
| article_id | Unique news article identifier |
| category | Article category |
| subcategory | Article subcategory |
| title | Article headline |
| description | Article description |
| url | Article URL |
| entities | Article entity information |
| clicked_entities | Clicked entity information |

### Behavior Dataset Features

| Column | Description |
|---|---|
| impression_id | Unique impression identifier |
| user_id | User identifier |
| timestamp | Interaction timestamp |
| history | Previously clicked articles |
| impressions | Displayed articles and click labels |

Note: MIND provides click and non-click labels rather than explicit Read, Like, and Skip interactions.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
- NLP
- TF-IDF
- Cosine Similarity
- Streamlit
- Joblib

## Project Workflow

1. Data Loading
2. Data Understanding
3. Missing Value Analysis
4. Duplicate Analysis
5. Exploratory Data Analysis
6. Text Preprocessing
7. TF-IDF Feature Extraction
8. User Profile Creation
9. Cosine Similarity Calculation
10. Personalized Recommendations
11. Precision@5 and Recall@5 Evaluation
12. Cold-Start Handling
13. Data Visualization
14. Model and Component Saving
15. Streamlit Application Development

## Recommendation Approach

### Content-Based Filtering

The system represents each news article using TF-IDF vectors.

It creates user profiles by averaging the TF-IDF vectors of previously clicked articles.

Cosine Similarity compares the user profile with available article vectors.

The system ranks articles based on similarity scores and excludes previously clicked articles.

### Cold-Start Strategy

For users without reading history, the application recommends popular articles.

Users can also select their preferred news categories to receive category-based recommendations.

## Evaluation Metrics

### Precision@5

Measures the proportion of relevant articles among the five recommended articles.

### Recall@5

Measures the proportion of relevant test articles retrieved in the top five recommendations.

Actual evaluation scores should be added after running the final leakage-safe evaluation.

## Project Structure

Personalized_Content_Recommendation/

- train.ipynb
- app.py
- requirements.txt
- README.md
- models/
  - tfidf_vectorizer.pkl
  - tfidf_matrix.pkl
  - articles_data.pkl
  - user_profiles.pkl
  - user_consumed_articles.pkl
  - article_id_to_index.pkl
  - article_click_counts.pkl

## Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

Move into the project directory:

cd Personalized_Content_Recommendation

Install dependencies:

pip install -r requirements.txt

## Run the Application

streamlit run app.py

## Application Features

- User ID-based personalized recommendations
- Top 5 relevant news articles
- Article similarity scores
- Category-based recommendations
- Popular article recommendations for new users

## Limitations

- The system depends on users' historical click information.
- New users may not receive personalized recommendations immediately.
- TF-IDF does not understand deeper semantic relationships between words.
- Popularity-based recommendations may favor frequently clicked articles.
- Clicks do not always indicate user satisfaction.

## Future Improvements

- Implement Word2Vec or transformer-based embeddings.
- Explore hybrid recommendation techniques.
- Incorporate user feedback and explicit preferences.
- Use real-time trending news.
- Improve recommendation diversity.
- Evaluate using a strictly separated training and test dataset.

## Author

Developed as an NLP and Machine Learning recommendation system project.
