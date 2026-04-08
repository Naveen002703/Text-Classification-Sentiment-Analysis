import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download NLTK resources (first time only)
nltk.download('punkt')
nltk.download('stopwords')

st.set_page_config(page_title="Sentiment Analysis", layout="wide")

st.title("📝 Lab Program 9: NLP – Sentiment Analysis")
st.subheader("Text Classification using TF-IDF + Logistic Regression")

# ------------------------------------------------
# Text Preprocessing Function
# ------------------------------------------------
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

# ------------------------------------------------
# Upload Dataset
# ------------------------------------------------
st.sidebar.header("Upload Dataset")
file = st.sidebar.file_uploader("Upload CSV (must contain 'text' and 'label' columns)", type=["csv"])

if file is not None:
    df = pd.read_csv(file)

    st.subheader("📌 Dataset Preview")
    st.write(df.head())

    if "text" in df.columns and "label" in df.columns:

        # Preprocess Text
        st.subheader("🔄 Text Preprocessing")
        df["clean_text"] = df["text"].apply(preprocess_text)
        st.write(df[["text", "clean_text"]].head())

        # ------------------------------------------------
        # TF-IDF Vectorization
        # ------------------------------------------------
        vectorizer = TfidfVectorizer()
        X = vectorizer.fit_transform(df["clean_text"])
        y = df["label"]

        # ------------------------------------------------
        # Train-Test Split
        # ------------------------------------------------
        test_size = st.slider("Select Test Size (%)", 10, 40, 20) / 100

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        # ------------------------------------------------
        # Train Model
        # ------------------------------------------------
        if st.button("Train Model"):

            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            # Evaluation
            accuracy = accuracy_score(y_test, y_pred)

            st.subheader("📊 Model Evaluation")
            st.metric("Accuracy", round(accuracy, 4))

            # Confusion Matrix
            st.subheader("🔎 Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)

            fig, ax = plt.subplots()
            cax = ax.matshow(cm)
            plt.title("Confusion Matrix")
            plt.colorbar(cax)

            for (i, j), val in np.ndenumerate(cm):
                ax.text(j, i, val, ha='center', va='center')

            st.pyplot(fig)

            # Classification Report
            st.subheader("📋 Classification Report")
            st.text(classification_report(y_test, y_pred))

            # Save model and vectorizer
            import pickle
            pickle.dump(model, open("sentiment_model.pkl", "wb"))
            pickle.dump(vectorizer, open("tfidf_vectorizer.pkl", "wb"))

            st.success("Model saved successfully!")

    else:
        st.error("Dataset must contain 'text' and 'label' columns.")

# ------------------------------------------------
# Predict New Text
# ------------------------------------------------
st.markdown("---")
st.subheader("🔍 Predict Sentiment")

user_input = st.text_area("Enter text for sentiment prediction:")

if st.button("Predict Sentiment"):

    import pickle

    try:
        model = pickle.load(open("sentiment_model.pkl", "rb"))
        vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

        clean_input = preprocess_text(user_input)
        vector_input = vectorizer.transform([clean_input])

        prediction = model.predict(vector_input)[0]

        st.success(f"Predicted Sentiment: {prediction}")

    except:
        st.warning("Train the model first!")

# ------------------------------------------------
# Theory Section
# ------------------------------------------------
st.markdown("---")
st.subheader("📘 Theory Explanation")

st.markdown("""
### 🔹 Text Preprocessing Steps

1️⃣ Lowercasing  
2️⃣ Remove special characters  
3️⃣ Tokenization  
4️⃣ Stopword removal  

---

### 🔹 TF-IDF (Term Frequency – Inverse Document Frequency)

\[
TF-IDF = TF \times IDF
\]

- Measures importance of words  
- Reduces impact of common words  

---

### 🔹 Logistic Regression for NLP

Used for binary/multi-class classification.

Applies sigmoid/softmax function to predict class probabilities.

---

### 📊 Applications

- Movie review sentiment analysis  
- Spam detection  
- Product review classification  
- Social media analysis  
""")