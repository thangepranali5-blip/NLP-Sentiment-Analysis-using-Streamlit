import re
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Movie Review Sentiment Analysis")
st.write(
    "This application uses NLP preprocessing, CountVectorizer, and "
    "Logistic Regression to classify movie reviews as Positive or Negative."
)


# -----------------------------
# Text preprocessing
# -----------------------------
STOP_WORDS = set(ENGLISH_STOP_WORDS)

def preprocess_text(text):
    """Clean a review using the same main steps as the notebook."""
    text = str(text)
    text = re.sub(r"<.*?>", "", text)          # Remove HTML tags
    text = re.sub(r"[^a-zA-Z\s]", "", text)    # Keep letters and spaces
    tokens = text.lower().split()              # Lowercase and tokenize
    tokens = [word for word in tokens if word not in STOP_WORDS]
    return " ".join(tokens)


# -----------------------------
# Dataset upload
# -----------------------------
st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload your Test.csv file",
    type=["csv"],
    help="The CSV must contain 'text' and 'label' columns.",
)

if uploaded_file is None:
    st.info("Upload your **Test.csv** file from the sidebar to start.")
    st.markdown(
        """
        **Required CSV columns**
        - `text`: movie review
        - `label`: sentiment label (`0` = Negative, `1` = Positive)

        Your notebook loads `/content/Test.csv`. In this Streamlit version,
        upload that same CSV file using the sidebar.
        """
    )
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

required_columns = {"text", "label"}
missing_columns = required_columns - set(df.columns)
if missing_columns:
    st.error(
        "The uploaded CSV is missing these required columns: "
        + ", ".join(sorted(missing_columns))
    )
    st.stop()

df = df[["text", "label"]].dropna().copy()
df["text"] = df["text"].astype(str)

if df.empty:
    st.error("The CSV does not contain any usable rows.")
    st.stop()

# The original notebook expects labels 0 and 1.
labels = set(df["label"].unique())
if not labels.issubset({0, 1, "0", "1"}):
    st.error(
        "This project expects labels 0 and 1. Use 0 for Negative "
        "and 1 for Positive."
    )
    st.stop()

df["label"] = df["label"].astype(int)
if df["label"].nunique() != 2:
    st.error("The dataset must contain both classes: 0 and 1.")
    st.stop()

st.subheader("1. Dataset Overview")
c1, c2, c3 = st.columns(3)
c1.metric("Total reviews", f"{len(df):,}")
c2.metric("Negative reviews (0)", f"{(df['label'] == 0).sum():,}")
c3.metric("Positive reviews (1)", f"{(df['label'] == 1).sum():,}")

with st.expander("View dataset", expanded=True):
    st.dataframe(df.head(100), use_container_width=True)

# -----------------------------
# Preprocessing
# -----------------------------
st.subheader("2. Text Preprocessing")
df["cleaned_text"] = df["text"].apply(preprocess_text)

with st.expander("See original and cleaned reviews"):
    st.dataframe(df[["text", "cleaned_text", "label"]].head(10),
                 use_container_width=True)

# Remove rows that became empty after preprocessing.
usable_df = df[df["cleaned_text"].str.strip().ne("")].copy()
if len(usable_df) < 5:
    st.error("Not enough non-empty reviews to train the model.")
    st.stop()

# -----------------------------
# Feature extraction
# -----------------------------
st.subheader("3. Convert Text into Numbers")
vectorizer = CountVectorizer(binary=True)
try:
    X = vectorizer.fit_transform(usable_df["cleaned_text"])
except ValueError as exc:
    st.error(f"Could not create text features. Check your review text. Details: {exc}")
    st.stop()

y = usable_df["label"]
st.write(f"**Count Matrix Shape:** {X.shape[0]} rows × {X.shape[1]} features")
st.caption("CountVectorizer converts words into numerical features. binary=True records whether a word appears.")

# -----------------------------
# Train/test split and model
# -----------------------------
st.subheader("4. Train Logistic Regression Model")

test_size_percent = st.sidebar.slider(
    "Test data percentage",
    min_value=10,
    max_value=40,
    value=20,
    step=5,
)
test_size = test_size_percent / 100

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y,
    )
except ValueError as exc:
    st.error(f"Could not split the dataset. Add more examples per class. Details: {exc}")
    st.stop()

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

m1, m2, m3 = st.columns(3)
m1.metric("Training samples", f"{X_train.shape[0]:,}")
m2.metric("Testing samples", f"{X_test.shape[0]:,}")
m3.metric("Model accuracy", f"{accuracy * 100:.2f}%")

st.success("Model trained successfully!")

# -----------------------------
# Evaluation
# -----------------------------
st.subheader("5. Model Evaluation")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Negative", "Positive"],
    output_dict=True,
    zero_division=0,
)
report_df = pd.DataFrame(report).transpose()
st.write("**Classification Report**")
st.dataframe(report_df.round(3), use_container_width=True)

fig, ax = plt.subplots()
ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix(y_test, y_pred, labels=[0, 1]),
    display_labels=["Negative", "Positive"],
).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Confusion Matrix")
st.pyplot(fig)
plt.close(fig)

# -----------------------------
# Predict new review
# -----------------------------
st.subheader("6. Predict Sentiment of Your Own Review")
review_text = st.text_area(
    "Enter a movie review:",
    placeholder="Example: The movie was fantastic and the acting was outstanding.",
    height=120,
)

if st.button("Predict Sentiment", type="primary"):
    if not review_text.strip():
        st.warning("Please enter a review first.")
    else:
        cleaned = preprocess_text(review_text)
        if not cleaned:
            st.warning("The review has no usable words after preprocessing.")
        else:
            vectorized = vectorizer.transform([cleaned])
            prediction = int(model.predict(vectorized)[0])
            sentiment = "Positive 😊" if prediction == 1 else "Negative 😞"
            st.markdown(f"### Predicted Sentiment: {sentiment}")
            st.caption(f"Cleaned review: {cleaned}")

st.divider()
st.caption("Project workflow: Text Cleaning → Stopword Removal → CountVectorizer → Train/Test Split → Logistic Regression → Evaluation → Prediction")
