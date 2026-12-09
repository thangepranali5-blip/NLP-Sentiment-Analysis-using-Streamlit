Movie Review Sentiment Analysis 🎬
Have you ever finished watching a movie and wanted to know whether other people loved it or disliked it? This project explores that idea using Natural Language Processing (NLP) and Machine Learning.

I built this project to understand how computers can work with written reviews and identify the sentiment behind them. The application takes a movie review as input and predicts whether its sentiment is Positive or Negative.

The project also includes a simple Streamlit interface, so users can try their own reviews without running the model code manually.
✨ What this project does
- Accepts a movie-review dataset through the Streamlit application.
- Displays a preview of the uploaded data.
- Cleans review text by removing HTML tags and punctuation.
- Converts text to lowercase and removes English stopwords.
- Uses CountVectorizer to convert text into numerical features.
- Splits the data into training and testing sets.
- Trains a Logistic Regression classification model.
- Evaluates the model using accuracy, a classification report, and a confusion matrix.
- Allows users to enter a new review and predict its sentiment.
🧰 Tools and technologies
Tool / Library	How it is used
Python	Main programming language
Pandas	Loading and working with the dataset
Scikit-learn	Text vectorization, model training, and evaluation
CountVectorizer	Converting review text into numerical features
Logistic Regression	Predicting Positive or Negative sentiment
Streamlit	Building the interactive web application
Matplotlib	Displaying the confusion matrix


🔄 Project workflow
1. Load the dataset – Upload the movie-review dataset in the application.
2. Explore the data – View review text and sentiment labels.
3. Clean the text – Remove HTML tags and punctuation, convert text to lowercase, and split it into words.
4. Remove stopwords – Remove common English words that are not useful for this classification task.
5. Convert text into features – Use CountVectorizer to represent reviews as numerical data.
6. Split the dataset – Separate the data into training and testing sets.
7. Train the model – Train a Logistic Regression classifier using the training data.
8. Evaluate the model – Check accuracy, classification metrics, and the confusion matrix on the test data.
9. Predict a new review – Enter a review in the Streamlit app to get a Positive or Negative prediction.
📁 Project structure
NLP-Sentiment-Analysis/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
The dataset is not included in this repository. You upload it when you run the application.
📊 Dataset format
The Streamlit application expects a CSV file with these two columns:
Column	Description
text	The movie review
label	Sentiment label: 0 for Negative and 1 for Positive


Note about the dataset filename: The application currently reads an uploaded CSV file. If your dataset is named test.txt, make sure it is actually a comma-separated file with the required text and label columns, and save or rename it as test.csv before uploading. A plain text file will need different loading code.
🚀 Run the project on your computer
1. Clone the repository
git clone https://github.com/YOUR_USERNAME/NLP-Sentiment-Analysis.git
Replace YOUR_USERNAME with your GitHub username.
2. Open the project folder
cd NLP-Sentiment-Analysis
3. (Recommended) Create a virtual environment
python -m venv .venv
On Windows, activate it with:
.venv\Scripts\activate
4. Install the required libraries
python -m pip install -r requirements.txt
5. Start the Streamlit application
python -m streamlit run app.py
6. Open the application
Streamlit will show a local address in the terminal, usually:
http://localhost:8501
Open that address in your browser and upload your dataset from the sidebar.
🧪 Try a review
After the model has trained, enter a review such as:
The movie was fantastic. The story was interesting and the acting was excellent.
Click Predict Sentiment to see the model's prediction.

The prediction depends on the dataset used to train the model. It is a machine-learning estimate, not a guarantee that every review will be classified correctly.
📈 Model evaluation
The application displays:
- Accuracy: the proportion of test examples classified correctly.
- Classification report: precision, recall, and F1-score for each sentiment class.
- Confusion matrix: a breakdown of correct and incorrect predictions for both classes.
The actual evaluation results depend on the dataset uploaded when the application runs. No fixed accuracy score is claimed in this README.
💡 What I learned
Working on this project helped me practise the main steps of an NLP classification workflow: preparing text, removing stopwords, transforming words into numerical features, training a machine-learning model, evaluating predictions, and presenting the result through a small web application.

It also helped me understand how an NLP model can be connected to a user-friendly interface.
🔮 Possible future improvements
- Compare Logistic Regression with other classification algorithms.
- Experiment with TF-IDF features and different text preprocessing approaches.
- Add more evaluation visualizations.
- Improve handling of negation and context in reviews.
- Deploy the Streamlit application so it can be accessed online.
