SMS Spam Detection Project :
A machine learning project that classifies SMS messages as spam or ham (not spam) using Logistic Regression and TF-IDF vectorization.
 Project Overview
This project implements a text classification system to detect spam messages in SMS data. It uses scikit-learn's Logistic Regression model with TF-IDF (Term Frequency-Inverse Document Frequency) features to achieve accurate spam detection.
Features :

Data Loading & Preprocessing: Clean and prepare SMS spam dataset
Model Training: Train a Logistic Regression classifier with TF-IDF features
Model Evaluation: Comprehensive metrics including accuracy, precision, recall, and F1-score
Command-line Prediction: Predict spam/ham for individual messages
Web Interface: Interactive Streamlit app for easy spam detection

Installation :
Prerequisites :

Python 3.7+
pip

Setup

Clone the repository:

bashgit clone <your-repo-url>
cd spam_detection_project

Install required packages:

bashpip install -r requirements.txt
Required packages:

pandas
scikit-learn
joblib
streamlit


Create project structure:

bashmkdir -p data/raw models

Download the dataset:

Place the SMS spam CSV file in data/raw/spam.csv
Dataset should contain columns: v1 (label: ham/spam) and v2 (text message)



 Project Structure
spam_detection_project/
│
├── data/
│   └── raw/
│       └── spam.csv          # Raw spam dataset
│
├── models/
│   ├── spam_model.joblib     # Trained model (generated)
│   └── tfidf.joblib          # TF-IDF vectorizer (generated)
│
├── data_loader.py            # Data loading utilities
├── train.py                  # Model training script
├── evaluate.py               # Model evaluation script
├── predict.py                # CLI prediction tool
├── app.py                    # Streamlit web app
└── README.md                 # This file
Usage 
1. Train the Model
Train the spam detection model on your dataset:
bashpython train.py
This will:

Load and preprocess the data
Split into train/test sets (80/20)
Train a Logistic Regression model
Save the model and vectorizer to models/
Display evaluation metrics

Note: Update the CSV path in train.py (line 51) to match your data location.
2. Evaluate the Model
Evaluate the trained model on the test set:
bashpython evaluate.py
This displays:

Accuracy
Precision
Recall
F1-score
Confusion matrix

3. Predict Individual Messages
Classify a single message using the command line:
bashpython predict.py "Congratulations! You've won a $1000 gift card. Click here to claim."
Output example:
Message:
Congratulations! You've won a $1000 gift card. Click here to claim.

Prediction:
SPAM (spam probability: 0.9542)
4. Run the Web App
Launch the interactive Streamlit web interface:
bashstreamlit run app.py
This opens a browser window where you can:

Enter any SMS message
Get instant spam/ham prediction
View spam probability score

 Model Details
Algorithm

Classifier: Logistic Regression
Features: TF-IDF (Term Frequency-Inverse Document Frequency)
Class Balancing: Enabled (class_weight="balanced")

TF-IDF Configuration

Lowercase conversion enabled
English stop words removed
N-gram range: (1, 2) - unigrams and bigrams
Minimum document frequency: 2

Training Parameters

Train/test split: 80/20
Random state: 42 (for reproducibility)
Stratified sampling (preserves class distribution)
Maximum iterations: 1000

 Performance Metrics
The model is evaluated using:

Accuracy: Overall correctness
Precision: Spam predictions that are actually spam
Recall: Actual spam messages correctly identified
F1-score: Harmonic mean of precision and recall
Confusion Matrix: Detailed classification breakdown

 Dataset
The project uses the SMS Spam Collection dataset, which contains:

SMS messages labeled as 'ham' (legitimate) or 'spam'
Original columns: v1 (label), v2 (message text)
Encoding: Latin-1

Label Encoding:

ham → 0 (not spam)
spam → 1 (spam)

 Customization
Modify Model Parameters
Edit train.py to adjust:

TF-IDF parameters (n-grams, min_df, max_df)
Model hyperparameters (C, penalty, solver)
Train/test split ratio

Update Data Path
Change the CSV path in:

train.py (line 51)
evaluate.py (line 18)

 Requirements
Create a requirements.txt file with:
pandas>=1.3.0
scikit-learn>=1.0.0
joblib>=1.0.0
streamlit>=1.10.0
 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.
 License
This project is open source and available under the MIT License.
 Acknowledgments

SMS Spam Collection Dataset from UCI Machine Learning Repository
scikit-learn for machine learning tools
Streamlit for the web interface framework

 Contact
For questions or feedback, please open an issue on GitHub.

Happy Spam Detecting! 