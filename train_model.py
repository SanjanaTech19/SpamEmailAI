import pandas as pd
import numpy as np
import string
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import os

def clean_text(text):
    # Convert to lowercase
    text = text.lower()
    # Remove punctuation
    text = "".join([char for char in text if char not in string.punctuation])
    return text

def main():
    data_path = 'data/SMSSpamCollection'
    
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        print("Please run target download_data.py first.")
        return

    print("Loading dataset...")
    # The SMS Spam Collection is a tab-separated file with two columns: label and message.
    df = pd.read_csv(data_path, sep='\t', header=None, names=['label', 'message'])
    
    # Map labels: ham -> 0, spam -> 1
    df['label_num'] = df.label.map({'ham':0, 'spam':1})
    
    print("Preprocessing text...")
    df['clean_message'] = df['message'].apply(clean_text)
    
    print("Vectorizing data...")
    # Initialize TF-IDF Vectorizer
    # stop_words='english' removes common words like 'the', 'is', 'in'
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(df['clean_message'])
    y = df['label_num']
    
    # Split into Train and Test sets
    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Naive Bayes Model...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    print("Evaluating Model...")
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print(f"Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, predictions, target_names=['Ham (0)', 'Spam (1)']))
    
    # Save the model and vectorizer
    print("Saving model and vectorizer...")
    os.makedirs('model', exist_ok=True)
    joblib.dump(model, 'model/spam_model.pkl')
    joblib.dump(vectorizer, 'model/tfidf_vectorizer.pkl')
    print("Saved to model/ directory successfully!")

if __name__ == '__main__':
    main()
