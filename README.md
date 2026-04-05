# SpamAI Shield 🛡️

An end-to-end Machine Learning AI Web Application designed to automatically detect and flag spam emails and text messages with high accuracy. 

![SpamApp](https://img.shields.io/badge/Status-Complete-brightgreen)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red)

## Overview
This project was built as an Artificial Intelligence demonstration. It uses Natural Language Processing (NLP) combined with traditional Machine Learning techniques to achieve high accuracy in distinguishing between standard messages (Ham) and malicious messages (Spam).

The application features a sleek, fully responsive dark-mode UI built with glassmorphism design principles.

## Features
- **Automated Data Fetching**: Includes a script to pull the official UCI SMS Spam Collection dataset directly.
- **Robust NLP Pipeline**: Preprocesses messy text data by stripping punctuation and converting text features into mathematical vectors using Scikit-Learn's `TfidfVectorizer`.
- **Fast Classification**: Uses a `MultinomialNB` (Naive Bayes) model trained specifically for textual probability classification.
- **Modern Web Interface**: Built with Streamlit and custom CSS for a beautiful, reactive user experience.
- **Real-Time Confidence Scoring**: The AI doesn't just guess; it tells you exactly how confident it is in its prediction (e.g. 98.5%).

## Getting Started Locally

### 1. Requirements
Ensure you have Python installed, then install the dependencies:
```powershell
pip install -r requirements.txt
```

### 2. Download Data & Train the Model
You first need to teach the AI what spam looks like by creating the `.pkl` files:
```powershell
# Downloads the dataset into the /data folder
python download_data.py

# Trains the naive bayes classifier and saves it to the /model folder
python train_model.py
```

### 3. Run the App
Once the model is trained, spin up the web interface:
```powershell
streamlit run app.py
```
Then navigate to `http://localhost:8501`.

## Cloud Deployment
This application is fully compatible with **Streamlit Community Cloud**. It can be deployed in minutes by linking your GitHub repository and pointing it to `app.py`. No manual model compilation is needed if you push the `/model/` directory alongside your code.

## Tech Stack
- **Data Manipulation**: Pandas, Numpy
- **Machine Learning**: Scikit-Learn, NLTK
- **Frontend / Deployment**: Streamlit
