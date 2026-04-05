import streamlit as st
import joblib
import string
import os

# Set page configuration first
st.set_page_config(
    page_title="SpamAI Shield",
    page_icon="🛡️",
    layout="centered"
)

# Custom CSS for modern design and glassmorphism
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top right, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        color: white;
    }
    .main-header {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        font-size: 3.5rem;
        background: -webkit-linear-gradient(45deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #A0AEC0;
        text-align: center;
        margin-bottom: 2rem;
        font-family: 'Inter', sans-serif;
    }
    .stTextArea textarea {
        background-color: transparent !important;
        color: white !important;
        caret-color: white !important;
        font-size: 1.1rem;
    }
    .stTextArea [data-baseweb="textarea"], .stTextArea [data-baseweb="base-input"] {
        background-color: #16213e !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        color: white !important;
    }
    .stTextArea [data-baseweb="textarea"]:focus-within {
        border-color: #4ECDC4 !important;
        box-shadow: 0 0 10px rgba(78, 205, 196, 0.3) !important;
    }
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #FF6B6B 0%, #FF8E53 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.8rem 2rem !important;
        font-weight: bold !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
        margin-top: 10px !important;
        font-size: 1.1rem !important;
    }
    div.stButton > button:first-child:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 5px 15px rgba(255, 107, 107, 0.4) !important;
    }
    .prediction-box {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        margin-top: 25px;
        animation: fadeIn 0.5s ease-in-out;
        font-family: 'Inter', sans-serif;
    }
    .prediction-box h2 {
        margin: 0;
        font-size: 2rem;
    }
    .prediction-box p {
        margin-top: 10px;
        font-size: 1.1rem;
        opacity: 0.9;
    }
    .spam {
        background: rgba(255, 107, 107, 0.1);
        border: 2px solid #FF6B6B;
        color: #FF6B6B;
    }
    .ham {
        background: rgba(78, 205, 196, 0.1);
        border: 2px solid #4ECDC4;
        color: #4ECDC4;
    }
    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(10px); }
        100% { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    model_path = 'model/spam_model.pkl'
    vec_path = 'model/tfidf_vectorizer.pkl'
    if os.path.exists(model_path) and os.path.exists(vec_path):
        model = joblib.load(model_path)
        vectorizer = joblib.load(vec_path)
        return model, vectorizer
    return None, None

def clean_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    return text

def main():
    st.markdown('<div class="main-header">SpamAI Shield</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Email Threat Detection</div>', unsafe_allow_html=True)
    
    model, vectorizer = load_models()
    
    if model is None:
        st.error("⚠️ AI Models not found! Please make sure to run `python train_model.py` to train the model first.")
        return

    # Text Input
    email_text = st.text_area("Analyze Email or Message Content:", height=200, placeholder="Paste the suspicious email text here...")

    if st.button("Analyze Threat Level"):
        if not email_text.strip():
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("AI is analyzing the content..."):
                cleaned = clean_text(email_text)
                vectorized_text = vectorizer.transform([cleaned])
                prediction = model.predict(vectorized_text)[0]
                
                probs = model.predict_proba(vectorized_text)[0]
                
                # prediction: 1 is spam, 0 is ham
                if prediction == 1:
                    confidence = probs[1] * 100
                    st.markdown(f'''
                    <div class="prediction-box spam">
                        <h2>🚨 SPAM DETECTED</h2>
                        <p>Our AI is {confidence:.1f}% confident this is spam/malicious.</p>
                    </div>
                    ''', unsafe_allow_html=True)
                else:
                    confidence = probs[0] * 100
                    st.markdown(f'''
                    <div class="prediction-box ham">
                        <h2>✅ SAFE (HAM)</h2>
                        <p>Our AI is {confidence:.1f}% confident this message is safe.</p>
                    </div>
                    ''', unsafe_allow_html=True)

if __name__ == '__main__':
    main()
