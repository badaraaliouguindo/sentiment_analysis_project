import streamlit as st
import pickle
import numpy as np
import re
import nltk
import tensorflow as tf
import plotly.graph_objects as go
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
from keras.layers import Layer

# ========================= CONFIG =========================
MAX_LEN = 100

st.set_page_config(
    page_title="Sentiment Analysis Pro",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    * {
        margin: 0;
        padding: 0;
    }
    
    body {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f1f5f9;
    }
    
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    }
    
    /* Header Styling */
    .header-container {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 20px 40px rgba(59, 130, 246, 0.15);
    }
    
    .header-title {
        color: #ffffff;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    
    .header-subtitle {
        color: #dbeafe;
        font-size: 1rem;
        font-weight: 400;
    }
    
    /* Input Card */
    .input-card {
        background: rgba(30, 41, 59, 0.8);
        backdrop-filter: blur(10px);
        padding: 2rem;
        border-radius: 12px;
        border: 1px solid rgba(59, 130, 246, 0.3);
        margin-bottom: 1.5rem;
    }
    
    /* Result Cards */
    .result-positive {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.1) 0%, rgba(34, 197, 94, 0.05) 100%);
        border: 2px solid #22c55e;
        padding: 2rem;
        border-radius: 12px;
        box-shadow: 0 10px 30px rgba(34, 197, 94, 0.1);
    }
    
    .result-negative {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.1) 0%, rgba(239, 68, 68, 0.05) 100%);
        border: 2px solid #ef4444;
        padding: 2rem;
        border-radius: 12px;
        box-shadow: 0 10px 30px rgba(239, 68, 68, 0.1);
    }
    
    .result-title {
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .result-score {
        font-size: 3rem;
        font-weight: 800;
        margin-top: 1rem;
        font-family: monospace;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1rem;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);
        width: 100%;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        box-shadow: 0 8px 25px rgba(59, 130, 246, 0.4);
        transform: translateY(-2px);
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(59, 130, 246, 0.1);
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-radius: 8px;
    }
    
    /* Text Area */
    .stTextArea textarea {
        background: rgba(30, 41, 59, 0.6);
        color: #f1f5f9;
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-radius: 8px;
    }
    
    .stTextArea textarea:focus {
        border-color: #3b82f6;
        box-shadow: 0 0 10px rgba(59, 130, 246, 0.3);
    }
    
    /* Metrics */
    .metric-label {
        font-size: 0.875rem;
        color: #cbd5e1;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    .metric-value {
        font-size: 1.5rem;
        color: #3b82f6;
        font-weight: 700;
    }
    
</style>
""", unsafe_allow_html=True)

# ========================= NLTK SETUP =========================
@st.cache_resource
def setup_nltk():
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")

    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet")

setup_nltk()

# ========================= LOAD RESOURCES =========================
class SelfAttention(Layer):
    def __init__(self, **kwargs):
        super(SelfAttention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name="attention_weight",
            shape=(input_shape[-1], input_shape[-1]),
            initializer="glorot_uniform",
            trainable=True
        )
        self.b = self.add_weight(
            name="attention_bias",
            shape=(input_shape[-1],),
            initializer="zeros",
            trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):
        scores = tf.tanh(tf.matmul(inputs, self.W) + self.b)
        weights = tf.nn.softmax(scores, axis=1)
        return inputs * weights

    def compute_output_shape(self, input_shape):
        return input_shape

@st.cache_resource
def load_resources():
    model = load_model(
        "sentiment_bac_model.h5",
        compile=False,
        custom_objects={"SelfAttention": SelfAttention}
    )

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    return model, tokenizer

model, tokenizer = load_resources()

# ========================= PREPROCESSING =========================
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    
    words = text.split()
    words = [
        lemmatizer.lemmatize(w)
        for w in words
        if w not in stop_words
    ]
    
    return " ".join(words)

def get_sentiment_label(proba: float) -> str:
    """Return sentiment label based on probability"""
    return "POSITIVE" if proba >= 0.5 else "NEGATIVE"

def get_sentiment_emoji_color(is_positive: bool) -> tuple:
    """Return emoji and color for sentiment"""
    if is_positive:
        return "checkmark", "#22c55e", "rgb(34, 197, 94)"
    else:
        return "x", "#ef4444", "rgb(239, 68, 68)"

# ========================= UI - HEADER =========================
st.markdown("""
<div class="header-container">
    <div class="header-title">Sentiment Analysis Pro</div>
    <div class="header-subtitle">Advanced AI-powered sentiment analysis using Bi-LSTM, Self-Attention & CNN</div>
</div>
""", unsafe_allow_html=True)

# ========================= UI - INPUT SECTION =========================
col1, col2 = st.columns([3, 1])

with col1:
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.write("### Enter Your Review")
    user_text = st.text_area(
        label="Your text",
        height=150,
        placeholder="Example: The phone is terrible and the battery dies quickly...",
        label_visibility="collapsed"
    )
    st.markdown('</div>', unsafe_allow_html=True)

# ========================= PREDICTION LOGIC =========================
predict_clicked = col2.button("Analyze", use_container_width=True)

if predict_clicked:
    if not user_text.strip():
        st.error("Please enter a review text to analyze.")
    else:
        # Show loading spinner
        with st.spinner("Analyzing sentiment..."):
            clean = clean_text(user_text)
            seq = tokenizer.texts_to_sequences([clean])
            padded = pad_sequences(
                seq,
                maxlen=MAX_LEN,
                padding="post",
                truncating="post"
            )
            
            proba = float(model.predict(padded, verbose=0)[0][0])
        
        # ========================= RESULTS DISPLAY =========================
        is_positive = proba >= 0.5
        sentiment_label = get_sentiment_label(proba)
        emoji, hex_color, rgb_color = get_sentiment_emoji_color(is_positive)
        
        # Main result card
        result_class = "result-positive" if is_positive else "result-negative"
        
        st.markdown(f"""
        <div class="{result_class}">
            <div class="result-title">
                {'Positive Review' if is_positive else 'Negative Review'}
            </div>
            <div class="result-score">{proba:.1%}</div>
            <div style="color: #cbd5e1; margin-top: 0.5rem;">
                Confidence in {sentiment_label} sentiment
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Metrics and details
        st.markdown("---")
        
        col_left, col_mid, col_right = st.columns(3)
        
        with col_left:
            st.markdown(f'<div class="metric-label">Positive Score</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-value">{proba:.3f}</div>', unsafe_allow_html=True)
        
        with col_mid:
            st.markdown(f'<div class="metric-label">Negative Score</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-value">{1-proba:.3f}</div>', unsafe_allow_html=True)
        
        with col_right:
            st.markdown(f'<div class="metric-label">Classification</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-value">{sentiment_label}</div>', unsafe_allow_html=True)
        
        # Visualization
        st.markdown("### Confidence Distribution")
        
        fig = go.Figure(data=[
            go.Bar(
                x=['Positive', 'Negative'],
                y=[proba, 1-proba],
                marker=dict(
                    color=['#22c55e', '#ef4444'],
                    line=dict(color=['#16a34a', '#dc2626'], width=2)
                ),
                text=[f'{proba:.1%}', f'{1-proba:.1%}'],
                textposition='auto',
                textfont=dict(color='white', size=14, family='monospace'),
                hovertemplate='<b>%{x}</b><br>Score: %{y:.3f}<extra></extra>'
            )
        ])
        
        fig.update_layout(
            showlegend=False,
            hovermode='x unified',
            plot_bgcolor='rgba(15, 23, 42, 0.5)',
            paper_bgcolor='rgba(15, 23, 42, 0)',
            font=dict(color='#f1f5f9', family='sans-serif'),
            margin=dict(l=0, r=0, t=0, b=0),
            height=300,
            xaxis=dict(showgrid=False, zeroline=False),
            yaxis=dict(showgrid=True, gridcolor='rgba(59, 130, 246, 0.2)', zeroline=False)
        )
        
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
        
        with st.expander("View Processing Details", expanded=False):
            st.write("#### Original Text")
            st.info(user_text)
            
            st.write("#### Cleaned & Processed Text")
            st.code(clean, language="text")
            
            st.write("#### Processing Steps")
            st.write("""
            1. Converted to lowercase
            2. Removed URLs and web links
            3. Removed numbers
            4. Removed special characters
            5. Tokenized into words
            6. Removed stopwords
            7. Applied lemmatization
            """)
            
            st.write("#### Model Information")
            st.write(f"""
            - **Architecture**: Bi-LSTM + Self-Attention + CNN
            - **Max Sequence Length**: {MAX_LEN}
            - **Vocabulary Size**: 50,000 tokens
            - **Word2Vec Dimensions**: 100
            - **Model Accuracy**: 88.78%
            - **AUC-ROC**: 0.949
            """)
