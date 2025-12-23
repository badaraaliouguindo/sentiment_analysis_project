# Sentiment Analysis with BiLSTM, Self-Attention, and CNN

A deep learning project for binary sentiment analysis using Amazon product reviews. This application classifies product reviews as positive or negative using an advanced neural network architecture combining BiLSTM, Self-Attention mechanisms, and CNN layers.

## Project Overview

This project develops and deploys a sentiment analysis model trained on Amazon product reviews. The model employs a sophisticated architecture that combines recurrent neural networks (BiLSTM), attention mechanisms, and convolutional layers to achieve high classification accuracy.

**Key Metrics:**
- Accuracy: 88.78%
- ROC-AUC: 0.949
- Precision (Positive): 0.89
- Recall (Positive): 0.94
- F1-Score (Positive): 0.91

## Dataset

**Source:** Amazon Product Reviews Dataset

**Original Dataset:**
- Total Reviews: 194,439
- Products: 10,429
- Features: review_id, asin, reviewer_id, reviewer_name, helpful, reviewer_rating, review_title, review_body, review_date, product_category

**Filtering Process:**
The dataset was filtered to create a binary classification task by:
1. Removing reviews with overall rating = 3 (neutral reviews)
2. Categorizing reviews as:
   - **Negative:** overall rating <= 2 (24,943 reviews)
   - **Positive:** overall rating >= 4 (148,657 reviews)

**Final Dataset:** 173,600 reviews (Class imbalance ratio: 5.96)

## Data Preprocessing

The text preprocessing pipeline includes 6 key steps:

1. **Lowercase Conversion:** Convert all text to lowercase for consistency
2. **HTML Tag Removal:** Remove HTML entities and tags
3. **URL Removal:** Eliminate URLs from review text
4. **Special Character Removal:** Keep only alphanumeric characters and spaces
5. **Stopword Removal:** Remove English stopwords using NLTK
6. **Lemmatization:** Reduce words to their base form using NLTK

```python
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)
```

## Word2Vec Embeddings

**Configuration:**
- Vocabulary Size: 50,000 words
- Embedding Dimension: 100
- Training Algorithm: Skip-gram
- Window Size: 5
- Minimum Word Frequency: 5

The Word2Vec model learns distributed representations of words, capturing semantic and syntactic relationships. The embeddings are trained on the cleaned review corpus and used as input to the neural network.

## Model Architecture

### Network Structure

The model combines three powerful architectures:

```
Input (Sequence of word indices)
    ↓
Embedding Layer (50,000 × 100)
    ↓
Bidirectional LSTM (128 units)
    ↓
Self-Attention Layer (Custom)
    ↓
Convolutional Layer (64 filters, kernel size 3)
    ↓
Global Max Pooling
    ↓
Dense Layer (128 units, ReLU)
    ↓
Dropout (0.5)
    ↓
Output Layer (1 unit, Sigmoid)
```

### Component Details

**1. Bidirectional LSTM (128 units)**
- Processes sequences in both forward and backward directions
- Captures long-term dependencies and context
- Output shape: (batch_size, sequence_length, 256)

**2. Self-Attention Layer**
Mathematical formulation:
```
Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V
```
Where:
- Query (Q), Key (K), Value (V) are linear projections of the LSTM output
- Dimension: 64
- Enables the model to focus on relevant parts of the sequence

**3. Convolutional Layer**
- 64 filters with kernel size 3
- Captures local features and patterns
- ReLU activation
- Output shape: (batch_size, sequence_length - 2, 64)

**4. Global Max Pooling**
- Selects maximum value across each filter
- Reduces dimensionality from (sequence_length - 2, 64) to (64,)

**5. Dense Layer (128 units)**
- ReLU activation
- Fully connected layer for feature transformation
- Dropout rate: 0.5 (prevents overfitting)

**6. Output Layer**
- 1 unit with Sigmoid activation
- Binary classification output: [0, 1]
- 0 = Negative sentiment, 1 = Positive sentiment

## Training Configuration

**Hyperparameters:**
- Optimizer: Adam (learning rate: 0.001)
- Loss Function: Binary Crossentropy with class weights
- Batch Size: 64
- Epochs: 40
- Validation Split: 20%
- Early Stopping: Yes (patience: 5)

**Class Weights:**
Due to class imbalance (5.96:1 ratio), weighted loss is applied:
- Negative class weight: 3.55
- Positive class weight: 0.58

**Data Split:**
- Training set: 138,880 samples (80%)
- Validation set: 34,720 samples (20%)
- Test set: 173,600 samples (10% for final evaluation)

## Model Performance

### Overall Metrics

| Metric | Score |
|--------|-------|
| Accuracy | 88.78% |
| ROC-AUC | 0.949 |
| Precision (Positive) | 0.89 |
| Precision (Negative) | 0.82 |
| Recall (Positive) | 0.94 |
| Recall (Negative) | 0.71 |
| F1-Score (Positive) | 0.91 |
| F1-Score (Negative) | 0.76 |

### Confusion Matrix

|  | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actually Negative** | 4,963 (TN) | 2,025 (FP) |
| **Actually Positive** | 1,652 (FN) | 26,048 (TP) |

**Interpretation:**
- True Negatives (TN): 4,963 - Correctly identified negative reviews
- False Positives (FP): 2,025 - Negative reviews misclassified as positive
- False Negatives (FN): 1,652 - Positive reviews misclassified as negative
- True Positives (TP): 26,048 - Correctly identified positive reviews

### Learning Curves

The model exhibits four distinct training phases:

1. **Initial Learning (Epochs 1-5):** Rapid accuracy improvement as the model learns basic patterns
2. **Convergence (Epochs 6-20):** Steady refinement of learned features and attention mechanisms
3. **Fine-tuning (Epochs 21-35):** Gradual optimization with diminishing returns
4. **Plateau (Epochs 36-40):** Model stabilization with minimal improvement

## Project Structure

```
sentiment_analysis_project/
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── app.py                        # Streamlit web application
├── model_creation.ipynb          # Jupyter notebook with full pipeline
├── sentiment_bac_model.h5        # Trained model weights
├── tokenizer.pkl                 # Fitted tokenizer for text preprocessing


## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

### Setup Instructions

1. **Clone the repository:**
```bash
git clone https://github.com/badaraaliouguindo/sentiment_analysis_project
cd sentiment_analysis_project
```

2. **Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Usage

### Running the Streamlit Application

Launch the interactive web interface:

```bash
streamlit run app.py
```

The application will open at `http://localhost:8501` in your default browser.

**Features:**
- Enter any product review text
- Get instant sentiment prediction (Positive/Negative)
- View confidence scores and probabilities
- See processed text after preprocessing
- View model information and metrics

### Using the Model Programmatically

```python
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model and tokenizer
model = tf.keras.models.load_model('sentiment_bac_model.h5')
with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

# Predict sentiment
text = "This product is amazing and excellent!"
seq = tokenizer.texts_to_sequences([text])
padded = pad_sequences(seq, maxlen=100)
prediction = model.predict(padded)

print(f"Sentiment Score: {prediction[0][0]:.4f}")
print(f"Classification: {'Positive' if prediction[0][0] > 0.5 else 'Negative'}")
```

## Dependencies

Core dependencies listed in `requirements.txt`:

- **TensorFlow 2.14.0** - Deep learning framework
- **Keras** - Neural network API (included with TensorFlow)
- **scikit-learn 1.3.2** - Machine learning utilities
- **NumPy 1.24.3** - Numerical computing
- **Pandas 2.0.3** - Data manipulation and analysis
- **NLTK 3.8.1** - Natural language processing
- **Gensim 4.3.2** - Word2Vec embeddings
- **Matplotlib 3.7.2** - Data visualization
- **Seaborn 0.12.2** - Statistical data visualization
- **Plotly 5.17.0** - Interactive visualizations
- **Streamlit 1.28.1** - Web application framework
- **Pickle** - Object serialization (Python standard library)

## Key Results and Insights

### Strengths
1. **High Positive Class Performance:** 94% recall for positive reviews ensures most positive feedback is captured
2. **Strong Generalization:** 88.78% accuracy demonstrates good model generalization
3. **Excellent AUC Score:** 0.949 ROC-AUC indicates excellent discrimination between classes
4. **Attention Mechanism:** Self-attention layers identify important words in reviews
5. **Class Imbalance Handling:** Weighted loss function successfully addresses the 5.96:1 class ratio

### Limitations
1. **Negative Class Performance:** Lower recall (71%) means some negative reviews are missed
2. **Class Imbalance:** Inherent dataset imbalance may bias predictions toward positive sentiment
3. **Preprocessing Bias:** Aggressive lemmatization may remove important sentiment information
4. **Context Loss:** Sequence length limitations (max 100 words) may truncate longer reviews

### Recommendations for Improvement
1. **Data Augmentation:** Generate synthetic negative reviews to balance dataset
2. **Architecture Exploration:** Test Transformer-based models (BERT, RoBERTa)
3. **Feature Engineering:** Extract additional features (review length, capitalization patterns)
4. **Threshold Optimization:** Adjust classification threshold to optimize business metrics
5. **Ensemble Methods:** Combine multiple models for improved robustness

## Technical Details

### Sequence Processing
- Maximum sequence length: 100 words
- Sequences shorter than 100 are padded with zeros
- Sequences longer than 100 are truncated

### Attention Mechanism Implementation
The custom Self-Attention layer uses:
- Query dimension: 64
- Key dimension: 64
- Value dimension: 64
- Softmax scaling: sqrt(d_k) = 8

### Model Evaluation Metrics
All metrics are calculated on the test set (10% of filtered dataset):
- **Accuracy:** (TP + TN) / (TP + TN + FP + FN)
- **Precision:** TP / (TP + FP)
- **Recall:** TP / (TP + FN)
- **F1-Score:** 2 * (Precision * Recall) / (Precision + Recall)
- **ROC-AUC:** Area under the Receiver Operating Characteristic curve

## Troubleshooting

**Issue:** ModuleNotFoundError for required libraries
- **Solution:** Ensure all dependencies are installed: `pip install -r requirements.txt`

**Issue:** Model prediction inconsistency
- **Solution:** Ensure the same tokenizer is used for all predictions. Use the provided `tokenizer.pkl` file.

**Issue:** Streamlit app not loading
- **Solution:** Verify Streamlit is installed correctly and run from the project directory

## Future Enhancements

1. **Multi-class Classification:** Extend to 5-class sentiment (1-5 stars)
2. **Aspect-Based Sentiment Analysis:** Identify sentiment toward specific product aspects
3. **Real-time Learning:** Implement online learning for continuous model improvement
4. **API Deployment:** Deploy as REST API using Flask or FastAPI
5. **Mobile Application:** Create mobile interface for on-the-go sentiment analysis
6. **Multilingual Support:** Extend to other languages beyond English


## Author

GUINDO BADARA ALIOU 

## Contact

For questions, suggestions, or collaboration inquiries:
- Email: badaraaliouguindo@gmail.com
- GitHub: https://github.com/badaraaliouguindo

## Acknowledgments

- Amazon Product Reviews Dataset
- TensorFlow and Keras communities
- scikit-learn and NLTK libraries
- Streamlit framework for the web interface

## References

1. Hochreiter, S., & Schmidhuber, J. (1997). "Long Short-Term Memory." Neural Computation, 9(8), 1735-1780.
2. Vaswani, A., et al. (2017). "Attention Is All You Need." NeurIPS 2017.
3. Yoon Kim (2014). "Convolutional Neural Networks for Sentence Classification." EMNLP 2014.
4. Mikolov, T., et al. (2013). "Efficient Estimation of Word Representations in Vector Space." ICLR 2013.

---

**Last Updated:** December 23, 2025

For the latest updates and documentation, visit the project repository.
