# 🎯 Sentiment Analysis with TextCNN

A deep learning-based sentiment analysis system that classifies text into **positive**, **negative**, or **neutral** categories using a Convolutional Neural Network (TextCNN) with pre-trained GloVe word embeddings.

## 📊 Performance

| Metric | Score |
|--------|-------|
| Test Accuracy (fresh data) | **88.40%** |
| Architecture | TextCNN with GloVe embeddings |
| Training Time | ~5-10 minutes (CPU) |

## 🏗️ Project Structure

```
├── python_improved.py          # Main training script (well-documented)
├── evaluate_improved.py        # Comprehensive evaluation with visualizations
├── Sentiment_Analysis_Explained.ipynb  # Interactive Jupyter notebook (beginner-friendly)
├── python.py                   # Original baseline model
├── evaluate.py                 # Basic evaluation script
├── requirements.txt            # Python dependencies
├── data/
│   ├── data.csv               # Dataset 1 (combined with data2 for training)
│   └── data2.csv              # Dataset 2 (combined with data for training)
├── glove/
│   └── glove.6B.100d.txt      # GloVe embeddings (download separately)
└── evaluation_plots/           # Generated visualization plots
```

## 📊 Data Split Strategy

The model combines both datasets for maximum training data:
- **Combined data**: `data.csv` + `data2.csv`
- **Test set**: 15% of combined data (held out, never seen during training)
- **Validation set**: 15% of remaining data (~12.75% of total)
- **Training set**: Remaining data (~72.25% of total)

## 🚀 Quick Start

### 1. Clone and Setup Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download GloVe Embeddings

Download the GloVe embeddings (100-dimensional):

```bash
mkdir -p glove
cd glove
wget https://nlp.stanford.edu/data/glove.6B.zip
unzip glove.6B.zip
# Keep only glove.6B.100d.txt, delete others to save space
rm glove.6B.50d.txt glove.6B.200d.txt glove.6B.300d.txt glove.6B.zip
cd ..
```

### 3. Train the Model

```bash
python python_improved.py
```

This will:
- Load and preprocess the data
- Build vocabulary and load GloVe embeddings
- Train the TextCNN model with early stopping
- Save the best model to `best_model_improved.pt`

### 4. Evaluate the Model

```bash
python evaluate_improved.py
```

This generates 7 visualization plots in `evaluation_plots/`:
1. Training history (loss & accuracy curves)
2. Confusion matrix
3. Per-class accuracy
4. Confidence distribution
5. ROC curves
6. Error analysis
7. Summary dashboard

### 5. Interactive Jupyter Notebook

For a step-by-step walkthrough (great for presentations):

```bash
jupyter notebook Sentiment_Analysis_Explained.ipynb
```

## 🧠 Model Architecture

**TextCNN (Convolutional Neural Network for Text)**

```
Input Text
    ↓
Embedding Layer (GloVe 100d)
    ↓
4 Parallel Conv1D Layers (kernel sizes: 2, 3, 4, 5)
    ↓
Batch Normalization + ReLU
    ↓
Max Pooling (per filter)
    ↓
Concatenate (512 features total)
    ↓
Dropout (0.4)
    ↓
Fully Connected → 3 classes
```

## 📈 Key Improvements Over Baseline

| Feature | Baseline | Improved |
|---------|----------|----------|
| Accuracy | ~55% | **88%+** |
| Architecture | GRU (broken) | TextCNN |
| Embeddings | Random | GloVe pre-trained |
| Tokenization | Basic split | Regex-based |
| Class Balance | Imbalanced | Oversampling |
| Regularization | None | Dropout + Early Stopping |
| Data Usage | Single dataset | Combined datasets (data.csv + data2.csv) |
| Test Split | Same split | 15% held-out test set |

## 📂 Data Format

The CSV files should have the following columns:
- `text`: The input text to classify
- `sentiment`: The label (`positive`, `negative`, or `neutral`)

Example:
```csv
text,sentiment
"This product is amazing!",positive
"Terrible experience, very disappointed.",negative
"The meeting is at 3 PM.",neutral
```

## 🛠️ Configuration

Key hyperparameters in `python_improved.py`:

```python
MAX_LEN = 128           # Maximum sequence length
EMBED_DIM = 100         # Embedding dimension (matches GloVe)
NUM_FILTERS = 128       # Filters per kernel size
KERNEL_SIZES = [2,3,4,5] # N-gram pattern sizes
DROPOUT = 0.4           # Dropout rate
BATCH_SIZE = 32         # Training batch size
LEARNING_RATE = 2e-4    # AdamW learning rate
EARLY_STOP_PATIENCE = 7 # Early stopping patience
```

## 📋 Output Files

After training:
- `best_model_improved.pt` - Trained model weights
- `vocab.pkl` - Vocabulary dictionary
- `model_config.json` - Model configuration
- `training_history.json` - Training metrics

## 🤝 Authors

Machine Learning Course Project - 3rd Bachelor

## 📄 License

This project is for educational purposes.
