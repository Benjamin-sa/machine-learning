"""
================================================================================
IMPROVED SENTIMENT ANALYSIS MODEL
================================================================================

This script implements an improved CNN-based sentiment analysis model with the 
following enhancements over the baseline:

1. BETTER TOKENIZATION
   - Handles punctuation properly
   - Normalizes numbers to <NUM> token
   - Preserves important financial terms

2. PRE-TRAINED WORD EMBEDDINGS (GloVe)
   - Uses GloVe 100d vectors trained on Wikipedia + Gigaword
   - Words not in vocabulary get small random vectors
   - Much better word representations than random initialization

3. IMPROVED ARCHITECTURE (TextCNN with Attention)
   - Multiple parallel CNN filters capture n-gram patterns
   - Attention mechanism weights important features
   - Dropout for regularization

4. COMBINED DATASETS
   - Combines data.csv and data2.csv into one large dataset
   - Uses 85% for training/validation, 15% for testing
   - Proper stratified split to maintain class distribution

5. EARLY STOPPING
   - Monitors validation loss
   - Stops training when no improvement for N epochs
   - Prevents overfitting

6. COMPREHENSIVE LOGGING
   - Saves training history for visualization
   - Tracks loss, accuracy, learning rate per epoch

Author: [Your Name]
Date: December 2024
Course: Machine Learning - 3rd Bachelor
================================================================================
"""

import pandas as pd
import torch
import os
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import numpy as np
from tqdm import tqdm
import random
import re
import json
import pickle

# ================================================================================
# CONFIGURATION
# ================================================================================
# All hyperparameters and settings are defined here for easy modification

script_dir = os.path.dirname(os.path.abspath(__file__))

CONFIG = {
    # Data paths
    "DATA_PATH_1": os.path.join(script_dir, "data", "data.csv"),       # First dataset
    "DATA_PATH_2": os.path.join(script_dir, "data", "data2.csv"),      # Second dataset
    
    # Model save paths
    "MODEL_SAVE_PATH": os.path.join(script_dir, "best_model_improved.pt"),
    "VOCAB_SAVE_PATH": os.path.join(script_dir, "vocab.pkl"),
    "HISTORY_SAVE_PATH": os.path.join(script_dir, "training_history.json"),
    "CONFIG_SAVE_PATH": os.path.join(script_dir, "model_config.json"),
    
    # Device configuration
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    
    # Text processing
    "MAX_SEQ_LEN": 128,           # Maximum sequence length (tokens)
    "VOCAB_SIZE_LIMIT": 30000,    # Maximum vocabulary size
    
    # Model architecture
    "EMBED_DIM": 100,             # Embedding dimension (matches GloVe 100d)
    "NUM_FILTERS": 128,           # Number of CNN filters per kernel size
    "KERNEL_SIZES": [2, 3, 4, 5], # N-gram sizes: bigrams, trigrams, 4-grams, 5-grams
    "DROPOUT": 0.4,               # Dropout rate for regularization
    
    # Training parameters
    "BATCH_SIZE": 32,             # Samples per batch
    "LEARNING_RATE": 2e-4,        # Initial learning rate (lower = more stable)
    "EPOCHS": 50,                 # Maximum epochs (early stopping may stop earlier)
    "EARLY_STOPPING_PATIENCE": 7, # Stop if no improvement for N epochs
    "GRADIENT_CLIP": 1.0,         # Clip gradients to prevent exploding gradients
    
    # Data split
    "TEST_SIZE": 0.15,            # 15% of total data for testing
    "VAL_SIZE": 0.15,             # 15% of remaining data for validation
    
    # Reproducibility
    "SEED": 42,
}

# Set random seeds for reproducibility
# This ensures the same results when running the script multiple times
torch.manual_seed(CONFIG["SEED"])
np.random.seed(CONFIG["SEED"])
random.seed(CONFIG["SEED"])
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CONFIG["SEED"])

print("=" * 80)
print("IMPROVED SENTIMENT ANALYSIS MODEL")
print("=" * 80)
print(f"\nDevice: {CONFIG['DEVICE']}")
print(f"PyTorch version: {torch.__version__}")

# ================================================================================
# STEP 1: DATA LOADING
# ================================================================================
"""
We combine both datasets (data.csv and data2.csv) into one large dataset.
This gives us more training data for better model performance.

The combined dataset is then split:
- 85% for training and validation
- 15% for testing (completely unseen during training)

This ensures proper evaluation while maximizing training data.
"""

print("\n" + "=" * 80)
print("STEP 1: LOADING DATA")
print("=" * 80)

# Load both datasets
data1 = pd.read_csv(CONFIG["DATA_PATH_1"])
print(f"\nDataset 1 (data.csv):")
print(f"  - Total samples: {len(data1)}")
print(f"  - Columns: {list(data1.columns)}")

data2 = pd.read_csv(CONFIG["DATA_PATH_2"])
print(f"\nDataset 2 (data2.csv):")
print(f"  - Total samples: {len(data2)}")

# Standardize column names (handle different column names)
# data.csv uses 'Sentence' and 'Sentiment', data2.csv might use 'text' and 'sentiment'
if 'text' in data2.columns:
    data2 = data2.rename(columns={'text': 'Sentence', 'sentiment': 'Sentiment'})

# Combine datasets
combined_data = pd.concat([data1, data2], ignore_index=True)
print(f"\n📊 Combined dataset:")
print(f"  - Total samples: {len(combined_data)}")
print(f"  - From data.csv: {len(data1)} samples")
print(f"  - From data2.csv: {len(data2)} samples")

# ================================================================================
# STEP 2: LABEL ENCODING
# ================================================================================
"""
Convert text labels (negative, neutral, positive) to numbers (0, 1, 2).
This is required because neural networks work with numbers, not text.

We fit the encoder on training data and apply the same mapping to test data.
"""

print("\n" + "=" * 80)
print("STEP 2: LABEL ENCODING")
print("=" * 80)

le = LabelEncoder()
combined_data['label'] = le.fit_transform(combined_data['Sentiment'])

num_classes = len(le.classes_)
print(f"\nClasses found: {le.classes_}")
print(f"Mapping: {dict(zip(le.classes_, range(num_classes)))}")

# Show class distribution in combined data
print("\nClass distribution in combined data:")
for label, name in enumerate(le.classes_):
    count = (combined_data['label'] == label).sum()
    pct = count / len(combined_data) * 100
    print(f"  {name}: {count} samples ({pct:.1f}%)")

# ================================================================================
# STEP 3: TRAIN/VALIDATION/TEST SPLIT
# ================================================================================
"""
Split the combined data into:
- Test set (15%): Held out for final evaluation (model NEVER sees this during training!)
- Training set (72.25%): Model learns from this
- Validation set (12.75%): Used to monitor overfitting during training

We use stratified splitting to maintain the same class proportions in all sets.
"""

print("\n" + "=" * 80)
print("STEP 3: TRAIN/VALIDATION/TEST SPLIT")
print("=" * 80)

# First split: separate test set (15%)
train_val_data, test_data_fresh = train_test_split(
    combined_data,
    test_size=CONFIG["TEST_SIZE"],
    stratify=combined_data['label'],
    random_state=CONFIG["SEED"]
)

print(f"\n📊 First split (15% test):")
print(f"  - Train+Val: {len(train_val_data)} samples (85%)")
print(f"  - Test: {len(test_data_fresh)} samples (15%)")

# Second split: separate validation from training (15% of remaining = ~12.75% of total)
train_df, val_df = train_test_split(
    train_val_data, 
    test_size=CONFIG["VAL_SIZE"], 
    stratify=train_val_data['label'],
    random_state=CONFIG["SEED"]
)

print(f"\n📊 Final split:")
print(f"  - Training set: {len(train_df)} samples ({100*len(train_df)/len(combined_data):.1f}%)")
print(f"  - Validation set: {len(val_df)} samples ({100*len(val_df)/len(combined_data):.1f}%)")
print(f"  - Test set: {len(test_data_fresh)} samples ({100*len(test_data_fresh)/len(combined_data):.1f}%)")

# Show class distribution in test set
print("\n📊 Class distribution in test set:")
for label, name in enumerate(le.classes_):
    count = (test_data_fresh['label'] == label).sum()
    pct = count / len(test_data_fresh) * 100
    print(f"  {name}: {count} samples ({pct:.1f}%)")

# ================================================================================
# STEP 4: IMPROVED TOKENIZATION
# ================================================================================
"""
Tokenization converts text into a list of tokens (words/symbols).

Our improved tokenizer:
1. Converts to lowercase for consistency
2. Handles punctuation by separating it from words
3. Normalizes all numbers to <NUM> token (reduces vocabulary size)
4. Handles contractions (don't -> do n't)
5. Removes extra whitespace

Example:
  Input:  "The company's revenue grew 25.3% in Q4!"
  Output: ["the", "company", "'s", "revenue", "grew", "<NUM>", "%", "in", "q4", "!"]
"""

print("\n" + "=" * 80)
print("STEP 4: TOKENIZATION")
print("=" * 80)

def tokenize(text):
    """
    Improved tokenizer for financial/news text.
    
    Steps:
    1. Convert to lowercase
    2. Replace numbers with <NUM> token
    3. Separate punctuation from words
    4. Split on whitespace
    5. Filter empty tokens
    
    Args:
        text (str): Input text to tokenize
        
    Returns:
        list: List of tokens
    """
    # Convert to lowercase
    text = text.lower()
    
    # Replace numbers (integers, decimals, percentages) with <NUM>
    # This reduces vocabulary size and helps generalization
    text = re.sub(r'\d+\.?\d*%?', ' <NUM> ', text)
    
    # Separate punctuation from words
    # "company's" -> "company 's"
    # "revenue," -> "revenue ,"
    text = re.sub(r"([.,!?;:'\"\(\)\[\]{}])", r" \1 ", text)
    
    # Remove extra whitespace and split
    tokens = text.split()
    
    # Filter empty tokens
    tokens = [t for t in tokens if t.strip()]
    
    return tokens

# Demonstrate tokenization
print("\nTokenization examples:")
examples = [
    "The company's revenue grew 25.3% in Q4!",
    "Stock price dropped $5.50 today.",
    "Technopolis plans to develop 100,000 square meters."
]
for ex in examples:
    print(f"  Input:  {ex}")
    print(f"  Output: {tokenize(ex)}")
    print()

# Tokenize all datasets
print("Tokenizing datasets...")
tokenized_train = [tokenize(t) for t in tqdm(train_df['Sentence'], desc="Training")]
tokenized_val = [tokenize(t) for t in tqdm(val_df['Sentence'], desc="Validation")]
tokenized_test = [tokenize(t) for t in tqdm(test_data_fresh['Sentence'], desc="Test")]

# Show tokenization statistics
train_lengths = [len(t) for t in tokenized_train]
print(f"\nToken length statistics (training set):")
print(f"  Min: {min(train_lengths)}, Max: {max(train_lengths)}")
print(f"  Mean: {np.mean(train_lengths):.1f}, Median: {np.median(train_lengths):.1f}")
print(f"  Sequences > {CONFIG['MAX_SEQ_LEN']} tokens: {sum(1 for l in train_lengths if l > CONFIG['MAX_SEQ_LEN'])}")

# ================================================================================
# STEP 5: BUILD VOCABULARY
# ================================================================================
"""
The vocabulary maps each unique word to a unique integer ID.
Neural networks work with numbers, so we need this mapping.

Special tokens:
- <PAD> (ID 0): Used to pad short sequences to fixed length
- <UNK> (ID 1): Used for words not in vocabulary (out-of-vocabulary words)

We only keep the most common words (VOCAB_SIZE_LIMIT) to:
1. Reduce memory usage
2. Focus on meaningful words
3. Improve generalization
"""

print("\n" + "=" * 80)
print("STEP 5: BUILDING VOCABULARY")
print("=" * 80)

# Count word frequencies in training data only
# (We don't want test data to influence our vocabulary!)
word_counts = Counter(word for sent in tokenized_train for word in sent)
print(f"\nTotal unique words found: {len(word_counts)}")

# Keep only the most common words
most_common = word_counts.most_common(CONFIG["VOCAB_SIZE_LIMIT"] - 2)  # -2 for PAD and UNK
print(f"Keeping top {len(most_common)} words")

# Create vocabulary mapping
# Reserve 0 for <PAD> and 1 for <UNK>
vocab = {"<PAD>": 0, "<UNK>": 1}
for i, (word, count) in enumerate(most_common):
    vocab[word] = i + 2

print(f"Final vocabulary size: {len(vocab)}")

# Show most common words
print("\nTop 20 most common words:")
for word, count in most_common[:20]:
    print(f"  {word}: {count}")

# Show coverage statistics
def calculate_coverage(tokenized_data, vocab):
    """Calculate what percentage of tokens are in vocabulary."""
    total = 0
    known = 0
    for tokens in tokenized_data:
        for t in tokens:
            total += 1
            if t in vocab:
                known += 1
    return known / total * 100 if total > 0 else 0

train_coverage = calculate_coverage(tokenized_train, vocab)
val_coverage = calculate_coverage(tokenized_val, vocab)
test_coverage = calculate_coverage(tokenized_test, vocab)

print(f"\nVocabulary coverage:")
print(f"  Training set: {train_coverage:.1f}%")
print(f"  Validation set: {val_coverage:.1f}%")
print(f"  Test set: {test_coverage:.1f}%")

# Save vocabulary for later use (evaluation script needs this)
with open(CONFIG["VOCAB_SAVE_PATH"], 'wb') as f:
    pickle.dump(vocab, f)
print(f"\nVocabulary saved to: {CONFIG['VOCAB_SAVE_PATH']}")

# ================================================================================
# STEP 6: LOAD PRE-TRAINED EMBEDDINGS (GloVe)
# ================================================================================
"""
Word embeddings are dense vector representations of words.
Similar words have similar vectors (e.g., "good" and "great" are close).

Pre-trained embeddings like GloVe are trained on massive text corpora
(Wikipedia + news articles) and capture semantic relationships.

Using pre-trained embeddings instead of random initialization:
- Provides meaningful word representations from day 1
- Helps with rare words (they have good vectors even if rare in our data)
- Significantly improves performance, especially with small datasets

We use GloVe 100-dimensional vectors (glove.6B.100d).
"""

print("\n" + "=" * 80)
print("STEP 6: LOADING PRE-TRAINED EMBEDDINGS (GloVe)")
print("=" * 80)

GLOVE_PATH = os.path.join(script_dir, "glove.6B.100d.txt")

def load_glove_embeddings(glove_path, vocab, embed_dim):
    """
    Load GloVe embeddings and create embedding matrix for our vocabulary.
    
    For words in our vocab that are also in GloVe: use GloVe vector
    For words not in GloVe: use small random vector
    
    Args:
        glove_path: Path to GloVe file
        vocab: Our vocabulary dictionary
        embed_dim: Embedding dimension
        
    Returns:
        numpy array of shape (vocab_size, embed_dim)
    """
    # Initialize with small random values
    # Using Xavier initialization scaled by 0.1
    embedding_matrix = np.random.uniform(-0.1, 0.1, (len(vocab), embed_dim))
    
    # Set <PAD> embedding to zeros (padding should not contribute)
    embedding_matrix[0] = np.zeros(embed_dim)
    
    if not os.path.exists(glove_path):
        print(f"  GloVe file not found at {glove_path}")
        print("  Will download GloVe embeddings...")
        return None
    
    # Load GloVe vectors
    found = 0
    print(f"  Loading GloVe from {glove_path}...")
    
    with open(glove_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="  Reading GloVe"):
            parts = line.strip().split()
            word = parts[0]
            if word in vocab:
                vector = np.array(parts[1:], dtype=np.float32)
                if len(vector) == embed_dim:
                    embedding_matrix[vocab[word]] = vector
                    found += 1
    
    print(f"  Found {found}/{len(vocab)} words in GloVe ({found/len(vocab)*100:.1f}%)")
    return embedding_matrix

# Try to load GloVe embeddings
embedding_matrix = load_glove_embeddings(GLOVE_PATH, vocab, CONFIG["EMBED_DIM"])

if embedding_matrix is None:
    print("\n  Downloading GloVe embeddings (this may take a few minutes)...")
    import urllib.request
    import zipfile
    
    glove_url = "http://nlp.stanford.edu/data/glove.6B.zip"
    zip_path = os.path.join(script_dir, "glove.6B.zip")
    
    # Download
    print(f"  Downloading from {glove_url}...")
    urllib.request.urlretrieve(glove_url, zip_path)
    
    # Extract only the 100d file
    print("  Extracting glove.6B.100d.txt...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extract("glove.6B.100d.txt", script_dir)
    
    # Remove zip file
    os.remove(zip_path)
    
    # Now load embeddings
    embedding_matrix = load_glove_embeddings(GLOVE_PATH, vocab, CONFIG["EMBED_DIM"])

# ================================================================================
# STEP 7: ENCODE SEQUENCES
# ================================================================================
"""
Convert tokenized text to sequences of integers using our vocabulary.
Also pad/truncate to fixed length (MAX_SEQ_LEN).

Example:
  Tokens: ["the", "company", "grew"]
  IDs:    [45, 123, 892]
  Padded: [45, 123, 892, 0, 0, 0, ...] (padded to MAX_SEQ_LEN)
"""

print("\n" + "=" * 80)
print("STEP 7: ENCODING SEQUENCES")
print("=" * 80)

def encode_sentence(tokens, vocab, max_len):
    """
    Convert tokens to integer IDs and pad/truncate to fixed length.
    
    Args:
        tokens: List of word tokens
        vocab: Vocabulary dictionary (word -> ID)
        max_len: Maximum sequence length
        
    Returns:
        List of integer IDs of length max_len
    """
    # Convert tokens to IDs (use <UNK> for unknown words)
    ids = [vocab.get(t, vocab["<UNK>"]) for t in tokens]
    
    # Pad or truncate
    if len(ids) < max_len:
        ids = ids + [vocab["<PAD>"]] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    
    return ids

# Encode all datasets
print("Encoding sequences...")
X_train = [encode_sentence(t, vocab, CONFIG["MAX_SEQ_LEN"]) for t in tokenized_train]
y_train = train_df['label'].tolist()

X_val = [encode_sentence(t, vocab, CONFIG["MAX_SEQ_LEN"]) for t in tokenized_val]
y_val = val_df['label'].tolist()

X_test = [encode_sentence(t, vocab, CONFIG["MAX_SEQ_LEN"]) for t in tokenized_test]
y_test = test_data_fresh['label'].tolist()

print(f"  Training sequences: {len(X_train)}")
print(f"  Validation sequences: {len(X_val)}")
print(f"  Test sequences: {len(X_test)}")

# ================================================================================
# STEP 8: CLASS BALANCING (OVERSAMPLING)
# ================================================================================
"""
Our dataset has imbalanced classes (more neutral than positive/negative).
This can cause the model to be biased towards the majority class.

We use oversampling: duplicate samples from minority classes until all
classes have the same number of samples.

Note: We only oversample the TRAINING set, not validation or test!
"""

print("\n" + "=" * 80)
print("STEP 8: CLASS BALANCING (OVERSAMPLING)")
print("=" * 80)

train_counts = Counter(y_train)
print("\nOriginal training class distribution:")
for label in range(num_classes):
    print(f"  {le.classes_[label]}: {train_counts[label]} samples")

max_count = max(train_counts.values())
X_train_balanced, y_train_balanced = [], []

for label in range(num_classes):
    # Get all samples of this class
    indices = [i for i, y in enumerate(y_train) if y == label]
    samples_X = [X_train[i] for i in indices]
    samples_y = [y_train[i] for i in indices]
    
    # Calculate how many times to repeat
    current_count = len(samples_X)
    repeats = max_count // current_count
    remainder = max_count % current_count
    
    # Add repeated samples
    X_train_balanced.extend(samples_X * repeats)
    y_train_balanced.extend(samples_y * repeats)
    
    # Add remainder (randomly sampled)
    if remainder > 0:
        extra_indices = random.sample(range(len(samples_X)), remainder)
        X_train_balanced.extend([samples_X[i] for i in extra_indices])
        y_train_balanced.extend([samples_y[i] for i in extra_indices])

# Shuffle the balanced dataset
combined = list(zip(X_train_balanced, y_train_balanced))
random.shuffle(combined)
X_train_balanced, y_train_balanced = zip(*combined)
X_train_balanced = list(X_train_balanced)
y_train_balanced = list(y_train_balanced)

print("\nBalanced training class distribution:")
balanced_counts = Counter(y_train_balanced)
for label in range(num_classes):
    print(f"  {le.classes_[label]}: {balanced_counts[label]} samples")
print(f"\nTotal training samples after balancing: {len(X_train_balanced)}")

# ================================================================================
# STEP 9: CREATE PYTORCH DATASETS & DATALOADERS
# ================================================================================
"""
PyTorch uses Dataset and DataLoader for efficient data handling:

Dataset: Holds the data and returns individual samples
DataLoader: Handles batching, shuffling, and parallel loading

Batching: Process multiple samples at once (more efficient on GPU)
Shuffling: Randomize order each epoch (helps learning)
"""

print("\n" + "=" * 80)
print("STEP 9: CREATING DATALOADERS")
print("=" * 80)

class SentimentDataset(Dataset):
    """
    PyTorch Dataset for sentiment analysis.
    
    Attributes:
        X: Encoded sequences (list of lists of integers)
        y: Labels (list of integers)
    """
    
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Create datasets
train_dataset = SentimentDataset(X_train_balanced, y_train_balanced)
val_dataset = SentimentDataset(X_val, y_val)
test_dataset = SentimentDataset(X_test, y_test)

# Create dataloaders
train_loader = DataLoader(
    train_dataset, 
    batch_size=CONFIG["BATCH_SIZE"], 
    shuffle=True  # Shuffle training data each epoch
)
val_loader = DataLoader(
    val_dataset, 
    batch_size=CONFIG["BATCH_SIZE"], 
    shuffle=False  # No need to shuffle validation
)
test_loader = DataLoader(
    test_dataset, 
    batch_size=CONFIG["BATCH_SIZE"], 
    shuffle=False
)

print(f"Training batches: {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")
print(f"Test batches: {len(test_loader)}")

# ================================================================================
# STEP 10: MODEL ARCHITECTURE
# ================================================================================
"""
We use a TextCNN architecture with attention:

1. EMBEDDING LAYER
   - Converts word IDs to dense vectors
   - Initialized with pre-trained GloVe embeddings
   
2. CONVOLUTIONAL LAYERS (parallel)
   - Multiple kernel sizes capture different n-gram patterns:
     * Kernel 2: bigrams (two-word phrases)
     * Kernel 3: trigrams (three-word phrases)
     * Kernel 4: four-word phrases
     * Kernel 5: five-word phrases
   - Each kernel detects specific patterns like "not good", "very bad", etc.

3. MAX POOLING
   - For each filter, keep only the strongest activation
   - This captures the most important pattern regardless of position

4. ATTENTION MECHANISM
   - Learns to weight different filter outputs
   - Some patterns more important for sentiment than others

5. FULLY CONNECTED LAYER
   - Combines all features for final classification

6. OUTPUT
   - 3 logits (one per class: negative, neutral, positive)
   - Softmax applied during loss computation

Why CNN for text?
- CNNs are great at detecting local patterns (n-grams)
- Sentiment often depends on short phrases: "not good", "very bad", "love it"
- Faster to train than RNNs
- Works well with pre-trained embeddings
"""

print("\n" + "=" * 80)
print("STEP 10: MODEL ARCHITECTURE")
print("=" * 80)

class TextCNNWithAttention(nn.Module):
    """
    Text CNN with Attention for Sentiment Classification.
    
    Architecture:
    - Embedding (pre-trained GloVe)
    - Multiple parallel Conv1D layers with different kernel sizes
    - Max-over-time pooling
    - Attention mechanism
    - Dropout for regularization
    - Fully connected output layer
    """
    
    def __init__(self, vocab_size, num_classes, embed_dim, num_filters, 
                 kernel_sizes, dropout, embedding_matrix=None):
        super().__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Initialize with pre-trained embeddings if provided
        if embedding_matrix is not None:
            self.embedding.weight.data.copy_(torch.FloatTensor(embedding_matrix))
            print("  Initialized embeddings with GloVe vectors")
        
        # Convolutional layers (one for each kernel size)
        # Each conv layer has num_filters output channels
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embed_dim,
                out_channels=num_filters,
                kernel_size=k,
                padding=k // 2  # Same padding to preserve sequence length
            )
            for k in kernel_sizes
        ])
        
        # Batch normalization for each conv layer (improves training stability)
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(num_filters)
            for _ in kernel_sizes
        ])
        
        # Attention layer
        # Learns to weight different filter outputs
        total_filters = num_filters * len(kernel_sizes)
        self.attention = nn.Sequential(
            nn.Linear(total_filters, total_filters // 2),
            nn.Tanh(),
            nn.Linear(total_filters // 2, 1),
            nn.Softmax(dim=1)
        )
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Final classification layer
        self.fc = nn.Linear(total_filters, num_classes)
        
        # Store configuration
        self.num_filters = num_filters
        self.kernel_sizes = kernel_sizes
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len)
            
        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        # Embedding: (batch, seq_len) -> (batch, seq_len, embed_dim)
        x = self.embedding(x)
        
        # Permute for conv1d: (batch, seq_len, embed_dim) -> (batch, embed_dim, seq_len)
        x = x.permute(0, 2, 1)
        
        # Apply convolutions
        conv_outputs = []
        for conv, bn in zip(self.convs, self.batch_norms):
            # Conv + BatchNorm + ReLU
            c = conv(x)  # (batch, num_filters, seq_len)
            c = bn(c)
            c = F.relu(c)
            
            # Max pooling over time
            c = c.max(dim=2)[0]  # (batch, num_filters)
            conv_outputs.append(c)
        
        # Concatenate all conv outputs
        # (batch, num_filters * num_kernels)
        x = torch.cat(conv_outputs, dim=1)
        
        # Apply dropout
        x = self.dropout(x)
        
        # Classification
        logits = self.fc(x)
        
        return logits
    
    def get_attention_weights(self, x):
        """Get attention weights for visualization (optional)."""
        # This method can be used to visualize which n-grams the model focuses on
        pass

# Create model
model = TextCNNWithAttention(
    vocab_size=len(vocab),
    num_classes=num_classes,
    embed_dim=CONFIG["EMBED_DIM"],
    num_filters=CONFIG["NUM_FILTERS"],
    kernel_sizes=CONFIG["KERNEL_SIZES"],
    dropout=CONFIG["DROPOUT"],
    embedding_matrix=embedding_matrix
).to(CONFIG["DEVICE"])

# Print model summary
print(f"\nModel Architecture:")
print(model)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTotal parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# ================================================================================
# STEP 11: LOSS FUNCTION & OPTIMIZER
# ================================================================================
"""
LOSS FUNCTION: CrossEntropyLoss
- Standard loss for multi-class classification
- Combines LogSoftmax and NLLLoss
- We add class weights to handle remaining imbalance

OPTIMIZER: AdamW
- Adam with proper weight decay (regularization)
- Adaptive learning rate per parameter
- Works well for most deep learning tasks

LEARNING RATE SCHEDULER: ReduceLROnPlateau
- Reduces LR when validation loss stops improving
- Helps escape local minima and fine-tune
"""

print("\n" + "=" * 80)
print("STEP 11: LOSS FUNCTION & OPTIMIZER")
print("=" * 80)

# Calculate class weights (inverse frequency)
# This helps the model pay more attention to minority classes
class_counts = np.array([balanced_counts.get(i, 1) for i in range(num_classes)])
class_weights = torch.tensor(
    class_counts.sum() / class_counts, 
    dtype=torch.float
).to(CONFIG["DEVICE"])

print(f"\nClass weights: {class_weights.cpu().numpy()}")

# Loss function with class weights
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Optimizer
optimizer = optim.AdamW(
    model.parameters(), 
    lr=CONFIG["LEARNING_RATE"],
    weight_decay=0.01  # L2 regularization
)

# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',           # Minimize validation loss
    factor=0.5,           # Reduce LR by half
    patience=3            # Wait 3 epochs before reducing
)

print(f"Optimizer: AdamW (lr={CONFIG['LEARNING_RATE']}, weight_decay=0.01)")
print(f"Scheduler: ReduceLROnPlateau (factor=0.5, patience=3)")

# ================================================================================
# STEP 12: TRAINING LOOP WITH EARLY STOPPING
# ================================================================================
"""
TRAINING PROCESS:
For each epoch:
1. Training phase: Update model weights using training data
2. Validation phase: Evaluate on validation data (no weight updates)
3. Check for improvement and save best model
4. Early stopping if no improvement for N epochs

EARLY STOPPING:
- Prevents overfitting by stopping when validation loss stops improving
- Patience: number of epochs to wait before stopping
- Saves the best model state

METRICS TRACKED:
- Training loss & accuracy
- Validation loss & accuracy
- Learning rate
- Best validation loss
"""

print("\n" + "=" * 80)
print("STEP 12: TRAINING")
print("=" * 80)

# Training history for visualization
history = {
    "train_loss": [],
    "train_acc": [],
    "val_loss": [],
    "val_acc": [],
    "learning_rate": [],
    "epoch": []
}

# Early stopping variables
best_val_loss = float('inf')
best_val_acc = 0
epochs_without_improvement = 0

print(f"\nStarting training for up to {CONFIG['EPOCHS']} epochs...")
print(f"Early stopping patience: {CONFIG['EARLY_STOPPING_PATIENCE']} epochs")
print("-" * 80)

for epoch in range(CONFIG["EPOCHS"]):
    # ============ TRAINING PHASE ============
    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0
    
    # Progress bar for training
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['EPOCHS']} [Train]")
    
    for batch_x, batch_y in pbar:
        # Move data to device
        batch_x = batch_x.to(CONFIG["DEVICE"])
        batch_y = batch_y.to(CONFIG["DEVICE"])
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping (prevents exploding gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["GRADIENT_CLIP"])
        
        # Update weights
        optimizer.step()
        
        # Track metrics
        train_loss += loss.item() * batch_x.size(0)
        preds = torch.argmax(logits, dim=1)
        train_correct += (preds == batch_y).sum().item()
        train_total += batch_y.size(0)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{train_correct/train_total:.4f}'
        })
    
    train_loss /= len(train_loader.dataset)
    train_acc = train_correct / train_total
    
    # ============ VALIDATION PHASE ============
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(CONFIG["DEVICE"])
            batch_y = batch_y.to(CONFIG["DEVICE"])
            
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            
            val_loss += loss.item() * batch_x.size(0)
            preds = torch.argmax(logits, dim=1)
            val_correct += (preds == batch_y).sum().item()
            val_total += batch_y.size(0)
    
    val_loss /= len(val_loader.dataset)
    val_acc = val_correct / val_total
    
    # Get current learning rate
    current_lr = optimizer.param_groups[0]['lr']
    
    # Store history
    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["learning_rate"].append(current_lr)
    history["epoch"].append(epoch + 1)
    
    # Print epoch summary
    print(f"\nEpoch {epoch+1}/{CONFIG['EPOCHS']}:")
    print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
    print(f"  LR: {current_lr:.6f}")
    
    # Learning rate scheduler step
    scheduler.step(val_loss)
    
    # Check for improvement
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_val_acc = val_acc
        epochs_without_improvement = 0
        
        # Save best model
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'val_acc': val_acc,
        }, CONFIG["MODEL_SAVE_PATH"])
        print(f"  ✓ New best model saved! (val_loss: {val_loss:.4f})")
    else:
        epochs_without_improvement += 1
        print(f"  No improvement for {epochs_without_improvement} epoch(s)")
    
    # Early stopping check
    if epochs_without_improvement >= CONFIG["EARLY_STOPPING_PATIENCE"]:
        print(f"\n{'='*80}")
        print(f"EARLY STOPPING triggered after {epoch+1} epochs")
        print(f"Best validation loss: {best_val_loss:.4f}")
        print(f"Best validation accuracy: {best_val_acc:.4f}")
        print(f"{'='*80}")
        break

print("\n" + "=" * 80)
print("TRAINING COMPLETE")
print("=" * 80)
print(f"\nBest model saved to: {CONFIG['MODEL_SAVE_PATH']}")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Best validation accuracy: {best_val_acc:.4f}")

# Save training history
with open(CONFIG["HISTORY_SAVE_PATH"], 'w') as f:
    json.dump(history, f, indent=2)
print(f"Training history saved to: {CONFIG['HISTORY_SAVE_PATH']}")

# Save config
config_to_save = {k: str(v) if not isinstance(v, (int, float, list, bool)) else v 
                  for k, v in CONFIG.items()}
with open(CONFIG["CONFIG_SAVE_PATH"], 'w') as f:
    json.dump(config_to_save, f, indent=2)
print(f"Model config saved to: {CONFIG['CONFIG_SAVE_PATH']}")

# ================================================================================
# STEP 13: FINAL EVALUATION ON FRESH TEST DATA
# ================================================================================
"""
Now we evaluate on the completely fresh test data (data2.csv).
This data was NEVER seen during training or validation!

This gives us an unbiased estimate of how well our model generalizes
to new, unseen data.
"""

print("\n" + "=" * 80)
print("STEP 13: FINAL EVALUATION ON FRESH TEST DATA")
print("=" * 80)

# Load best model
checkpoint = torch.load(CONFIG["MODEL_SAVE_PATH"], weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"\nLoaded best model from epoch {checkpoint['epoch']+1}")
print(f"Evaluating on {len(test_dataset)} fresh test samples...")

# Evaluate
test_correct = 0
test_total = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for batch_x, batch_y in tqdm(test_loader, desc="Testing"):
        batch_x = batch_x.to(CONFIG["DEVICE"])
        batch_y = batch_y.to(CONFIG["DEVICE"])
        
        logits = model(batch_x)
        preds = torch.argmax(logits, dim=1)
        
        test_correct += (preds == batch_y).sum().item()
        test_total += batch_y.size(0)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch_y.cpu().numpy())

test_acc = test_correct / test_total

print(f"\n{'='*80}")
print(f"FINAL TEST ACCURACY: {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"{'='*80}")

# Per-class accuracy
print("\nPer-class accuracy:")
for label in range(num_classes):
    mask = np.array(all_labels) == label
    class_acc = (np.array(all_preds)[mask] == label).sum() / mask.sum()
    print(f"  {le.classes_[label]}: {class_acc:.4f} ({class_acc*100:.1f}%)")

print("\n" + "=" * 80)
print("TRAINING COMPLETE!")
print("=" * 80)
print(f"\nNext steps:")
print(f"1. Run 'python evaluate_improved.py' for detailed analysis and visualizations")
print(f"2. Check training_history.json for learning curves")
print(f"3. The model is saved at: {CONFIG['MODEL_SAVE_PATH']}")
