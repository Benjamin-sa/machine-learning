"""
================================================================================
COMPREHENSIVE MODEL EVALUATION & VISUALIZATION
================================================================================

This script provides detailed evaluation and visualization of the trained
sentiment analysis model. It's designed to help you understand and explain:

1. HOW THE MODEL LEARNED (Training Curves)
   - Loss over epochs (training vs validation)
   - Accuracy over epochs
   - Learning rate changes
   - Early stopping point

2. HOW THE MODEL PERFORMS (Performance Metrics)
   - Overall accuracy
   - Per-class precision, recall, F1-score
   - Confusion matrix
   - Class-wise analysis

3. WHERE THE MODEL STRUGGLES (Error Analysis)
   - Which classes are confused with each other
   - Prediction distribution vs actual distribution

All visualizations are saved as PNG files for your presentation.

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
import numpy as np
import json
import pickle
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, roc_curve, auc
)
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from tqdm import tqdm
import re

# Set style for all plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ================================================================================
# CONFIGURATION
# ================================================================================

script_dir = os.path.dirname(os.path.abspath(__file__))

PATHS = {
    "DATA_1": os.path.join(script_dir, "data", "data.csv"),
    "DATA_2": os.path.join(script_dir, "data", "data2.csv"),
    "MODEL": os.path.join(script_dir, "best_model_improved.pt"),
    "VOCAB": os.path.join(script_dir, "vocab.pkl"),
    "HISTORY": os.path.join(script_dir, "training_history.json"),
    "CONFIG": os.path.join(script_dir, "model_config.json"),
    "OUTPUT_DIR": os.path.join(script_dir, "evaluation_plots"),
}

# Create output directory
os.makedirs(PATHS["OUTPUT_DIR"], exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_SEQ_LEN = 128
EMBED_DIM = 100
NUM_FILTERS = 128
KERNEL_SIZES = [2, 3, 4, 5]
DROPOUT = 0.4
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

print("=" * 80)
print("SENTIMENT MODEL EVALUATION & VISUALIZATION")
print("=" * 80)
print(f"\nDevice: {DEVICE}")

# ================================================================================
# MODEL DEFINITION (same as training script)
# ================================================================================

class TextCNNWithAttention(nn.Module):
    """Text CNN with Attention for Sentiment Classification."""
    
    def __init__(self, vocab_size, num_classes, embed_dim, num_filters, 
                 kernel_sizes, dropout, embedding_matrix=None):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        if embedding_matrix is not None:
            self.embedding.weight.data.copy_(torch.FloatTensor(embedding_matrix))
        
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k, padding=k // 2)
            for k in kernel_sizes
        ])
        
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(num_filters)
            for _ in kernel_sizes
        ])
        
        total_filters = num_filters * len(kernel_sizes)
        self.attention = nn.Sequential(
            nn.Linear(total_filters, total_filters // 2),
            nn.Tanh(),
            nn.Linear(total_filters // 2, 1),
            nn.Softmax(dim=1)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(total_filters, num_classes)
        
        self.num_filters = num_filters
        self.kernel_sizes = kernel_sizes
    
    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        
        conv_outputs = []
        for conv, bn in zip(self.convs, self.batch_norms):
            c = conv(x)
            c = bn(c)
            c = F.relu(c)
            c = c.max(dim=2)[0]
            conv_outputs.append(c)
        
        x = torch.cat(conv_outputs, dim=1)
        x = self.dropout(x)
        logits = self.fc(x)
        
        return logits

# ================================================================================
# HELPER FUNCTIONS
# ================================================================================

def tokenize(text):
    """Improved tokenizer (same as training)."""
    text = text.lower()
    text = re.sub(r'\d+\.?\d*%?', ' <NUM> ', text)
    text = re.sub(r"([.,!?;:'\"\(\)\[\]{}])", r" \1 ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t.strip()]
    return tokens

def encode_sentence(tokens, vocab, max_len):
    """Convert tokens to IDs and pad."""
    ids = [vocab.get(t, vocab["<UNK>"]) for t in tokens]
    if len(ids) < max_len:
        ids = ids + [vocab["<PAD>"]] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    return ids

# ================================================================================
# LOAD DATA AND MODEL
# ================================================================================

print("\n" + "=" * 80)
print("LOADING DATA AND MODEL")
print("=" * 80)

# Check if all files exist
missing_files = []
for name, path in PATHS.items():
    if name != "OUTPUT_DIR" and not os.path.exists(path):
        missing_files.append(f"{name}: {path}")

if missing_files:
    print("\n⚠️  Missing files:")
    for f in missing_files:
        print(f"  - {f}")
    print("\nPlease run python_improved.py first to train the model!")
    exit(1)

# Load vocabulary
print("\nLoading vocabulary...")
with open(PATHS["VOCAB"], 'rb') as f:
    vocab = pickle.load(f)
print(f"  Vocabulary size: {len(vocab)}")

# Load training history
print("Loading training history...")
with open(PATHS["HISTORY"], 'r') as f:
    history = json.load(f)
print(f"  Training epochs: {len(history['epoch'])}")

# Load and combine both datasets (same as training)
print("Loading and combining datasets...")
data1 = pd.read_csv(PATHS["DATA_1"])
data2 = pd.read_csv(PATHS["DATA_2"])

# Standardize column names if needed
if 'text' in data2.columns:
    data2 = data2.rename(columns={'text': 'Sentence', 'sentiment': 'Sentiment'})

# Combine datasets
combined_data = pd.concat([data1, data2], ignore_index=True)
print(f"  Combined data: {len(combined_data)} samples")

# Encode labels
le = LabelEncoder()
combined_data['label'] = le.fit_transform(combined_data['Sentiment'])
num_classes = len(le.classes_)
class_names = le.classes_

print(f"  Classes: {list(class_names)}")

# Use the SAME split as training (15% test)
# This ensures we evaluate on the exact same test set
print("\nRecreating the same train/test split...")
train_val_data, test_df = train_test_split(
    combined_data,
    test_size=0.15,  # 15% for testing
    stratify=combined_data['label'],
    random_state=SEED  # Same seed as training!
)
print(f"  Test samples: {len(test_df)} (15% of combined data)")

# Tokenize and encode test data
print("Tokenizing test data...")
tokenized_test = [tokenize(t) for t in test_df['Sentence']]
X_test = [encode_sentence(t, vocab, MAX_SEQ_LEN) for t in tokenized_test]
y_test = test_df['label'].tolist()

# Convert to tensors
X_test_tensor = torch.tensor(X_test, dtype=torch.long).to(DEVICE)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# Load model
print("Loading model...")
model = TextCNNWithAttention(
    vocab_size=len(vocab),
    num_classes=num_classes,
    embed_dim=EMBED_DIM,
    num_filters=NUM_FILTERS,
    kernel_sizes=KERNEL_SIZES,
    dropout=DROPOUT
).to(DEVICE)

checkpoint = torch.load(PATHS["MODEL"], map_location=DEVICE, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"  Model loaded from epoch {checkpoint['epoch']+1}")
print(f"  Validation accuracy at save: {checkpoint['val_acc']:.4f}")

# ================================================================================
# FIGURE 1: TRAINING HISTORY (Learning Curves)
# ================================================================================

print("\n" + "=" * 80)
print("GENERATING VISUALIZATIONS")
print("=" * 80)

print("\n📊 Figure 1: Training History (Learning Curves)")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Training History - Learning Curves', fontsize=16, fontweight='bold')

epochs = history['epoch']

# Plot 1: Loss Curves
ax1 = axes[0, 0]
ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2, marker='o', markersize=4)
ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2, marker='s', markersize=4)
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title('Loss Over Training', fontsize=14)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# Mark best epoch
best_epoch_idx = np.argmin(history['val_loss'])
ax1.axvline(x=epochs[best_epoch_idx], color='green', linestyle='--', alpha=0.7, label='Best Model')
ax1.scatter([epochs[best_epoch_idx]], [history['val_loss'][best_epoch_idx]], 
            color='green', s=100, zorder=5, marker='*')
ax1.annotate(f'Best: {history["val_loss"][best_epoch_idx]:.4f}', 
             xy=(epochs[best_epoch_idx], history['val_loss'][best_epoch_idx]),
             xytext=(10, 10), textcoords='offset points', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

# Plot 2: Accuracy Curves
ax2 = axes[0, 1]
ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2, marker='o', markersize=4)
ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2, marker='s', markersize=4)
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Accuracy', fontsize=12)
ax2.set_title('Accuracy Over Training', fontsize=14)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_ylim([0, 1])

# Mark best epoch
ax2.axvline(x=epochs[best_epoch_idx], color='green', linestyle='--', alpha=0.7)
ax2.scatter([epochs[best_epoch_idx]], [history['val_acc'][best_epoch_idx]], 
            color='green', s=100, zorder=5, marker='*')
ax2.annotate(f'Best: {history["val_acc"][best_epoch_idx]:.4f}', 
             xy=(epochs[best_epoch_idx], history['val_acc'][best_epoch_idx]),
             xytext=(10, -20), textcoords='offset points', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

# Plot 3: Learning Rate
ax3 = axes[1, 0]
ax3.plot(epochs, history['learning_rate'], 'g-', linewidth=2, marker='D', markersize=4)
ax3.set_xlabel('Epoch', fontsize=12)
ax3.set_ylabel('Learning Rate', fontsize=12)
ax3.set_title('Learning Rate Schedule', fontsize=14)
ax3.set_yscale('log')
ax3.grid(True, alpha=0.3)

# Annotate LR changes
lr_changes = []
for i in range(1, len(history['learning_rate'])):
    if history['learning_rate'][i] != history['learning_rate'][i-1]:
        lr_changes.append((epochs[i], history['learning_rate'][i]))

for ep, lr in lr_changes:
    ax3.axvline(x=ep, color='orange', linestyle=':', alpha=0.7)
    ax3.annotate(f'LR reduced', xy=(ep, lr), xytext=(5, 10), 
                 textcoords='offset points', fontsize=8, color='orange')

# Plot 4: Train vs Val Gap (Overfitting Indicator)
ax4 = axes[1, 1]
gap = np.array(history['train_acc']) - np.array(history['val_acc'])
colors = ['green' if g < 0.1 else 'orange' if g < 0.2 else 'red' for g in gap]
ax4.bar(epochs, gap, color=colors, alpha=0.7, edgecolor='black')
ax4.axhline(y=0.1, color='orange', linestyle='--', label='Warning threshold (0.1)')
ax4.axhline(y=0.2, color='red', linestyle='--', label='Overfitting threshold (0.2)')
ax4.set_xlabel('Epoch', fontsize=12)
ax4.set_ylabel('Train - Val Accuracy Gap', fontsize=12)
ax4.set_title('Overfitting Indicator', fontsize=14)
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(PATHS["OUTPUT_DIR"], "01_training_history.png")
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  Saved: {fig_path}")
plt.close()

# ================================================================================
# GENERATE PREDICTIONS
# ================================================================================

print("\n📊 Generating predictions on test set...")

all_preds = []
all_probs = []

batch_size = 64
model.eval()

with torch.no_grad():
    for i in tqdm(range(0, len(X_test_tensor), batch_size), desc="Predicting"):
        batch = X_test_tensor[i:i+batch_size]
        logits = model(batch)
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds = np.array(all_preds)
all_probs = np.array(all_probs)
y_test = np.array(y_test)

# Calculate metrics
accuracy = accuracy_score(y_test, all_preds)
precision, recall, f1, support = precision_recall_fscore_support(y_test, all_preds)

print(f"\n{'='*60}")
print(f"TEST SET ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"{'='*60}")

# ================================================================================
# FIGURE 2: CONFUSION MATRIX
# ================================================================================

print("\n📊 Figure 2: Confusion Matrix")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Confusion Matrix Analysis', fontsize=16, fontweight='bold')

# Raw counts
cm = confusion_matrix(y_test, all_preds)
ax1 = axes[0]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names, ax=ax1,
            annot_kws={'size': 14})
ax1.set_xlabel('Predicted Label', fontsize=12)
ax1.set_ylabel('True Label', fontsize=12)
ax1.set_title(f'Confusion Matrix (Counts)\nAccuracy: {accuracy*100:.2f}%', fontsize=14)

# Normalized (percentages)
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
ax2 = axes[1]
sns.heatmap(cm_normalized, annot=True, fmt='.1f', cmap='RdYlGn', 
            xticklabels=class_names, yticklabels=class_names, ax=ax2,
            annot_kws={'size': 14}, vmin=0, vmax=100)
ax2.set_xlabel('Predicted Label', fontsize=12)
ax2.set_ylabel('True Label', fontsize=12)
ax2.set_title('Confusion Matrix (Percentages per Class)', fontsize=14)

# Add percentage symbols
for t in ax2.texts:
    t.set_text(t.get_text() + '%')

plt.tight_layout()
fig_path = os.path.join(PATHS["OUTPUT_DIR"], "02_confusion_matrix.png")
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  Saved: {fig_path}")
plt.close()

# ================================================================================
# FIGURE 3: PER-CLASS METRICS
# ================================================================================

print("\n📊 Figure 3: Per-Class Performance Metrics")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Per-Class Performance Metrics', fontsize=16, fontweight='bold')

metrics_data = {
    'Precision': precision,
    'Recall': recall,
    'F1-Score': f1
}

colors = ['#2ecc71', '#3498db', '#e74c3c']  # green, blue, red for the 3 classes

for idx, (metric_name, values) in enumerate(metrics_data.items()):
    ax = axes[idx]
    bars = ax.bar(class_names, values, color=colors, edgecolor='black', alpha=0.8)
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(f'{metric_name} by Class', fontsize=14)
    ax.set_ylim([0, 1])
    ax.axhline(y=np.mean(values), color='gray', linestyle='--', 
               label=f'Mean: {np.mean(values):.3f}')
    ax.legend(fontsize=10)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.annotate(f'{val:.3f}', 
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords='offset points',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
fig_path = os.path.join(PATHS["OUTPUT_DIR"], "03_per_class_metrics.png")
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  Saved: {fig_path}")
plt.close()

# ================================================================================
# FIGURE 4: PREDICTION DISTRIBUTION
# ================================================================================

print("\n📊 Figure 4: Prediction Distribution Analysis")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Prediction Distribution Analysis', fontsize=16, fontweight='bold')

# Actual vs Predicted distribution
ax1 = axes[0]
x = np.arange(len(class_names))
width = 0.35

actual_counts = [np.sum(y_test == i) for i in range(num_classes)]
pred_counts = [np.sum(all_preds == i) for i in range(num_classes)]

bars1 = ax1.bar(x - width/2, actual_counts, width, label='Actual', color='steelblue', edgecolor='black')
bars2 = ax1.bar(x + width/2, pred_counts, width, label='Predicted', color='coral', edgecolor='black')

ax1.set_xlabel('Class', fontsize=12)
ax1.set_ylabel('Count', fontsize=12)
ax1.set_title('Actual vs Predicted Distribution', fontsize=14)
ax1.set_xticks(x)
ax1.set_xticklabels(class_names)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3, axis='y')

# Add value labels
for bar in bars1:
    ax1.annotate(f'{int(bar.get_height())}', 
                 xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                 xytext=(0, 3), textcoords='offset points',
                 ha='center', va='bottom', fontsize=10)
for bar in bars2:
    ax1.annotate(f'{int(bar.get_height())}', 
                 xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                 xytext=(0, 3), textcoords='offset points',
                 ha='center', va='bottom', fontsize=10)

# Prediction confidence distribution
ax2 = axes[1]
max_probs = np.max(all_probs, axis=1)

# Split by correct/incorrect
correct_mask = all_preds == y_test
correct_probs = max_probs[correct_mask]
incorrect_probs = max_probs[~correct_mask]

ax2.hist(correct_probs, bins=30, alpha=0.7, label=f'Correct ({len(correct_probs)})', 
         color='green', edgecolor='black')
ax2.hist(incorrect_probs, bins=30, alpha=0.7, label=f'Incorrect ({len(incorrect_probs)})', 
         color='red', edgecolor='black')

ax2.set_xlabel('Prediction Confidence (max probability)', fontsize=12)
ax2.set_ylabel('Count', fontsize=12)
ax2.set_title('Confidence Distribution by Correctness', fontsize=14)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.axvline(x=0.5, color='gray', linestyle='--', alpha=0.7)

plt.tight_layout()
fig_path = os.path.join(PATHS["OUTPUT_DIR"], "04_prediction_distribution.png")
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  Saved: {fig_path}")
plt.close()

# ================================================================================
# FIGURE 5: DETAILED CLASSIFICATION REPORT
# ================================================================================

print("\n📊 Figure 5: Classification Report Summary")

fig, ax = plt.subplots(figsize=(10, 6))
fig.suptitle('Classification Report Summary', fontsize=16, fontweight='bold')

# Create data for the report
report_data = []
for i, class_name in enumerate(class_names):
    report_data.append([
        class_name,
        f"{precision[i]:.3f}",
        f"{recall[i]:.3f}",
        f"{f1[i]:.3f}",
        str(support[i])
    ])

# Add macro/weighted averages
macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_test, all_preds, average='macro')
weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(y_test, all_preds, average='weighted')

report_data.append(['', '', '', '', ''])  # Empty row
report_data.append(['macro avg', f"{macro_p:.3f}", f"{macro_r:.3f}", f"{macro_f1:.3f}", str(len(y_test))])
report_data.append(['weighted avg', f"{weighted_p:.3f}", f"{weighted_r:.3f}", f"{weighted_f1:.3f}", str(len(y_test))])

# Create table
columns = ['Class', 'Precision', 'Recall', 'F1-Score', 'Support']
ax.axis('off')
table = ax.table(cellText=report_data, colLabels=columns, 
                 loc='center', cellLoc='center',
                 colColours=['#4a90d9']*5)
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 2)

# Style header
for i in range(5):
    table[(0, i)].set_text_props(color='white', fontweight='bold')

# Style last two rows (averages)
for row in [len(report_data)-1, len(report_data)]:
    for col in range(5):
        if row <= len(report_data):
            table[(row, col)].set_facecolor('#e6f2ff')

plt.tight_layout()
fig_path = os.path.join(PATHS["OUTPUT_DIR"], "05_classification_report.png")
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  Saved: {fig_path}")
plt.close()

# ================================================================================
# FIGURE 6: ERROR ANALYSIS
# ================================================================================

print("\n📊 Figure 6: Error Analysis")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Error Analysis', fontsize=16, fontweight='bold')

# Misclassification flow (Sankey-style visualization)
ax1 = axes[0]

# Create error flow matrix (excluding diagonal)
error_matrix = cm.copy()
np.fill_diagonal(error_matrix, 0)

# Create a heatmap of just errors
sns.heatmap(error_matrix, annot=True, fmt='d', cmap='Reds',
            xticklabels=class_names, yticklabels=class_names, ax=ax1,
            annot_kws={'size': 14})
ax1.set_xlabel('Predicted (Incorrect)', fontsize=12)
ax1.set_ylabel('Actual', fontsize=12)
ax1.set_title('Misclassification Counts\n(Where errors occur)', fontsize=14)

# Per-class error rate
ax2 = axes[1]
error_rates = 1 - np.diag(cm) / cm.sum(axis=1)
bars = ax2.bar(class_names, error_rates * 100, color=['#2ecc71', '#3498db', '#e74c3c'], 
               edgecolor='black', alpha=0.8)
ax2.set_xlabel('Class', fontsize=12)
ax2.set_ylabel('Error Rate (%)', fontsize=12)
ax2.set_title('Error Rate by Class', fontsize=14)
ax2.set_ylim([0, max(error_rates * 100) * 1.2])
ax2.grid(True, alpha=0.3, axis='y')

# Add value labels
for bar, rate in zip(bars, error_rates):
    ax2.annotate(f'{rate*100:.1f}%', 
                 xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                 xytext=(0, 5), textcoords='offset points',
                 ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
fig_path = os.path.join(PATHS["OUTPUT_DIR"], "06_error_analysis.png")
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  Saved: {fig_path}")
plt.close()

# ================================================================================
# FIGURE 7: MODEL SUMMARY DASHBOARD
# ================================================================================

print("\n📊 Figure 7: Model Summary Dashboard")

fig = plt.figure(figsize=(16, 10))
fig.suptitle('Sentiment Analysis Model - Summary Dashboard', fontsize=18, fontweight='bold')

# Layout
gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)

# 1. Key Metrics Box
ax1 = fig.add_subplot(gs[0, 0])
ax1.axis('off')
metrics_text = f"""
KEY METRICS
━━━━━━━━━━━━━━━━━━━━
Test Accuracy:  {accuracy*100:.2f}%
Macro F1-Score: {macro_f1:.4f}
Weighted F1:    {weighted_f1:.4f}

Training Epochs: {len(history['epoch'])}
Best Epoch: {best_epoch_idx + 1}
"""
ax1.text(0.1, 0.5, metrics_text, transform=ax1.transAxes, fontsize=12,
         verticalalignment='center', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

# 2. Data Summary Box
ax2 = fig.add_subplot(gs[0, 1])
ax2.axis('off')
data_text = f"""
DATA SUMMARY
━━━━━━━━━━━━━━━━━━━━
Test Samples: {len(y_test)}

Negative: {np.sum(y_test == 0)} ({np.sum(y_test == 0)/len(y_test)*100:.1f}%)
Neutral:  {np.sum(y_test == 1)} ({np.sum(y_test == 1)/len(y_test)*100:.1f}%)
Positive: {np.sum(y_test == 2)} ({np.sum(y_test == 2)/len(y_test)*100:.1f}%)
"""
ax2.text(0.1, 0.5, data_text, transform=ax2.transAxes, fontsize=12,
         verticalalignment='center', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

# 3. Model Architecture Box
ax3 = fig.add_subplot(gs[0, 2])
ax3.axis('off')
arch_text = f"""
MODEL ARCHITECTURE
━━━━━━━━━━━━━━━━━━━━
Type: TextCNN + Attention
Embedding: GloVe 100d
Filters: {NUM_FILTERS} per kernel
Kernels: {KERNEL_SIZES}
Dropout: {DROPOUT}
"""
ax3.text(0.1, 0.5, arch_text, transform=ax3.transAxes, fontsize=12,
         verticalalignment='center', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

# 4. Mini confusion matrix
ax4 = fig.add_subplot(gs[1, 0])
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, ax=ax4,
            cbar=False, annot_kws={'size': 10})
ax4.set_title('Normalized Confusion Matrix', fontsize=12)

# 5. Loss curve (mini)
ax5 = fig.add_subplot(gs[1, 1])
ax5.plot(history['epoch'], history['train_loss'], 'b-', label='Train', linewidth=2)
ax5.plot(history['epoch'], history['val_loss'], 'r-', label='Val', linewidth=2)
ax5.axvline(x=epochs[best_epoch_idx], color='green', linestyle='--', alpha=0.7)
ax5.set_xlabel('Epoch')
ax5.set_ylabel('Loss')
ax5.set_title('Training Progress', fontsize=12)
ax5.legend(fontsize=9)
ax5.grid(True, alpha=0.3)

# 6. Per-class F1 bar
ax6 = fig.add_subplot(gs[1, 2])
bars = ax6.bar(class_names, f1, color=colors, edgecolor='black', alpha=0.8)
ax6.set_ylabel('F1-Score')
ax6.set_title('F1-Score by Class', fontsize=12)
ax6.set_ylim([0, 1])
ax6.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, f1):
    ax6.annotate(f'{val:.2f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                 xytext=(0, 3), textcoords='offset points', ha='center', fontsize=10)

# 7. Class distribution comparison
ax7 = fig.add_subplot(gs[2, :])
x = np.arange(len(class_names))
width = 0.25

bars1 = ax7.bar(x - width, actual_counts, width, label='Actual', color='steelblue', alpha=0.8)
bars2 = ax7.bar(x, pred_counts, width, label='Predicted', color='coral', alpha=0.8)
bars3 = ax7.bar(x + width, [np.sum((y_test == i) & (all_preds == i)) for i in range(num_classes)], 
                width, label='Correct', color='green', alpha=0.8)

ax7.set_xlabel('Sentiment Class', fontsize=12)
ax7.set_ylabel('Count', fontsize=12)
ax7.set_title('Prediction Breakdown by Class', fontsize=12)
ax7.set_xticks(x)
ax7.set_xticklabels(class_names)
ax7.legend(fontsize=10)
ax7.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
fig_path = os.path.join(PATHS["OUTPUT_DIR"], "07_summary_dashboard.png")
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  Saved: {fig_path}")
plt.close()

# ================================================================================
# PRINT FINAL SUMMARY
# ================================================================================

print("\n" + "=" * 80)
print("EVALUATION COMPLETE")
print("=" * 80)

print(f"""
┌─────────────────────────────────────────────────────────────┐
│                    FINAL RESULTS SUMMARY                     │
├─────────────────────────────────────────────────────────────┤
│  Test Accuracy:        {accuracy*100:>6.2f}%                          │
│  Macro F1-Score:       {macro_f1:>6.4f}                           │
│  Weighted F1-Score:    {weighted_f1:>6.4f}                           │
├─────────────────────────────────────────────────────────────┤
│  Per-Class Results:                                          │
│    Negative:  P={precision[0]:.3f}  R={recall[0]:.3f}  F1={f1[0]:.3f}             │
│    Neutral:   P={precision[1]:.3f}  R={recall[1]:.3f}  F1={f1[1]:.3f}             │
│    Positive:  P={precision[2]:.3f}  R={recall[2]:.3f}  F1={f1[2]:.3f}             │
├─────────────────────────────────────────────────────────────┤
│  Training completed in {len(history['epoch'])} epochs                            │
│  Best model saved at epoch {best_epoch_idx + 1}                            │
└─────────────────────────────────────────────────────────────┘
""")

print(f"\n📁 All visualizations saved to: {PATHS['OUTPUT_DIR']}/")
print("\nFiles generated:")
for f in sorted(os.listdir(PATHS["OUTPUT_DIR"])):
    if f.endswith('.png'):
        print(f"  - {f}")

print("\n✅ Ready for your presentation!")
