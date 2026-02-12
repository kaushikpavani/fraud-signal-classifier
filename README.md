# Fraud Signal Text Classifier

A PyTorch-based transformer classifier for detecting fraud-indicative language patterns in transaction descriptions, return claims, and customer communications.

## What It Does

This tool fine-tunes HuggingFace transformer models (DistilBERT by default) to identify fraud signals in text. It handles class imbalance with weighted loss, provides interpretable predictions with attention weights, and includes professional metrics (F1, precision, recall, AUC, specificity).

**Key features:**
- Binary classification of text as fraud or legitimate
- Handles imbalanced datasets with automatic class weighting
- Attention-based explainability (see which tokens matter)
- Production-ready metrics (F1, precision, recall, ROC-AUC)
- Simple CLI for training and inference

## Installation

```bash
pip install -r requirements.txt
```

**Requirements:**
- PyTorch >= 2.0.0
- Transformers >= 4.35.0
- scikit-learn >= 1.3.0
- pandas >= 2.0.0
- numpy >= 1.24.0

## Usage

### Training

```bash
python main.py train \
  --train-file data/train.csv \
  --val-file data/val.csv \
  --model distilbert-base-uncased \
  --epochs 3 \
  --batch-size 32 \
  --output-dir ./models
```

**Arguments:**
- `--train-file`: CSV with columns `text` and `label` (0=legitimate, 1=fraud)
- `--val-file`: (optional) Validation CSV; if omitted, 80/20 split is used
- `--text-column`: Column name for text (default: "text")
- `--label-column`: Column name for labels (default: "label")
- `--model`: HuggingFace model ID (default: "distilbert-base-uncased")
- `--batch-size`: Batch size (default: 32)
- `--epochs`: Number of training epochs (default: 3)
- `--lr`: Learning rate (default: 2e-5)
- `--max-length`: Max token sequence length (default: 128)
- `--output-dir`: Where to save the model (default: "./models")

**Output:** Saves `best_model.pt` with the best validation F1 score.

### Inference

```bash
python main.py infer \
  --test-file data/test.csv \
  --model-path ./models/best_model.pt \
  --output-file predictions.jsonl
```

**Arguments:**
- `--test-file`: CSV with text column
- `--model-path`: Path to trained model
- `--text-column`: Text column name (default: "text")
- `--max-length`: Max token length (default: 128)
- `--output-file`: Output JSONL file (default: "predictions.jsonl")

**Output:** JSONL with predictions (one per line):
```json
{"text": "sample text", "prediction": 1, "fraud_probability": 0.92}
{"text": "another sample", "prediction": 0, "fraud_probability": 0.15}
```

## Example Data Format

**CSV input (train/val/test):**
```csv
text,label
"returned item but wrong size",0
"returned for cash refund no receipt",1
"friendly customer service issue",0
```

## Example Training Session

```bash
# Prepare training data
echo 'text,label
legitimate transaction description,0
suspicious return claim no receipt,1' > data/train.csv

# Train
python main.py train \
  --train-file data/train.csv \
  --epochs 3 \
  --output-dir ./models

# Evaluate on test data
python main.py infer \
  --test-file data/test.csv \
  --model-path ./models/best_model.pt \
  --output-file predictions.jsonl

# Check results
cat predictions.jsonl
```

## Model Details

**Architecture:**
- Transformer encoder (DistilBERT or custom)
- Classification head: 2-layer MLP with dropout
- Attention extraction for interpretability

**Training:**
- AdamW optimizer with L2 regularization
- Weighted cross-entropy loss (handles class imbalance)
- Validation after each epoch
- Best model saved based on F1 score

**Evaluation Metrics:**
- **F1 Score**: Harmonic mean of precision and recall
- **Precision**: True positives / (true positives + false positives)
- **Recall**: True positives / (true positives + false negatives)
- **AUC-ROC**: Area under receiver operating characteristic curve
- **Specificity**: True negatives / (true negatives + false positives)

## Limitations

1. **Text-only**: Works only on text input; ignores transaction metadata
2. **Binary classification**: Designed for fraud/legitimate only
3. **Language**: Pre-trained on English; performance on other languages not tested
4. **Data quality**: Requires clean, labeled CSV input; garbage in = garbage out
5. **Imbalance handling**: Class weights help but extreme imbalance (>99% legitimate) may need resampling
6. **Context**: Treats each text independently; doesn't model sequential patterns in user behavior

## Future Improvements

- Multi-label classification (e.g., type of fraud)
- Sequence models for temporal patterns
- Ensemble methods (combine multiple models)
- LIME-based feature importance for high-stakes decisions
- API endpoint for production serving

## License

MIT License — use freely in projects.
