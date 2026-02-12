"""CLI interface for fraud signal text classifier."""

import argparse
import logging
import torch
import json
from pathlib import Path
from typing import List, Tuple
import pandas as pd

from src.model import FraudSignalClassifier
from src.dataset import FraudDataset
from src.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def setup_device() -> str:
    """Setup compute device."""
    if torch.cuda.is_available():
        device = "cuda"
        logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        device = "cpu"
        logger.info("Using CPU")
    return device


def train_command(args):
    """Train a fraud signal classifier."""
    logger.info("=== Training Fraud Signal Classifier ===")
    
    device = setup_device()
    
    # Load data
    logger.info(f"Loading training data from {args.train_file}")
    train_df = pd.read_csv(args.train_file)
    train_texts = train_df[args.text_column].tolist()
    train_labels = train_df[args.label_column].astype(int).tolist()
    
    # Create model
    model = FraudSignalClassifier(
        model_name=args.model,
        num_classes=2
    ).to(device)
    
    tokenizer = model.get_tokenizer()
    
    # Create dataloaders
    if args.val_file:
        logger.info(f"Loading validation data from {args.val_file}")
        val_df = pd.read_csv(args.val_file)
        val_texts = val_df[args.text_column].tolist()
        val_labels = val_df[args.label_column].astype(int).tolist()
    else:
        # Simple train/val split if no val file
        split_idx = int(len(train_texts) * 0.8)
        val_texts = train_texts[split_idx:]
        val_labels = train_labels[split_idx:]
        train_texts = train_texts[:split_idx]
        train_labels = train_labels[:split_idx]
    
    train_loader, val_loader, class_weights = FraudDataset.create_dataloaders(
        train_texts, train_labels, val_texts, val_labels,
        tokenizer, batch_size=args.batch_size, max_length=args.max_length, device=device
    )
    
    class_weights = class_weights.to(device)
    
    # Training
    trainer = Trainer(model, device=device, lr=args.lr)
    best_f1 = 0.0
    
    for epoch in range(args.epochs):
        logger.info(f"\nEpoch {epoch + 1}/{args.epochs}")
        trainer.train_epoch(train_loader, class_weights)
        metrics = trainer.evaluate(val_loader)
        
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            # Save best model
            model_path = Path(args.output_dir) / "best_model.pt"
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), model_path)
            logger.info(f"Saved best model to {model_path}")
    
    logger.info("Training complete!")


def infer_command(args):
    """Run inference on text samples."""
    logger.info("=== Fraud Signal Inference ===")
    
    device = setup_device()
    
    # Load model
    model = FraudSignalClassifier(model_name=args.model, num_classes=2).to(device)
    model_path = Path(args.model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    tokenizer = model.get_tokenizer()
    trainer = Trainer(model, device=device)
    
    # Load test data
    test_df = pd.read_csv(args.test_file)
    texts = test_df[args.text_column].tolist()
    
    results = []
    logger.info(f"Processing {len(texts)} samples...")
    
    for i, text in enumerate(texts):
        encoding = tokenizer(
            text,
            max_length=args.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        
        pred, prob = trainer.predict(input_ids, attention_mask)
        
        results.append({
            "text": text,
            "prediction": pred,
            "fraud_probability": prob
        })
        
        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i + 1}/{len(texts)}")
    
    # Save results
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")
    
    logger.info(f"Results saved to {output_path}")
    logger.info(f"Fraud rate: {sum(r['prediction'] for r in results) / len(results) * 100:.2f}%")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Fraud Signal Text Classifier")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train a new model")
    train_parser.add_argument("--train-file", required=True, help="Training CSV file")
    train_parser.add_argument("--val-file", help="Validation CSV file (optional)")
    train_parser.add_argument("--text-column", default="text", help="Text column name")
    train_parser.add_argument("--label-column", default="label", help="Label column name")
    train_parser.add_argument("--model", default="distilbert-base-uncased", help="HuggingFace model")
    train_parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    train_parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    train_parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    train_parser.add_argument("--max-length", type=int, default=128, help="Max token length")
    train_parser.add_argument("--output-dir", default="./models", help="Output directory")
    train_parser.set_defaults(func=train_command)
    
    # Infer command
    infer_parser = subparsers.add_parser("infer", help="Run inference")
    infer_parser.add_argument("--test-file", required=True, help="Test CSV file")
    infer_parser.add_argument("--model-path", required=True, help="Trained model path")
    infer_parser.add_argument("--model", default="distilbert-base-uncased", help="HuggingFace model")
    infer_parser.add_argument("--text-column", default="text", help="Text column name")
    infer_parser.add_argument("--max-length", type=int, default=128, help="Max token length")
    infer_parser.add_argument("--output-file", default="predictions.jsonl", help="Output JSONL file")
    infer_parser.set_defaults(func=infer_command)
    
    args = parser.parse_args()
    
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
