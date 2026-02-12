"""Dataset utilities for fraud signal classification."""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)


class FraudDataset(Dataset):
    """PyTorch dataset for fraud signal text classification."""
    
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 128,
        device: str = "cpu"
    ):
        """
        Initialize dataset.
        
        Args:
            texts: List of text samples
            labels: List of binary labels (0=legitimate, 1=fraud)
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length for padding/truncation
            device: Device for tensors
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = device
        
        # Compute class weights for imbalanced data
        unique_labels, counts = np.unique(labels, return_counts=True)
        total = len(labels)
        self.class_weights = torch.tensor(
            [total / (len(unique_labels) * c) for c in counts],
            dtype=torch.float32,
            device=device
        )
        
        logger.info(f"Dataset: {len(texts)} samples, {np.sum(labels)} fraud signals")
        logger.info(f"Class weights: {self.class_weights.cpu().numpy()}")
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> dict:
        """Get a single sample."""
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze().to(self.device),
            "attention_mask": encoding["attention_mask"].squeeze().to(self.device),
            "label": torch.tensor(label, dtype=torch.long, device=self.device)
        }
    
    @staticmethod
    def create_dataloaders(
        train_texts: List[str],
        train_labels: List[int],
        val_texts: List[str],
        val_labels: List[int],
        tokenizer,
        batch_size: int = 32,
        max_length: int = 128,
        device: str = "cpu"
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Create train and validation dataloaders.
        
        Args:
            train_texts: Training texts
            train_labels: Training labels
            val_texts: Validation texts
            val_labels: Validation labels
            tokenizer: HuggingFace tokenizer
            batch_size: Batch size
            max_length: Max token length
            device: Device for tensors
            
        Returns:
            (train_loader, val_loader)
        """
        train_dataset = FraudDataset(train_texts, train_labels, tokenizer, max_length, device)
        val_dataset = FraudDataset(val_texts, val_labels, tokenizer, max_length, device)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, train_dataset.class_weights
