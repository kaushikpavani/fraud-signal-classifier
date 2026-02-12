"""Training and evaluation utilities."""

import torch
import torch.nn as nn
import logging
from typing import Dict, Tuple
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
import numpy as np

logger = logging.getLogger(__name__)


class Trainer:
    """Trainer for fraud signal classification."""
    
    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        lr: float = 2e-5,
        weight_decay: float = 0.01
    ):
        """
        Initialize trainer.
        
        Args:
            model: PyTorch model
            device: Device (cpu or cuda)
            lr: Learning rate
            weight_decay: L2 regularization
        """
        self.model = model
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None
        
    def train_epoch(
        self,
        train_loader,
        class_weights: torch.Tensor
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training dataloader
            class_weights: Class weights for imbalanced data
            
        Returns:
            Dictionary with loss metrics
        """
        self.model.train()
        total_loss = 0.0
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        for batch in train_loader:
            self.optimizer.zero_grad()
            
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels = batch["label"]
            
            logits, _ = self.model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        logger.info(f"Train loss: {avg_loss:.4f}")
        
        return {"train_loss": avg_loss}
    
    def evaluate(self, val_loader) -> Dict[str, float]:
        """
        Evaluate on validation set.
        
        Args:
            val_loader: Validation dataloader
            
        Returns:
            Dictionary with metrics (f1, precision, recall, auc)
        """
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"]
                attention_mask = batch["attention_mask"]
                labels = batch["label"]
                
                logits, _ = self.model(input_ids, attention_mask)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        metrics = {
            "f1": f1_score(all_labels, all_preds, zero_division=0),
            "precision": precision_score(all_labels, all_preds, zero_division=0),
            "recall": recall_score(all_labels, all_preds, zero_division=0),
            "auc": roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
        }
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        metrics["specificity"] = specificity
        
        logger.info(
            f"Validation: F1={metrics['f1']:.4f}, Precision={metrics['precision']:.4f}, "
            f"Recall={metrics['recall']:.4f}, AUC={metrics['auc']:.4f}, Specificity={specificity:.4f}"
        )
        
        return metrics
    
    def predict(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[int, float]:
        """
        Make a single prediction.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            
        Returns:
            (predicted_label, fraud_probability)
        """
        self.model.eval()
        
        with torch.no_grad():
            logits, _ = self.model(input_ids.unsqueeze(0), attention_mask.unsqueeze(0))
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(logits, dim=1).item()
            fraud_prob = probs[0, 1].item()
        
        return pred, fraud_prob
