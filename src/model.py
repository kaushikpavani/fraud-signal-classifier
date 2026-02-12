"""Fraud signal text classifier using transformer models."""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class FraudSignalClassifier(nn.Module):
    """Transformer-based fraud signal detector with attention-based explainability."""
    
    def __init__(self, model_name: str = "distilbert-base-uncased", num_classes: int = 2):
        """
        Initialize the classifier.
        
        Args:
            model_name: HuggingFace model identifier
            num_classes: Number of output classes (default: binary)
        """
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        
        self.transformer = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.transformer.config.hidden_size
        
        # Classification head
        self.dropout = nn.Dropout(0.2)
        self.fc1 = nn.Linear(self.hidden_size, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with attention extraction.
        
        Args:
            input_ids: Token IDs (batch_size, seq_len)
            attention_mask: Attention mask (batch_size, seq_len)
            
        Returns:
            logits: Classification logits (batch_size, num_classes)
            attention_weights: Mean attention weights for explainability
        """
        # Get transformer output
        transformer_output = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            return_dict=True
        )
        
        # Use [CLS] token representation
        cls_output = transformer_output.last_hidden_state[:, 0, :]
        
        # Extract attention weights (mean across heads and layers)
        if transformer_output.attentions:
            attention_weights = torch.stack(transformer_output.attentions).mean(dim=(0, 1))
        else:
            attention_weights = None
        
        # Classification head
        x = self.dropout(cls_output)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        logits = self.fc2(x)
        
        return logits, attention_weights
    
    def get_tokenizer(self):
        """Return the tokenizer for this model."""
        return AutoTokenizer.from_pretrained(self.model_name)
