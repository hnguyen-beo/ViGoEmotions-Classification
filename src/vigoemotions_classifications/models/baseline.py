"""E1: ViSoBERT with a multi-label linear classification head."""
from torch import nn
from transformers import AutoModel


class BaselineModel(nn.Module):
    """Return one logit per emotion, without applying sigmoid."""

    def __init__(self, backbone, num_labels, dropout=0.1, revision=None):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone, revision=revision)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = encoded.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls))
