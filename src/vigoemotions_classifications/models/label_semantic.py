"""E2: ViSoBERT with a fixed label embedding matrix and a cosine-based head.

Example notebook usage::

    model = LabelSemanticModel(
        backbone='uitnlp/visobert', num_labels=28,
        embeddings_path='artifacts/label_embeddings.pt', mapping=mapping,
    )

The encoder revision defaults to the one recorded in the embedding artifact.
Forward returns logits for the shared trainer's BCEWithLogitsLoss.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

from ..preprocessing import validate_mapping


def _load_embedding_artifact(path, num_labels, mapping):
    """Check row identities before connecting label embeddings to model outputs."""
    if type(num_labels) is not int or num_labels < 1:
        raise ValueError('num_labels must be a positive integer')
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(artifact, dict) or not {
        'embeddings', 'label_mapping', 'label_names', 'metadata',
    }.issubset(artifact):
        raise ValueError('Expected an artifact created by label_embeddings.py')
    validate_mapping(artifact['label_mapping'], num_labels)
    label_names = [name for name, _ in sorted(
        artifact['label_mapping'].items(), key=lambda pair: pair[1])]
    if artifact['label_names'] != label_names:
        raise ValueError('Embedding row order does not match its label mapping')
    if mapping is not None:
        validate_mapping(mapping, num_labels)
        if mapping != artifact['label_mapping']:
            raise ValueError('Embedding label mapping differs from the experiment mapping')
    embeddings, metadata = artifact['embeddings'], artifact['metadata']
    if (not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2
            or embeddings.shape[0] != num_labels or embeddings.shape[1] < 1):
        raise ValueError('Expected embeddings with shape (num_labels, hidden_size)')
    if (not isinstance(metadata, dict) or metadata.get('pooling') != 'cls'
            or metadata.get('num_labels') != num_labels
            or metadata.get('hidden_size') != embeddings.shape[1]):
        raise ValueError('Embedding metadata must describe matching dimensions and CLS pooling')
    return artifact


class LabelSemanticHead(nn.Module):
    """Learn text/label projections, a positive scale and one bias per label.

    The projection dimension defaults to hidden_size. E is a persistent buffer;
    both projection matrices remain trainable. No sigmoid is applied here.
    """

    def __init__(self, hidden_size, label_embeddings, projection_dim=None,
                 initial_scale=10.0):
        super().__init__()
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError('hidden_size must be a positive integer')
        projection_dim = hidden_size if projection_dim is None else projection_dim
        if type(projection_dim) is not int or projection_dim < 1:
            raise ValueError('projection_dim must be a positive integer')
        if (isinstance(initial_scale, bool) or not isinstance(initial_scale, (int, float))
                or not math.isfinite(initial_scale) or initial_scale <= 0):
            raise ValueError('initial_scale must be a finite positive number')
        if (not isinstance(label_embeddings, torch.Tensor) or label_embeddings.ndim != 2
                or label_embeddings.shape[0] < 1 or label_embeddings.shape[1] != hidden_size
                or not label_embeddings.is_floating_point()):
            raise ValueError('Expected floating-point label embeddings with shape (L, hidden_size)')
        embeddings = label_embeddings.detach().to(device='cpu', dtype=torch.float32).clone()
        if not torch.isfinite(embeddings).all() or (embeddings.norm(dim=1) == 0).any():
            raise ValueError('Label embeddings must be finite and contain no zero vectors')
        self.register_buffer('label_embeddings', embeddings)
        self.text_projection = nn.Linear(hidden_size, projection_dim, bias=False)
        self.label_projection = nn.Linear(hidden_size, projection_dim, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(initial_scale), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(embeddings.shape[0]))

    def forward(self, text_features):
        """Return z_i = exp(log_scale) * cos(W_h h, W_e e_i) + b_i."""
        text = F.normalize(self.text_projection(text_features), dim=-1)
        labels = F.normalize(self.label_projection(self.label_embeddings), dim=-1)
        return self.log_scale.exp() * (text @ labels.T) + self.bias


class LabelSemanticModel(nn.Module):
    """Fine-tune the text encoder and semantic head while keeping E fixed.

    Pass the experiment's mapping to verify output label identities. Backbone,
    revision and CLS pooling must agree with the embedding artifact. Like E1,
    dropout is applied to the text CLS vector before classification.
    """

    def __init__(self, backbone, num_labels,
                 embeddings_path='artifacts/label_embeddings.pt', dropout=0.1,
                 revision=None, projection_dim=None, initial_scale=10.0, mapping=None):
        super().__init__()
        artifact = _load_embedding_artifact(embeddings_path, num_labels, mapping)
        metadata = artifact['metadata']
        if str(backbone) != metadata.get('backbone'):
            raise ValueError('Backbone differs from the one used to create label embeddings')
        artifact_revision = metadata.get('resolved_revision') or metadata.get('requested_revision')
        if revision is not None and artifact_revision is not None and revision != artifact_revision:
            raise ValueError('Backbone revision differs from the label embedding revision')
        self.backbone = str(backbone)
        self.revision = revision if revision is not None else artifact_revision
        self.num_labels = num_labels
        self.label_mapping = dict(artifact['label_mapping'])
        self.label_names = list(artifact['label_names'])
        self.embedding_metadata = dict(metadata)
        # Construct/validate the head before loading the potentially large encoder.
        self.head = LabelSemanticHead(
            metadata['hidden_size'], artifact['embeddings'], projection_dim, initial_scale,
        )
        self.dropout = nn.Dropout(dropout)
        # Classification uses raw CLS, so the pretrained pooler is unnecessary.
        self.encoder = AutoModel.from_pretrained(
            self.backbone, revision=self.revision, add_pooling_layer=False,
        )
        if self.encoder.config.hidden_size != metadata['hidden_size']:
            raise ValueError('Text encoder hidden size differs from label embedding size')

    def forward(self, input_ids, attention_mask):
        """Return raw logits of shape (batch_size, num_labels)."""
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                               return_dict=True)
        cls = encoded.last_hidden_state[:, 0, :]
        return self.head(self.dropout(cls))
