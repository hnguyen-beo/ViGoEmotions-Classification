"""E2: fine-tune ViSoBERT and a cosine head while keeping label embeddings fixed."""
import copy
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel

from .label_embeddings import DEFAULT_OUTPUT, load_label_embeddings
from .preprocessing import sha256_file


def _head_options(hidden_size, projection_dim, initial_scale):
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError('hidden_size must be a positive integer')
    projection_dim = hidden_size if projection_dim is None else projection_dim
    if type(projection_dim) is not int or projection_dim < 1:
        raise ValueError('projection_dim must be a positive integer')
    if (type(initial_scale) not in (int, float) or not math.isfinite(initial_scale)
            or not 0 < initial_scale <= torch.finfo(torch.float32).max):
        raise ValueError('initial_scale must be positive, finite and representable in float32')
    scale = torch.tensor(math.log(initial_scale), dtype=torch.float32).exp()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError('initial_scale overflows or underflows after exp(log_scale)')
    return projection_dim


class LabelSemanticHead(nn.Module):
    """Return z_i = exp(log_scale) * cos(W_h h, W_e e_i) + b_i, without sigmoid.

    E is cloned and registered as a persistent buffer, not an optimizer parameter.
    Both bias-free projections, log_scale, and the per-label bias remain trainable.
    """

    def __init__(self, hidden_size, label_embeddings, projection_dim=None, initial_scale=10.0):
        super().__init__()
        projection_dim = _head_options(hidden_size, projection_dim, initial_scale)
        if (not isinstance(label_embeddings, torch.Tensor) or label_embeddings.ndim != 2
                or label_embeddings.shape[0] < 1 or label_embeddings.shape[1] != hidden_size
                or not label_embeddings.is_floating_point()):
            raise ValueError('Expected floating label embeddings with shape (L, hidden_size)')
        embeddings = label_embeddings.detach().to(device='cpu', dtype=torch.float32).clone()
        if not torch.isfinite(embeddings).all() or (embeddings.norm(dim=1) == 0).any():
            raise ValueError('Label embeddings must be finite and nonzero')
        self.hidden_size = hidden_size
        self.projection_dim = projection_dim
        self.num_labels = embeddings.shape[0]
        self.register_buffer('label_embeddings', embeddings, persistent=True)
        self.text_projection = nn.Linear(hidden_size, projection_dim, bias=False, dtype=torch.float32)
        self.label_projection = nn.Linear(hidden_size, projection_dim, bias=False, dtype=torch.float32)
        self.log_scale = nn.Parameter(torch.tensor(math.log(initial_scale), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(self.num_labels, dtype=torch.float32))

    def forward(self, text_features):
        if text_features.ndim != 2 or text_features.shape[1] != self.hidden_size:
            raise ValueError('Expected text features with shape (batch_size, hidden_size)')
        scale = self.log_scale.exp()
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError('Semantic scale must remain finite and positive')
        text = F.normalize(self.text_projection(text_features), p=2, dim=-1, eps=1e-12)
        labels = F.normalize(self.label_projection(self.label_embeddings), p=2, dim=-1, eps=1e-12)
        return scale * (text @ labels.T) + self.bias


class LabelSemanticModel(nn.Module):
    """ViSoBERT pooler -> dropout -> LabelSemanticHead, with E validated by label ID.

    Construct the text encoder before the head so head initialization cannot
    consume the random state needed for the encoder's missing pooler weights.
    No label-description encoding occurs during forward or checkpoint loading.
    """

    def __init__(self, config, *, mapping, embeddings_path=DEFAULT_OUTPUT,
                 descriptions_path=None, sources_path=None, encoder=None, local_files_only=False):
        super().__init__()
        artifact = load_label_embeddings(embeddings_path, mapping=mapping, config=config,
                                         descriptions_path=descriptions_path)
        metadata = artifact['metadata']
        if (config.get('descriptions_version', metadata['descriptions_version'])
                != metadata['descriptions_version']):
            raise ValueError('Description version differs from the embedding source')
        if sources_path is not None and sha256_file(sources_path) != metadata['sources_sha256']:
            raise ValueError('Description sources differ from the embedding source')
        hidden_size = metadata['hidden_size']
        projection_dim = _head_options(hidden_size, config.get('projection_dim'),
                                       config.get('initial_scale', 10.0))
        dropout = config.get('head_dropout')
        if type(dropout) not in (int, float) or not 0 <= dropout < 1:
            raise ValueError('head_dropout must be in [0, 1)')
        if encoder is None:
            encoder_config = AutoConfig.from_pretrained(
                config['backbone'], revision=config['model_revision'],
                hidden_dropout_prob=config['hidden_dropout_prob'],
                attention_probs_dropout_prob=config['attention_probs_dropout_prob'],
                local_files_only=local_files_only,
            )
            encoder, loading_info = AutoModel.from_pretrained(
                config['backbone'], revision=config['model_revision'], config=encoder_config,
                local_files_only=local_files_only, output_loading_info=True,
            )
            self.encoder_loading_info = json.loads(json.dumps(loading_info))
        else:
            self.encoder_loading_info = {'injected_encoder': True}
        if encoder.config.hidden_size != hidden_size:
            raise ValueError('Text encoder hidden_size differs from label embedding dimensions')
        resolved = getattr(encoder.config, '_commit_hash', None)
        if resolved is not None and resolved != config['model_revision']:
            raise ValueError('Text encoder revision differs from label embedding revision')
        self.bert = encoder
        self.bert.requires_grad_(True)
        self.drop = nn.Dropout(dropout)
        self.head = LabelSemanticHead(hidden_size, artifact['embeddings'], projection_dim,
                                      config.get('initial_scale', 10.0))
        self.model_type = 'label_semantic'
        self.label_mapping = dict(artifact['label_mapping'])
        self.label_names = list(artifact['label_names'])
        self.embedding_metadata = copy.deepcopy(metadata)
        self.embedding_artifact_sha256 = sha256_file(embeddings_path)
        self.embedding_artifact_path = Path(embeddings_path).resolve()
        self.embedding_descriptions_path = Path(descriptions_path).resolve() if descriptions_path else None
        self.embedding_sources_path = Path(sources_path).resolve() if sources_path else None
        self.model_config = {**config, 'model_type': self.model_type,
                             'projection_dim': projection_dim,
                             'initial_scale': config.get('initial_scale', 10.0)}

    def forward(self, input_ids, attention_mask):
        encoded = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = getattr(encoded, 'pooler_output', None)
        if pooled is None:
            raise ValueError('E2 requires pooler_output; raw first-token pooling is not supported')
        return self.head(self.drop(pooled))
