"""E3: signed correlation residual on fixed E before the E2 label projection."""
import copy
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel

from .correlation import DEFAULT_OUTPUT as DEFAULT_CORRELATION_OUTPUT
from .correlation import ATOL32, RTOL32, load_label_correlation
from .label_embeddings import DEFAULT_OUTPUT, load_label_embeddings
from .label_semantic import LabelSemanticHead, _head_options
from .preprocessing import sha256_file


def _enhanced_embeddings(embeddings, correlation, alpha):
    # The zero branch uses E itself, preserving the E2 computation exactly.
    enhanced = embeddings if alpha.item() == 0 else embeddings + alpha * (correlation @ embeddings)
    if not torch.isfinite(enhanced).all() or (enhanced.norm(dim=1) == 0).any():
        raise ValueError("Enhanced label embeddings E' must be finite and nonzero")
    return enhanced


def _correlation_buffers(embeddings, label_correlation, correlation_alpha):
    size = embeddings.shape[0]
    if (not isinstance(label_correlation, torch.Tensor)
            or label_correlation.layout != torch.strided
            or label_correlation.shape != (size, size)
            or not label_correlation.is_floating_point()):
        raise ValueError('Expected floating normalized label correlation with shape (L, L)')
    correlation = label_correlation.detach().to(device='cpu', dtype=torch.float32).clone()
    if not torch.isfinite(correlation).all() or torch.count_nonzero(correlation.diag()):
        raise ValueError('Normalized label correlation must be finite with zero diagonal')
    row_sums = correlation.abs().sum(dim=1)
    nonzero_sums = row_sums[row_sums > 0]
    if not torch.allclose(nonzero_sums, torch.ones_like(nonzero_sums),
                          rtol=RTOL32, atol=ATOL32):
        raise ValueError('Nonzero normalized correlation rows must have absolute sum one')
    if (type(correlation_alpha) not in (int, float) or not math.isfinite(correlation_alpha)
            or not 0 <= correlation_alpha <= 1):
        raise ValueError('correlation_alpha must be a finite number in [0, 1]')
    alpha = torch.tensor(correlation_alpha, dtype=torch.float32)
    _enhanced_embeddings(embeddings, correlation, alpha)
    return correlation, alpha


class CorrelationSemanticHead(LabelSemanticHead):
    """E' = E + alpha * (C_tilde @ E); logits use the trainable E2 cosine head.

    E, signed row-L1 C_tilde and alpha are separate persistent buffers. E' is
    recomputed before W_e on every forward; neither projection is detached.
    """

    def __init__(self, hidden_size, label_embeddings, label_correlation, correlation_alpha,
                 projection_dim=None, initial_scale=10.0):
        super().__init__(hidden_size, label_embeddings, projection_dim, initial_scale)
        correlation, alpha = _correlation_buffers(
            self.label_embeddings, label_correlation, correlation_alpha)
        self.register_buffer('label_correlation', correlation, persistent=True)
        self.register_buffer('correlation_alpha', alpha, persistent=True)

    def effective_label_embeddings(self):
        return _enhanced_embeddings(
            self.label_embeddings, self.label_correlation, self.correlation_alpha)

    def forward(self, text_features):
        if text_features.ndim != 2 or text_features.shape[1] != self.hidden_size:
            raise ValueError('Expected text features with shape (batch_size, hidden_size)')
        scale = self.log_scale.exp()
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError('Semantic scale must remain finite and positive')
        text = F.normalize(self.text_projection(text_features), p=2, dim=-1, eps=1e-12)
        labels = F.normalize(self.label_projection(self.effective_label_embeddings()),
                             p=2, dim=-1, eps=1e-12)
        logits = scale * (text @ labels.T) + self.bias
        if not torch.isfinite(logits).all():
            raise ValueError('Correlation semantic logits must be finite')
        return logits


class CorrelationSemanticModel(nn.Module):
    """ViSoBERT pooler -> E2 dropout -> correlation-enhanced semantic head.

    Validate both artifacts and E' before loading the backbone. As in E2,
    construct the encoder before the head; correlation consumes no RNG.
    No label encoding or Pearson estimation occurs during forward/loading.
    """

    def __init__(self, config, *, mapping, embeddings_path=DEFAULT_OUTPUT,
                 correlation_path=DEFAULT_CORRELATION_OUTPUT, descriptions_path=None,
                 sources_path=None, correlation_sources_path=None, encoder=None,
                 local_files_only=False):
        super().__init__()
        artifact = load_label_embeddings(embeddings_path, mapping=mapping, config=config,
                                         descriptions_path=descriptions_path)
        metadata = artifact['metadata']
        if (config.get('descriptions_version', metadata['descriptions_version'])
                != metadata['descriptions_version']):
            raise ValueError('Description version differs from the embedding source')
        if sources_path is not None and sha256_file(sources_path) != metadata['sources_sha256']:
            raise ValueError('Description sources differ from the embedding source')
        correlation = load_label_correlation(
            correlation_path, mapping=mapping, config=config, sources_path=correlation_sources_path)
        alpha = config.get('correlation_alpha')
        _correlation_buffers(artifact['embeddings'], correlation['normalized'], alpha)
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
        self.head = CorrelationSemanticHead(
            hidden_size, artifact['embeddings'], correlation['normalized'], alpha,
            projection_dim, config.get('initial_scale', 10.0))
        self.model_type = 'correlation_semantic'
        self.label_mapping = dict(artifact['label_mapping'])
        self.label_names = list(artifact['label_names'])
        self.embedding_metadata = copy.deepcopy(metadata)
        self.embedding_artifact_sha256 = sha256_file(embeddings_path)
        self.embedding_artifact_path = Path(embeddings_path).resolve()
        self.embedding_descriptions_path = Path(descriptions_path).resolve() if descriptions_path else None
        self.embedding_sources_path = Path(sources_path).resolve() if sources_path else None
        self.correlation_metadata = copy.deepcopy(correlation['metadata'])
        self.correlation_artifact_sha256 = sha256_file(correlation_path)
        self.correlation_artifact_path = Path(correlation_path).resolve()
        self.correlation_sources_path = (Path(correlation_sources_path).resolve()
                                         if correlation_sources_path else None)
        self.model_config = {**config, 'experiment': 'E3_paper_s1', 'model_type': self.model_type,
                             'projection_dim': projection_dim, 'correlation_alpha': alpha,
                             'initial_scale': config.get('initial_scale', 10.0)}

    def forward(self, input_ids, attention_mask):
        encoded = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = getattr(encoded, 'pooler_output', None)
        if pooled is None:
            raise ValueError('E3 requires pooler_output; raw first-token pooling is not supported')
        return self.head(self.drop(pooled))
