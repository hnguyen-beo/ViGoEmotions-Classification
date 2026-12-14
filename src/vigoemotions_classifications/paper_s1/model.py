"""ViSoBERT pooler -> dropout 0.2 -> linear, matching reference cell 38."""
from torch import nn
from transformers import AutoConfig, AutoModel

from .preprocessing import ROOT


class PaperScenario1Model(nn.Module):
    def __init__(self, config, *, encoder=None, local_files_only=False):
        super().__init__()
        if encoder is None:
            encoder_config = AutoConfig.from_pretrained(
                config['backbone'], revision=config['model_revision'],
                hidden_dropout_prob=config['hidden_dropout_prob'],
                attention_probs_dropout_prob=config['attention_probs_dropout_prob'],
                local_files_only=local_files_only,
            )
            encoder = AutoModel.from_pretrained(
                config['backbone'], revision=config['model_revision'], config=encoder_config,
                local_files_only=local_files_only,
            )
        self.bert = encoder
        self.drop = nn.Dropout(config['head_dropout'])
        self.fc = nn.Linear(self.bert.config.hidden_size, config['num_labels'])

    def forward(self, input_ids, attention_mask):
        encoded = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = encoded.pooler_output
        if pooled is None:
            raise ValueError('ViSoBERT must return pooler_output for the paper baseline')
        return self.fc(self.drop(pooled))


def build_model(config, *, mapping, base_dir=ROOT, local_files_only=False):
    """Dispatch by saved model type; legacy E1 configs default to the linear head.

    Relative semantic input paths are rooted at the repository for training and at the
    run directory for evaluation, so runs can be moved to another machine.
    """
    from pathlib import Path

    model_type = config.get('model_type', 'linear')
    if model_type == 'linear':
        return PaperScenario1Model(config, local_files_only=local_files_only)
    if model_type not in ('label_semantic', 'correlation_semantic'):
        raise ValueError(f'Unknown model_type: {model_type}')
    paths = {}
    keys = ['embeddings_path', 'descriptions_path', 'sources_path']
    if model_type == 'correlation_semantic':
        keys += ['correlation_path', 'correlation_sources_path']
    for key in keys:
        if not config.get(key):
            raise ValueError(f'{model_type} requires {key}')
        paths[key] = Path(base_dir) / config[key]
    if model_type == 'correlation_semantic':
        from .correlation_semantic import CorrelationSemanticModel
        return CorrelationSemanticModel(config, mapping=mapping,
                                        local_files_only=local_files_only, **paths)
    from .label_semantic import LabelSemanticModel
    return LabelSemanticModel(config, mapping=mapping, local_files_only=local_files_only, **paths)
