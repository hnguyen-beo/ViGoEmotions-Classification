"""ViSoBERT pooler -> dropout 0.2 -> linear, matching reference cell 38."""
from torch import nn
from transformers import AutoConfig, AutoModel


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
