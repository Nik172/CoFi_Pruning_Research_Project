import logging
import math
import os
from typing import Optional, Union

import torch
from torch import nn
from torch.nn import CrossEntropyLoss, MSELoss
from torch.nn import functional as F

from transformers.models.distilbert.modeling_distilbert import (
    DistilBertForSequenceClassification,
    DistilBertModel,
    TransformerBlock,
    MultiHeadSelfAttention,
    FFN,
    Transformer,
    Embeddings as DistilBertEmbeddings,
)
from transformers.modeling_outputs import SequenceClassifierOutput, BaseModelOutput
from transformers import AutoConfig

try:
    from transformers.file_utils import hf_bucket_url, cached_path
except ImportError:
    from huggingface_hub import hf_hub_url as hf_bucket_url
    def cached_path(url_or_filename):
        import re
        from huggingface_hub import hf_hub_download
        match = re.match(
            r'https://huggingface\.co/([^/]+(?:/[^/]+)?)/resolve/[^/]+/(.+)',
            url_or_filename
        )
        if match:
            return hf_hub_download(repo_id=match.group(1), filename=match.group(2))
        return url_or_filename

from models.modeling_bert import CoFiLayerNorm
from utils.cofi_utils import load_pruned_model

logger = logging.getLogger(__name__)


def normalize_distilbert_config(config):
    """
    Add BERT-style attribute aliases to DistilBERT config so that L0Module,
    which reads config.hidden_size / intermediate_size / num_attention_heads /
    num_hidden_layers, works without modification.
    """
    if not hasattr(config, "hidden_size"):
        config.hidden_size = config.dim
    if not hasattr(config, "intermediate_size"):
        config.intermediate_size = config.hidden_dim
    if not hasattr(config, "num_attention_heads"):
        config.num_attention_heads = config.n_heads
    if not hasattr(config, "num_hidden_layers"):
        config.num_hidden_layers = config.n_layers
    if not hasattr(config, "hidden_dropout_prob"):
        config.hidden_dropout_prob = config.dropout
    if not hasattr(config, "attention_probs_dropout_prob"):
        config.attention_probs_dropout_prob = config.attention_dropout
    if not hasattr(config, "layer_norm_eps"):
        config.layer_norm_eps = 1e-12
    return config


# ─────────────────────────────────────────────────────────────────────────────
# Embeddings
# ─────────────────────────────────────────────────────────────────────────────

class CoFiDistilBertEmbeddings(DistilBertEmbeddings):
    """Replaces LayerNorm with CoFiLayerNorm for hidden_z support."""

    def __init__(self, config):
        super().__init__(config)
        self.LayerNorm = CoFiLayerNorm(config.dim, eps=1e-12)

    def forward(self, input_ids=None, inputs_embeds=None, hidden_z=None):
        if input_ids is not None:
            input_shape = input_ids.size()
            device = input_ids.device
        else:
            input_shape = inputs_embeds.size()[:-1]
            device = inputs_embeds.device

        seq_length = input_shape[1]
        position_ids = torch.arange(seq_length, dtype=torch.long, device=device)
        position_ids = position_ids.unsqueeze(0).expand(input_shape)

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = inputs_embeds + position_embeddings

        if hidden_z is not None:
            embeddings = embeddings.mul(hidden_z)
        embeddings = self.LayerNorm(embeddings, hidden_z)
        embeddings = self.dropout(embeddings)
        if hidden_z is not None:
            embeddings = embeddings.mul(hidden_z)
        return embeddings


# ─────────────────────────────────────────────────────────────────────────────
# Attention
# ─────────────────────────────────────────────────────────────────────────────

class CoFiMultiHeadSelfAttention(MultiHeadSelfAttention):

    def __init__(self, config):
        super().__init__(config)
        self.pruned_heads = set()          # needed by prune_heads

    def prune_heads(self, heads):
        if len(heads) == 0:
            return
        try:
            from transformers.pytorch_utils import find_pruneable_heads_and_indices
        except ImportError:
            from transformers.modeling_utils import find_pruneable_heads_and_indices
        try:
            from transformers.pytorch_utils import prune_linear_layer
        except ImportError:
            from transformers.modeling_utils import prune_linear_layer

        dim_per_head = self.dim // self.n_heads
        heads, index = find_pruneable_heads_and_indices(
            heads, self.n_heads, dim_per_head, self.pruned_heads
        )
        if len(index) == 0:
            self.q_lin   = None
            self.k_lin   = None
            self.v_lin   = None
            self.out_lin = None
        else:
            self.q_lin   = prune_linear_layer(self.q_lin,   index)
            self.k_lin   = prune_linear_layer(self.k_lin,   index)
            self.v_lin   = prune_linear_layer(self.v_lin,   index)
            self.out_lin = prune_linear_layer(self.out_lin, index, dim=1)
        self.n_heads = self.n_heads - len(heads)
        self.dim     = dim_per_head * self.n_heads
        self.pruned_heads = self.pruned_heads.union(heads)

    def forward(self, query, key, value, mask, head_z=None, output_attentions=False):
        # all heads pruned
        if self.v_lin is None:
            return (None, None) if output_attentions else (None,)

        bs, q_length, dim = query.size()
        k_length    = key.size(1)
        dim_per_head = self.dim // self.n_heads

        def shape(x):
            return x.view(bs, -1, self.n_heads, dim_per_head).transpose(1, 2)

        def unshape(x):
            return x.transpose(1, 2).contiguous().view(bs, -1, self.n_heads * dim_per_head)

        q = shape(self.q_lin(query)) / math.sqrt(dim_per_head)
        k = shape(self.k_lin(key))
        v = shape(self.v_lin(value))

        scores = torch.matmul(q, k.transpose(2, 3))
        if mask is not None:
            mask   = (mask == 0).view(bs, 1, 1, k_length).expand_as(scores)
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

        weights = nn.functional.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        context = torch.matmul(weights, v)

        if head_z is not None:
            context = context * head_z

        context = unshape(context)
        context = self.out_lin(context)
        return (context, weights) if output_attentions else (context,)


# ─────────────────────────────────────────────────────────────────────────────
# FFN
# ─────────────────────────────────────────────────────────────────────────────

class CoFiFFN(FFN):
    """Injects intermediate_z and mlp_z gating into DistilBERT's FFN."""

    def forward(self, input, intermediate_z=None, mlp_z=None, hidden_z=None):
        x = self.lin1(input)
        x = self.activation(x)

        if intermediate_z is not None:
            x = x * intermediate_z

        x = self.lin2(x)

        if mlp_z is not None:
            x = x * mlp_z
        if hidden_z is not None:
            x = x * hidden_z

        x = self.dropout(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Transformer block
# ─────────────────────────────────────────────────────────────────────────────

class CoFiTransformerBlock(TransformerBlock):
    """Full CoFi pruning support for a single DistilBERT transformer block."""

    def __init__(self, config):
        super().__init__(config)
        self.attention    = CoFiMultiHeadSelfAttention(config)
        self.sa_layer_norm     = CoFiLayerNorm(config.dim, eps=1e-12)
        self.ffn               = CoFiFFN(config)
        self.output_layer_norm = CoFiLayerNorm(config.dim, eps=1e-12)

    def forward(self, x, attn_mask=None, head_mask=None, output_attentions=False,
                head_z=None, head_layer_z=None, intermediate_z=None, mlp_z=None, hidden_z=None):

        sa_out = self.attention(
            query=x, key=x, value=x, mask=attn_mask,
            head_z=head_z, output_attentions=output_attentions,
        )
        if output_attentions:
            sa_out, sa_weights = sa_out
        else:
            sa_out = sa_out[0]

        # ── attention residual ────────────────────────────────────────────
        if sa_out is None:
            sa_normed = x   # entire attention block pruned — pass through
        else:
            if head_layer_z is not None:
                sa_out = sa_out * head_layer_z
            if hidden_z is not None:
                sa_out = sa_out * hidden_z
            sa_out    = self.dropout(sa_out)
            sa_normed = self.sa_layer_norm(sa_out + x, hidden_z)
            if hidden_z is not None:
                sa_normed = sa_normed * hidden_z

        # ── FFN ──────────────────────────────────────────────────────────
        if self.ffn.lin1 is None:
            ffn_normed = sa_normed   # entire FFN pruned — pass through
        else:
            ffn_out    = self.ffn(sa_normed, intermediate_z, mlp_z, hidden_z)
            ffn_normed = self.output_layer_norm(ffn_out + sa_normed, hidden_z)
            if hidden_z is not None:
                ffn_normed = ffn_normed * hidden_z

        return (ffn_normed, sa_weights) if output_attentions else (ffn_normed,)


# ─────────────────────────────────────────────────────────────────────────────
# Transformer stack
# ─────────────────────────────────────────────────────────────────────────────

class CoFiTransformer(Transformer):
    def __init__(self, config):
        super().__init__(config)
        self.layer = nn.ModuleList(
            [CoFiTransformerBlock(config) for _ in range(config.n_layers)]
        )

    def forward(
        self,
        x,
        attn_mask=None,
        head_mask=None,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=None,
        head_z=None,
        head_layer_z=None,
        intermediate_z=None,
        mlp_z=None,
        hidden_z=None,
    ):
        all_hidden_states = () if output_hidden_states else None
        all_attentions    = () if output_attentions    else None
        hidden_state = x

        for i, layer_module in enumerate(self.layer):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_state,)

            layer_out = layer_module(
                x=hidden_state,
                attn_mask=attn_mask,
                head_mask=head_mask[i] if head_mask is not None else None,
                output_attentions=output_attentions,
                head_z=head_z[i]           if head_z           is not None else None,
                head_layer_z=head_layer_z[i] if head_layer_z   is not None else None,
                intermediate_z=intermediate_z[i] if intermediate_z is not None else None,
                mlp_z=mlp_z[i]             if mlp_z            is not None else None,
                hidden_z=hidden_z,
            )
            hidden_state = layer_out[0]
            if output_attentions:
                all_attentions = all_attentions + (layer_out[1],)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_state,)

        if not return_dict:
            return tuple(
                v for v in [hidden_state, all_hidden_states, all_attentions] if v is not None
            )
        return BaseModelOutput(
            last_hidden_state=hidden_state,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Model + classifier
# ─────────────────────────────────────────────────────────────────────────────

class CoFiDistilBertModel(DistilBertModel):
    def __init__(self, config):
        super().__init__(config)
        self.embeddings  = CoFiDistilBertEmbeddings(config)
        self.transformer = CoFiTransformer(config)

    def _prune_heads(self, heads_to_prune):
        for layer, heads in heads_to_prune.items():
            self.transformer.layer[layer].attention.prune_heads(heads)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        head_mask=None,
        inputs_embeds=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        head_z=None,
        head_layer_z=None,
        intermediate_z=None,
        mlp_z=None,
        hidden_z=None,
    ):
        output_attentions    = output_attentions    if output_attentions    is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict          = return_dict          if return_dict          is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Specify either input_ids or inputs_embeds, not both.")
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        if attention_mask is None:
            input_shape = input_ids.size() if input_ids is not None else inputs_embeds.size()[:-1]
            attention_mask = torch.ones(input_shape, device=device)

        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)

        embedding_output = self.embeddings(
            input_ids=input_ids, inputs_embeds=inputs_embeds, hidden_z=hidden_z
        )

        return self.transformer(
            x=embedding_output,
            attn_mask=attention_mask,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            head_z=head_z,
            head_layer_z=head_layer_z,
            intermediate_z=intermediate_z,
            mlp_z=mlp_z,
            hidden_z=hidden_z,
        )


class CoFiDistilBertForSequenceClassification(DistilBertForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        normalize_distilbert_config(config)
        self.distilbert = CoFiDistilBertModel(config)

        self.do_layer_distill = getattr(config, "do_layer_distill", False)
        self.layer_transformation = (
            nn.Linear(config.dim, config.dim) if self.do_layer_distill else None
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        if os.path.exists(pretrained_model_name_or_path):
            weights = torch.load(
                os.path.join(pretrained_model_name_or_path, "pytorch_model.bin"),
                map_location="cpu",
            )
        else:
            resolved = cached_path(
                hf_bucket_url(pretrained_model_name_or_path, filename="pytorch_model.bin")
            )
            weights = torch.load(resolved, map_location="cpu")

        # gamma/beta → weight/bias (legacy checkpoint format)
        for old, new in [("gamma", "weight"), ("beta", "bias")]:
            for key in list(weights.keys()):
                if old in key:
                    weights[key.replace(old, new)] = weights.pop(key)

        config = kwargs.get("config") or AutoConfig.from_pretrained(pretrained_model_name_or_path)
        normalize_distilbert_config(config)
        config.do_layer_distill = False

        model = cls(config)
        load_pruned_model(model, weights)
        return model

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,   # accepted but ignored — DistilBERT has no segment embeddings
        position_ids=None,     # accepted but ignored — DistilBERT computes these internally
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        head_z=None,
        head_layer_z=None,
        intermediate_z=None,
        mlp_z=None,
        hidden_z=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        distilbert_output = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            head_z=head_z,
            head_layer_z=head_layer_z,
            intermediate_z=intermediate_z,
            mlp_z=mlp_z,
            hidden_z=hidden_z,
        )

        hidden_state  = distilbert_output[0]          # [bs, seq_len, dim]
        pooled_output = hidden_state[:, 0]            # [CLS] token
        pooled_output = self.pre_classifier(pooled_output)
        pooled_output = nn.ReLU()(pooled_output)
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            if self.num_labels == 1:
                loss = MSELoss()(logits.squeeze(), labels.squeeze())
            else:
                loss = CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,) + distilbert_output[1:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=distilbert_output.hidden_states,
            attentions=distilbert_output.attentions,
        )