import torch
import os
from transformers.modeling_utils import prune_linear_layer
from transformers import AutoConfig, BertForSequenceClassification
try:
    from transformers.file_utils import hf_bucket_url, cached_path
    _needs_patch = False
except ImportError:
    from huggingface_hub import hf_hub_url as hf_bucket_url
    _needs_patch = True

if _needs_patch:
    def cached_path(url_or_filename):
        import re
        from huggingface_hub import hf_hub_download
        match = re.match(r'https://huggingface\.co/([^/]+(?:/[^/]+)?)/resolve/[^/]+/(.+)', url_or_filename)
        if match:
            repo_id, filename = match.group(1), match.group(2)
            return hf_hub_download(repo_id=repo_id, filename=filename)
        return url_or_filename

from utils.utils import calculate_parameters

# ─── Architecture-agnostic helpers ──────────────────────────────────────────

def get_backbone(model):
    """Return (backbone_module, arch_name) for BERT / RoBERTa / DistilBERT."""
    if hasattr(model, "bert"):
        return model.bert, "bert"
    elif hasattr(model, "roberta"):
        return model.roberta, "roberta"
    elif hasattr(model, "distilbert"):
        return model.distilbert, "distilbert"
    raise AttributeError(
        f"Cannot find backbone on {type(model).__name__}. "
        f"Expected 'bert', 'roberta', or 'distilbert'."
    )

def get_encoder_layers(backbone, arch):
    if arch in ("bert", "roberta"):
        return backbone.encoder.layer
    return backbone.transformer.layer   # distilbert

class LayerAccessor:
    """Unified read/write interface to per-layer submodules."""
    def __init__(self, layer, arch):
        self._l    = layer
        self._arch = arch

    def _is_bert(self):  return self._arch in ("bert", "roberta")

    # ── attention ────────────────────────────────────────────────────────
    @property
    def attn_query(self):
        return self._l.attention.self.query if self._is_bert() else self._l.attention.q_lin
    @attn_query.setter
    def attn_query(self, v):
        if self._is_bert(): self._l.attention.self.query = v
        else:               self._l.attention.q_lin      = v

    @property
    def attn_key(self):
        return self._l.attention.self.key if self._is_bert() else self._l.attention.k_lin
    @attn_key.setter
    def attn_key(self, v):
        if self._is_bert(): self._l.attention.self.key = v
        else:               self._l.attention.k_lin    = v

    @property
    def attn_value(self):
        return self._l.attention.self.value if self._is_bert() else self._l.attention.v_lin
    @attn_value.setter
    def attn_value(self, v):
        if self._is_bert(): self._l.attention.self.value = v
        else:               self._l.attention.v_lin      = v

    @property
    def attn_output(self):
        return self._l.attention.output.dense if self._is_bert() else self._l.attention.out_lin
    @attn_output.setter
    def attn_output(self, v):
        if self._is_bert(): self._l.attention.output.dense = v
        else:               self._l.attention.out_lin      = v

    @property
    def attn_ln(self):
        return self._l.attention.output.LayerNorm if self._is_bert() else self._l.sa_layer_norm
    @attn_ln.setter
    def attn_ln(self, v):
        if self._is_bert(): self._l.attention.output.LayerNorm = v
        else:               self._l.sa_layer_norm               = v

    # ── FFN ──────────────────────────────────────────────────────────────
    @property
    def ffn_up(self):
        return self._l.intermediate.dense if self._is_bert() else self._l.ffn.lin1
    @ffn_up.setter
    def ffn_up(self, v):
        if self._is_bert(): self._l.intermediate.dense = v
        else:               self._l.ffn.lin1           = v

    @property
    def ffn_down(self):
        return self._l.output.dense if self._is_bert() else self._l.ffn.lin2
    @ffn_down.setter
    def ffn_down(self, v):
        if self._is_bert(): self._l.output.dense = v
        else:               self._l.ffn.lin2     = v

    @property
    def ffn_ln(self):
        return self._l.output.LayerNorm if self._is_bert() else self._l.output_layer_norm
    @ffn_ln.setter
    def ffn_ln(self, v):
        if self._is_bert(): self._l.output.LayerNorm  = v
        else:               self._l.output_layer_norm = v

def edit_config(config, additional_args):
    config.transform_embedding = additional_args.transform_embedding
    config.do_distill = additional_args.do_distill
    config.do_layer_distill = additional_args.do_layer_distill

def initialize_layer_transformation(model):
    if model.layer_transformation is None:
        return
    model.layer_transformation.weight.data.copy_(
        torch.eye(len(model.layer_transformation.weight)))
    model.layer_transformation.bias.data.fill_(0)

def load_model_with_zs(model_path, model_class, zs=None):
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        config = AutoConfig.from_pretrained(model_path)
    model = model_class.from_pretrained(model_path, config=config)
    p = os.path.join(model_path, "pytorch_model.bin")
    loaded_weights = torch.load(p, map_location="cpu")
    model.load_state_dict(loaded_weights, strict=False)
    print(f"Load weights from {model_path}")

    update_params(model, zs)
    print(f"Model Size before pruning: {calculate_parameters(model)}")
    prune_model_with_z(zs, model)
    print(f"Model Size after pruning: {calculate_parameters(model)}")
    return model

def load_model(model_path, model_class, zs=None):
    assert zs is not None
    model = load_model_with_zs(model_path, model_class, zs)
    print(f"Model Size: {calculate_parameters(model)}")
    return model

# load the l0 module
def load_l0_module(model_path):
    l0_module_path = os.path.join(model_path, "l0_module.pt")
    if os.path.exists(l0_module_path):
        return torch.load(l0_module_path, map_location=torch.device('cpu'))
    else:
        return None

# z values could be in [0, 1), we update the parameters accordingly with z values
def update_params(model, zs):
    backbone, arch = get_backbone(model)
    layers = get_encoder_layers(backbone, arch)

    config        = model.config
    hidden_dims   = config.hidden_size
    num_heads     = config.num_attention_heads
    dims_per_head = hidden_dims // num_heads
    num_layers    = config.num_hidden_layers

    if zs is None:
        return

    if "intermediate_z" in zs:
        for i in range(num_layers):
            la  = LayerAccessor(layers[i], arch)
            iz  = zs["intermediate_z"][i].cpu().squeeze().clone()
            la.ffn_down.weight.data = la.ffn_down.weight.data.mul(iz)
            if "mlp_z" in zs:
                mz = zs["mlp_z"][i].cpu()
                la.ffn_down.weight.data = la.ffn_down.weight.data.transpose(0,1).mul(mz).transpose(0,1)
                la.ffn_down.bias.data   = la.ffn_down.bias.data.mul(mz)

    if "head_z" in zs:
        for i in range(num_layers):
            la = LayerAccessor(layers[i], arch)
            hz = zs["head_z"][i].cpu().squeeze().clone()
            hz_expanded = torch.repeat_interleave(hz, dims_per_head)
            la.attn_value.weight.data = la.attn_value.weight.transpose(0,1).data.mul(hz_expanded).transpose(0,1)
            la.attn_value.bias.data   = la.attn_value.bias.data.mul(hz_expanded)
            if "head_layer_z" in zs:
                hlz = zs["head_layer_z"][i].cpu()
                la.attn_output.weight.data = la.attn_output.weight.transpose(0,1).data.mul(hlz).transpose(0,1)
                la.attn_output.bias.data   = la.attn_output.bias.data.mul(hlz)

    if "hidden_z" in zs:
        hidden_z = zs["hidden_z"].cpu().squeeze().clone()
        backbone.embeddings.word_embeddings.weight.data     = backbone.embeddings.word_embeddings.weight.data.mul(hidden_z)
        backbone.embeddings.position_embeddings.weight.data = backbone.embeddings.position_embeddings.weight.data.mul(hidden_z)
        if hasattr(backbone.embeddings, "token_type_embeddings"):
            backbone.embeddings.token_type_embeddings.weight.data = backbone.embeddings.token_type_embeddings.weight.data.mul(hidden_z)

        for i in range(num_layers):
            la = LayerAccessor(layers[i], arch)
            if la.attn_query is not None:
                la.attn_query.weight.data  = la.attn_query.weight.data.mul(hidden_z)
                la.attn_key.weight.data    = la.attn_key.weight.data.mul(hidden_z)
            if la.attn_value is not None:
                la.attn_value.weight.data  = la.attn_value.weight.data.mul(hidden_z)
                la.attn_output.weight.data = la.attn_output.weight.data.transpose(0,1).mul(hidden_z).transpose(0,1)
                la.attn_output.bias.data   = la.attn_output.bias.data.mul(hidden_z)
            if la.ffn_up is not None:
                la.ffn_up.weight.data   = la.ffn_up.weight.data.mul(hidden_z)
                la.ffn_down.weight.data = la.ffn_down.weight.data.transpose(0,1).mul(hidden_z).transpose(0,1)

        if hasattr(backbone, "pooler") and hasattr(backbone.pooler, "dense"):
            backbone.pooler.dense.weight.data = backbone.pooler.dense.weight.data.mul(hidden_z)
        if hasattr(model, "qa_outputs"):
            model.qa_outputs.weight.data = model.qa_outputs.weight.data.mul(hidden_z)


def prune_model_with_z(zs, model):
    if zs is None:
        return None, None
    backbone, arch = get_backbone(model)
    layers     = get_encoder_layers(backbone, arch)
    num_layers = len(layers)

    if "head_z" in zs:
        head_z       = zs.get("head_z",       None)
        head_layer_z = zs.get("head_layer_z", None)
        prune_heads  = {}
        for i in range(len(head_z)):
            hz = head_z[i].cpu().squeeze().clone()
            if head_layer_z is not None:
                hz *= head_layer_z[i]
            idx = torch.where(hz == 0)[0].tolist()
            prune_heads[i] = idx
            print(f"Layer {i}, heads {' '.join(str(h) for h in idx)} pruned.")
        model.prune_heads(prune_heads)

    kept_intermediate_dims = None
    if "intermediate_z" in zs:
        kept_intermediate_dims = {}
        mlp_z = zs.get("mlp_z", None)
        for i in range(len(zs["intermediate_z"])):
            iz = zs["intermediate_z"][i].squeeze().cpu().clone()
            if mlp_z is not None:
                iz *= mlp_z[i]
            kept_intermediate_dims[i] = iz.nonzero().reshape(-1).tolist()

    def prune_ln(ln, index):
        ln.weight = torch.nn.parameter.Parameter(ln.weight.index_select(0, index))
        ln.bias   = torch.nn.parameter.Parameter(ln.bias.index_select(0, index))
        ln.normalized_shape = (len(index),)

    if "hidden_z" in zs:
        hidden_zs = zs["hidden_z"]
        index = torch.LongTensor(
            hidden_zs.squeeze().nonzero().squeeze().tolist()
        ).to(model.device)

        backbone.embeddings.word_embeddings.weight = torch.nn.parameter.Parameter(
            backbone.embeddings.word_embeddings.weight.index_select(1, index).clone().detach())
        backbone.embeddings.word_embeddings.embedding_dim = index.shape[0]
        backbone.embeddings.position_embeddings.weight = torch.nn.parameter.Parameter(
            backbone.embeddings.position_embeddings.weight.index_select(1, index).clone().detach())
        backbone.embeddings.position_embeddings.embedding_dim = index.shape[0]

        if hasattr(backbone.embeddings, "token_type_embeddings"):
            backbone.embeddings.token_type_embeddings.weight = torch.nn.parameter.Parameter(
                backbone.embeddings.token_type_embeddings.weight.index_select(1, index).clone().detach())
            backbone.embeddings.token_type_embeddings.embedding_dim = index.shape[0]

        prune_ln(backbone.embeddings.LayerNorm, index)

        for i in range(num_layers):
            la = LayerAccessor(layers[i], arch)
            if la.attn_query is not None:
                la.attn_query = prune_linear_layer(la.attn_query, index, dim=1)
                la.attn_key   = prune_linear_layer(la.attn_key,   index, dim=1)
            if la.attn_value is not None:
                la.attn_value  = prune_linear_layer(la.attn_value,  index, dim=1)
                la.attn_output = prune_linear_layer(la.attn_output, index, dim=0)
                prune_ln(la.attn_ln, index)
            if la.ffn_up is not None:
                la.ffn_up   = prune_linear_layer(la.ffn_up,   index, dim=1)
                la.ffn_down = prune_linear_layer(la.ffn_down, index, dim=0)
                prune_ln(la.ffn_ln, index)

        # classifier heads — handles BERT-style (.dense) and DistilBERT-style (flat Linear)
        if hasattr(model, "pre_classifier"):   # DistilBERT
            model.pre_classifier = prune_linear_layer(model.pre_classifier, index, dim=1)
        if hasattr(model, "classifier"):
            if hasattr(model.classifier, "dense"):
                model.classifier.dense = prune_linear_layer(model.classifier.dense, index, dim=1)
            elif isinstance(model.classifier, torch.nn.Linear):
                model.classifier = prune_linear_layer(model.classifier, index, dim=1)
        if hasattr(backbone, "pooler") and hasattr(backbone.pooler, "dense"):
            backbone.pooler.dense = prune_linear_layer(backbone.pooler.dense, index, dim=1)
        if hasattr(model, "qa_outputs"):
            model.qa_outputs = prune_linear_layer(model.qa_outputs, index, dim=1)
        if getattr(model, "layer_transformation", None) is not None:
            model.layer_transformation = prune_linear_layer(model.layer_transformation, index, dim=1)
            print("layer transformation", model.layer_transformation.weight.shape)
        if getattr(model, "mha_layer_transformation", None) is not None:
            model.mha_layer_transformation = prune_linear_layer(model.mha_layer_transformation, index, dim=1)

    if kept_intermediate_dims is not None:
        prune_intermediate_layers(model, kept_intermediate_dims)

    for i in range(num_layers):
        la = LayerAccessor(layers[i], arch)
        print(f"Layer: {i}")
        if la.attn_query is not None:
            print("query:", la.attn_query.weight.shape)
            print("key:",   la.attn_key.weight.shape)
        else:
            print("query:", None); print("key:", None)
        if la.attn_value is not None:
            print("value:",  la.attn_value.weight.shape)
            print("output:", la.attn_output.weight.shape)
        else:
            print("value:", None); print("output:", None)
        if la.ffn_up is not None:
            print("up:",   la.ffn_up.weight.shape)
            print("down:", la.ffn_down.weight.shape)
        else:
            print("up:", None); print("down:", None)


def prune_intermediate_layers(model, keep_dims):
    backbone, arch = get_backbone(model)
    layers = get_encoder_layers(backbone, arch)
    device = model.device
    for i in keep_dims:
        la = LayerAccessor(layers[i], arch)
        if len(keep_dims[i]) == 0:
            la.ffn_up   = None
            la.ffn_down = None
        else:
            idx      = torch.LongTensor(keep_dims[i]).to(device)
            la.ffn_up   = prune_linear_layer(la.ffn_up,   index=idx, dim=0)
            la.ffn_down = prune_linear_layer(la.ffn_down, index=idx, dim=1)


def load_zs(model_path):
    if model_path.endswith("zs.pt"):
        zs_path = model_path
    else:
        zs_path = os.path.join(model_path, "zs.pt")

    if os.path.exists(zs_path):
        zs = torch.load(zs_path, map_location="cpu")
        if zs is None:
            model_path = os.path.dirname(model_path)
            l0_module = torch.load(os.path.join(model_path, "l0_module.pt"), map_location="cpu")
            zs = l0_module.forward(training=False)
        return zs
    else:
        return None

def load_pruned_model(model, weights):
    config        = model.config
    dim_per_head  = config.hidden_size // config.num_attention_heads
    zs            = {}

    arch_str = (config.architectures[0].lower()
                if (hasattr(config, "architectures") and config.architectures)
                else "")
    if "distilbert" in arch_str:
        bname = "distilbert"
    elif "roberta" in arch_str:
        bname = "roberta"
    else:
        bname = "bert"

    # hidden_z
    hidden_z = torch.zeros(config.hidden_size)
    emb_key  = f"{bname}.embeddings.word_embeddings.weight"
    if emb_key in weights:
        hidden_z[:weights[emb_key].shape[1]] = 1
    else:
        hidden_z[:] = 1
    zs["hidden_z"] = hidden_z

    # head_z / head_layer_z
    head_z       = torch.zeros(config.num_hidden_layers, config.num_attention_heads)
    head_layer_z = torch.zeros(config.num_hidden_layers)
    for i in range(config.num_hidden_layers):
        if bname == "distilbert":
            key = f"{bname}.transformer.layer.{i}.attention.out_lin.weight"
        else:
            key = f"{bname}.encoder.layer.{i}.attention.output.dense.weight"
        if key in weights:
            remaining_heads = weights[key].shape[-1] // dim_per_head
            head_z[i, :remaining_heads] = 1
            head_layer_z[i] = 1
    zs["head_z"]       = head_z
    zs["head_layer_z"] = head_layer_z

    # intermediate_z / mlp_z
    int_z = torch.zeros(config.num_hidden_layers, config.intermediate_size)
    mlp_z = torch.zeros(config.num_hidden_layers)
    for i in range(config.num_hidden_layers):
        if bname == "distilbert":
            key = f"{bname}.transformer.layer.{i}.ffn.lin2.weight"
        else:
            key = f"{bname}.encoder.layer.{i}.output.dense.weight"
        if key in weights:
            remaining_int_dims = weights[key].shape[-1]
            int_z[i, :remaining_int_dims] = 1
            mlp_z[i] = 1
    zs["intermediate_z"] = int_z
    zs["mlp_z"]          = mlp_z

    prune_model_with_z(zs, model)
    model.load_state_dict(weights, strict=False)
    return model

def get_full_model_size(model_class, model_name):
    model = model_class.from_pretrained(model_name)
    model_size = calculate_parameters(model)
    return model_size