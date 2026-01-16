import types

import torch

from flow_matching import FlowMatching
from models import FlowUNet1D
from utils import AE_SMILES_decoder, AE_SMILES_encoder, regexTokenizer


class DummyTextEncoder2(torch.nn.Module):
    def __init__(self, vocab_size, hidden_dim):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, hidden_dim)

    def forward(self, input_ids, attention_mask=None, return_dict=True):
        hidden = self.embedding(input_ids)
        return types.SimpleNamespace(last_hidden_state=hidden)


class DummyTextDecoder(torch.nn.Module):
    def __init__(self, vocab_size, hidden_dim):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, hidden_dim)
        self.proj = torch.nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        return_dict=True,
        is_decoder=True,
        return_logits=True,
    ):
        hidden = self.embedding(input_ids)
        return self.proj(hidden)


class DummyAutoencoder(torch.nn.Module):
    def __init__(self, tokenizer, hidden_dim=8, output_dim=4):
        super().__init__()
        self.tokenizer = tokenizer
        self.device = torch.device("cpu")
        self.text_encoder2 = DummyTextEncoder2(len(tokenizer), hidden_dim)
        self.text_encoder = DummyTextDecoder(len(tokenizer), hidden_dim)
        self.output_dim = output_dim
        self.encode_prefix = torch.nn.Linear(hidden_dim, output_dim)
        self.decode_prefix = torch.nn.Linear(output_dim, hidden_dim)

    def to(self, *args, **kwargs):
        module = super().to(*args, **kwargs)
        if args:
            module.device = args[0]
        elif "device" in kwargs:
            module.device = kwargs["device"]
        return module


def test_tokenizer_roundtrip():
    tokenizer = regexTokenizer(vocab_path="./vocab_bpe_300_sc.txt", max_len=16)
    ids = tokenizer(["CCO"])
    assert ids.shape == (1, 16)
    decoded = tokenizer.decode(ids)[0]
    assert isinstance(decoded, str)


def test_flow_unet_io():
    model = FlowUNet1D(
        input_size=8,
        in_channels=4,
        base_channels=8,
        num_blocks=2,
        cross_attn=0,
        condition_dim=8,
        num_heads=2,
    )
    x = torch.randn(2, 4, 8, 1)
    t = torch.rand(2)
    out = model(x, t)
    assert out.shape == x.shape


def test_tiny_pipeline():
    tokenizer = regexTokenizer(vocab_path="./vocab_bpe_300_sc.txt", max_len=8)
    ae_model = DummyAutoencoder(tokenizer).to(torch.device("cpu"))
    smiles = ["CCO", "N"]
    latents = AE_SMILES_encoder(smiles, ae_model).permute(0, 2, 1).unsqueeze(-1)

    flow_model = FlowUNet1D(
        input_size=latents.size(2),
        in_channels=latents.size(1),
        base_channels=8,
        num_blocks=2,
        cross_attn=0,
        condition_dim=8,
        num_heads=2,
    )
