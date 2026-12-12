
import argparse
import math
import torch
import torch.nn as nn
import numpy as np

from pathlib import Path
from tokenizers import Tokenizer
from torch.utils.data import Dataset, DataLoader
from llms_from_scratch.ch04 import GPTModel, LayerNorm


GPT_CONFIG = {
    "vocab_size": 16000,
    "context_length": 256,
    "emb_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False
}


class RMSNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        dtype_original = x.dtype
        x_fp32 = x.float()

        media_quadrados = x_fp32.pow(2).mean(
            dim=-1, keepdim=True
        )

        x_normalizado = x_fp32 * torch.rsqrt(
            media_quadrados + self.eps
        )

        return (self.scale * x_normalizado).to(dtype_original)


def substituir_layernorm_por_rmsnorm(modulo):
    for nome, filho in modulo.named_children():
        if isinstance(filho, LayerNorm):
            emb_dim = filho.scale.numel()
            setattr(modulo, nome, RMSNorm(emb_dim))
        else:
            substituir_layernorm_por_rmsnorm(filho)

    return modulo


class GPTDatasetTokens(Dataset):
    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(
            token_ids.astype(np.int64)
        )

        self.max_length = max_length
        self.stride = stride

        self.n = len(
            range(0, len(token_ids) - max_length, stride)
        )

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        i = idx * self.stride

        x = self.ids[i:i + self.max_length]
        y = self.ids[i + 1:i + self.max_length + 1]

        return x, y


@torch.no_grad()
def bits_por_byte(model, loader, max_lotes=None):
    model.eval()
    soma_loss, soma_bytes = 0.0, 0

    for k, (xb, yb) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break

        logits = model(xb.to(device))

        soma_loss += torch.nn.functional.cross_entropy(
            logits.flatten(0, 1),
            yb.to(device).flatten(),
            reduction="sum"
        ).item()

        soma_bytes += bytes_por_token[yb].sum().item()

    model.train()

    return soma_loss / (math.log(2) * soma_bytes)


def main():
    global device, bytes_por_token

    parser = argparse.ArgumentParser(
        description="Avaliação dos modelos GPT-2"
    )

    parser.add_argument("--texto", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--checkpoint", required=True)

    parser.add_argument(
        "--modelo",
        choices=["vanilla", "rmsnorm"],
        required=True
    )

    parser.add_argument(
        "--batch-size", type=int, default=128
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = Tokenizer.from_file(args.tokenizer)
    eot_id = tokenizer.token_to_id("<|endoftext|>")

    if tokenizer.get_vocab_size() != GPT_CONFIG["vocab_size"]:
        raise ValueError("Vocabulário incompatível.")

    if eot_id is None:
        raise ValueError("Token EOT não encontrado.")

    # Mesma contagem de bytes do notebook
    bytes_por_token = torch.tensor([
        len(
            tokenizer.decode(
                [i], skip_special_tokens=False
            ).encode("utf-8")
        )
        for i in range(tokenizer.get_vocab_size())
    ])

    bytes_por_token[eot_id] = 1

    texto = Path(args.texto).read_text(encoding="utf-8")

    SEP = "\n<|endoftext|>\n"

    docs = [
        d for d in texto.split(SEP) if d.strip()
    ]

    token_ids = []

    for doc in docs:
        token_ids.extend(tokenizer.encode(doc).ids)
        token_ids.append(eot_id)

    token_ids = np.asarray(token_ids, dtype=np.int64)

    dataset = GPTDatasetTokens(
        token_ids,
        max_length=256,
        stride=256
    )

    if len(dataset) == 0:
        raise ValueError(
            "Texto insuficiente para formar uma janela."
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False
    )

    model = GPTModel(GPT_CONFIG)

    if args.modelo == "rmsnorm":
        model = substituir_layernorm_por_rmsnorm(model)

    model.load_state_dict(
        torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=True
        )
    )

    model.to(device)

    bpb = bits_por_byte(model, loader)

    print(f"Modelo: {args.modelo}")
    print(f"Dispositivo: {device}")
    print(f"Arquivo: {args.texto}")
    print(f"Tokens avaliados: {len(dataset) * 256}")
    print(f"BPB: {bpb:.4f}")


if __name__ == "__main__":
    main()
