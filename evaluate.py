%%writefile /kaggle/working/projetoLLM/evaluate.py

import argparse
import math
import sys
import subprocess
import importlib.util

def garantir_dependencia(modulo, pacote, sem_dependencias=False):
    if importlib.util.find_spec(modulo) is None:
        comando = [sys.executable, "-m", "pip", "install"]
        if sem_dependencias:
            comando.append("--no-deps")
        print(f"Instalando {pacote}...", flush=True)
        subprocess.check_call(comando + [pacote])
        importlib.invalidate_caches()

for modulo, pacote in [("torch", "torch"), ("numpy", "numpy"),
                       ("tokenizers", "tokenizers")]:
    garantir_dependencia(modulo, pacote)
garantir_dependencia("llms_from_scratch", "llms-from-scratch", True)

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

@torch.no_grad()
def gerar_texto(model, tokenizer, prompt, eot_id, max_tokens=100, temperature=1.0, top_k=None, top_p=1.0, seed=123):
    model.eval()
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    ids = tokenizer.encode(prompt).ids

    if not ids:
        raise ValueError("O prompt não possui tokens.")

    idx = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device
    )

    context_length = GPT_CONFIG["context_length"]
    for _ in range(max_tokens):
        idx_cond = idx[:, -context_length:]
        logits = model(idx_cond)
        logits = logits[:, -1, :]
        logits = logits / temperature
        
        if top_k is not None:
            valores, indices = torch.topk(logits, top_k, dim=-1)
            
            logits_filtrados = torch.full_like(logits, float("-inf"))
            logits_filtrados.scatter_(-1, indices, valores)
            logits = logits_filtrados

        if top_p < 1.0:
            logits_ordenados, indices_ordenados = (
                torch.sort(
                    logits,
                    descending=True,
                    dim=-1
                )
            )
            probabilidades = torch.softmax(logits_ordenados, dim=-1)
            probabilidades_acumuladas = (probabilidades.cumsum(dim=-1))

            remover = probabilidades_acumuladas >= top_p

            remover[..., 1:] = remover[..., :-1].clone()
            remover[..., 0] = False

            logits_ordenados = logits_ordenados.masked_fill(remover, float("-inf"))
            logits = torch.full_like(logits, float("-inf"))

            logits.scatter_(-1, indices_ordenados, logits_ordenados)

        probs = torch.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)

        if idx_next.item() == eot_id:
            break

        idx = torch.cat(
            (idx, idx_next), dim=1
        )

    return tokenizer.decode(idx.squeeze(0).tolist())

BASE_DIR = Path(__file__).resolve().parent
KAGGLE_INPUT = Path("/kaggle/input/datasets/nicolebritomaracaj")
BACKUP_VANILLA = KAGGLE_INPUT / "gpt2-checkpoint"
BACKUP_RMSNORM = KAGGLE_INPUT / "gpt2-rmsnorm-checkpoints"
CORPUS_DIR = (Path("/kaggle/working/corpus")
              if Path("/kaggle/working").is_dir()
              else BASE_DIR / "corpus")

def localizar_arquivo(candidatos):
    for caminho in candidatos:
        if caminho.is_file():
            return caminho
    raise FileNotFoundError("Arquivos não encontrados: " +
                            ", ".join(map(str, candidatos)))

def preparar_corpus():
    import zipfile

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    caminho_val = CORPUS_DIR / "val.txt"
    if caminho_val.is_file():
        return caminho_val

    garantir_dependencia("gdown", "gdown")
    import gdown

    caminho_zip = CORPUS_DIR / "corpus.zip"
    if not zipfile.is_zipfile(caminho_zip):
        print("Corpus não encontrado. Baixando...", flush=True)
        gdown.download(
            id="1bwMhXvZK0QXUrbeXQLq3cmyGuQGfZ2Ch",
            output=str(caminho_zip), quiet=False
        )
    if not zipfile.is_zipfile(caminho_zip):
        raise RuntimeError("Não foi possível baixar um ZIP válido do corpus.")

    with zipfile.ZipFile(caminho_zip) as arquivo:
        candidatos = [n for n in arquivo.namelist()
                      if not n.endswith("/") and Path(n).name == "val.txt"]
        if len(candidatos) != 1:
            raise RuntimeError("Esperado exatamente um val.txt no corpus.")
        import shutil
        temporario = caminho_val.with_suffix(".tmp")
        with arquivo.open(candidatos[0]) as origem, temporario.open("wb") as destino:
            shutil.copyfileobj(origem, destino)
        temporario.replace(caminho_val)

    print(f"Corpus recuperado: {caminho_val}")
    return caminho_val

def main():
    global device, bytes_por_token

    parser = argparse.ArgumentParser(
        description="Avaliação e geração de texto com GPT-2"
    )

    parser.add_argument("--modo", choices=["bpb", "generate"], default="bpb")
    parser.add_argument("--tokenizer")
    parser.add_argument("--checkpoint")

    parser.add_argument(
        "--modelo",
        choices=["vanilla", "rmsnorm"],
        required=True
    )

    parser.add_argument("--texto")
    parser.add_argument("--batch-size", type=int, default=128)

    parser.add_argument("--prompt")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--seed", type=int, default=123)

    args = parser.parse_args()

    if args.modo == "bpb":
        if args.batch_size <= 0:
            parser.error("--batch-size deve ser maior que zero.")

    if args.modo == "generate":
        if not args.prompt or not args.prompt.strip():
            parser.error("--prompt é obrigatório no modo generate.")

        if not math.isfinite(args.temperature) or args.temperature <= 0:
            parser.error("--temperature deve ser maior que zero e finita.")

        if args.top_k is not None:
            if not 1 <= args.top_k <= GPT_CONFIG["vocab_size"]:
                parser.error("--top-k deve estar entre 1 e 16000.")

        if not 0 < args.top_p <= 1:
            parser.error("--top-p deve estar entre 0 e 1, excluindo zero.")

        if args.max_tokens <= 0:
            parser.error("--max-tokens deve ser maior que zero.")

    if args.tokenizer is None:
        args.tokenizer = str(localizar_arquivo([
            BACKUP_VANILLA / "meu_tokenizador/tokenizer.json",
            BASE_DIR / "meu_tokenizador/tokenizer.json"
        ]))
    if args.checkpoint is None:
        backup = BACKUP_VANILLA if args.modelo == "vanilla" else BACKUP_RMSNORM
        nome = f"{args.modelo}_otimizado_final.pt"
        args.checkpoint = str(localizar_arquivo([
            backup / "checkpoints" / nome,
            BASE_DIR / "checkpoints" / nome
        ]))

    if args.modo == "bpb":
        caminho_texto = Path(args.texto) if args.texto else CORPUS_DIR / "val.txt"
        if not caminho_texto.is_file():
            if caminho_texto.resolve() == (CORPUS_DIR / "val.txt").resolve():
                caminho_texto = preparar_corpus()
            else:
                raise FileNotFoundError(f"Arquivo informado não encontrado: {caminho_texto}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = Tokenizer.from_file(args.tokenizer)
    eot_id = tokenizer.token_to_id("<|endoftext|>")

    if tokenizer.get_vocab_size() != GPT_CONFIG["vocab_size"]:
        raise ValueError("Vocabulário incompatível.")

    if eot_id != 0:
        raise ValueError("ID do token EOT incompatível.")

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
    model.eval()

    print(f"Modelo: {args.modelo}")
    print(f"Dispositivo: {device}")

    # ==================================================
    # MODO 1: GERAÇÃO DE TEXTO
    # ==================================================

    if args.modo == "generate":
        texto_gerado = gerar_texto(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            eot_id=eot_id,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed
        )

        print(f"Prompt: {args.prompt}")
        print(f"Temperatura: {args.temperature}")
        print(f"Top-k: {args.top_k}")
        print(f"Top-p: {args.top_p}")
        print(f"Semente: {args.seed}")
        print(f"Máximo de novos tokens: {args.max_tokens}")

        print("\nTexto gerado:\n")
        print(texto_gerado)

        return

    # ==================================================
    # MODO 2: AVALIAÇÃO DE BPB
    # ==================================================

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

    texto = caminho_texto.read_text(
        encoding="utf-8"
    )

    SEP = "\n<|endoftext|>\n"

    docs = [
        d for d in texto.split(SEP) if d.strip()
    ]

    token_ids = []

    for doc in docs:

        token_ids.extend(
            tokenizer.encode(doc).ids
        )

        token_ids.append(eot_id)

    token_ids = np.asarray(
        token_ids, dtype=np.int64
    )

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

    bpb = bits_por_byte(model, loader)

    print(f"Arquivo: {caminho_texto}")
    print(f"Tokens avaliados: {len(dataset) * 256}")
    print(f"BPB: {bpb:.4f}")

if __name__ == "__main__":
    main()
