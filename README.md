# Projeto GPT-2 em português — Trilha da Graduação

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

## Sumário

- [Sobre o projeto](#sobre-o-projeto)
- [Objetivos](#objetivos)
- [Conjunto de dados](#conjunto-de-dados)
- [Tokenização](#tokenização)
- [Arquitetura dos modelos](#arquitetura-dos-modelos)
- [Modificação arquitetural](#modificação-arquitetural)
- [Configuração do treinamento](#configuração-do-treinamento)
- [Resultados experimentais](#resultados-experimentais)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Tecnologias utilizadas](#tecnologias-utilizadas)
- [Execução no Kaggle](#execução-no-kaggle)
- [Execução local](#execução-local)
- [Geração de texto](#geração-de-texto)
- [Argumentos do avaliador](#argumentos-do-avaliador)   
- [Reprodução do treinamento](#reprodução-do-treinamento)
- [Integridade dos checkpoints](#integridade-dos-checkpoints)
- [Reprodutibilidade e limitações](#reprodutibilidade-e-limitações)
- [Conclusão](#conclusão)
- [Referências](#referências)
- [Autoria](#autoria)

---

## Sobre o projeto

Este projeto apresenta o treinamento de um modelo de linguagem baseado na arquitetura GPT-2, utilizando um corpus em português composto por introduções de trabalhos acadêmicos da Universidade Federal de Campina Grande (UFCG).

O desenvolvimento foi fundamentado no livro *Build a Large Language Model (From Scratch)*, de Sebastian Raschka, e nas implementações disponibilizadas em seu [repositório oficial](https://github.com/rasbt/LLMs-from-scratch).

O principal objetivo consiste em investigar os impactos da substituição da **Layer Normalization (LayerNorm)** pela **Root Mean Square Layer Normalization (RMSNorm)**, considerando a qualidade dos modelos e sua eficiência computacional.

Foram treinados dois modelos:

- **GPT-2 Vanilla:** arquitetura de referência com LayerNorm.
- **GPT-2 RMSNorm:** arquitetura modificada com RMSNorm.

Ambos foram treinados do zero, utilizando o mesmo tokenizador, orçamento de tokens, semente aleatória e configuração de treinamento.

---

## Objetivos

- Desenvolver um tokenizador Byte-Level BPE para a língua portuguesa.
- Comparar o tokenizador próprio com o tokenizador de referência da UFCG e o tokenizador original do GPT-2.
- Treinar um modelo Transformer decoder-only.
- Implementar a RMSNorm como alternativa à LayerNorm.
- Comparar a qualidade e a eficiência computacional dos modelos.
- Explorar estratégias de geração de texto com Temperature, Top-k e Top-p.
- Garantir a reprodução dos experimentos por meio de configurações, logs e checkpoints.
- Disponibilizar um avaliador independente para novos conjuntos de teste.

---

## Conjunto de dados

O corpus utilizado é composto por introduções de trabalhos acadêmicos da UFCG, escritos em português.

Os dados foram organizados em três subconjuntos:

| Subconjunto | Finalidade |
|---|---|
| Treinamento | Treinamento do tokenizador e aprendizado dos parâmetros dos modelos |
| Validação | Acompanhamento do desempenho dos modelos |
| Teste | Avaliação final da capacidade de generalização |

Após a pré-tokenização, foram obtidas as seguintes quantidades de tokens:

| Subconjunto | Quantidade de tokens |
|---|---:|
| Treinamento | 27.454.726 |
| Validação | 1.576.385 |

> **Nota:** o conjunto de teste será disponibilizado posteriormente pelo professor e não foi utilizado durante o treinamento ou ajuste dos modelos.

---

## Tokenização

Foi desenvolvido um tokenizador próprio utilizando o algoritmo **Byte-Level Byte Pair Encoding (BPE)**, treinado exclusivamente sobre o conjunto de treinamento.

### Configuração

| Parâmetro | Valor |
|---|---|
| Algoritmo | Byte-Level BPE |
| Tamanho do vocabulário | 16.000 |
| Frequência mínima | 2 |
| Token especial | `<\|endoftext\|>` |
| ID do token especial | 0 |
| Adição de espaço inicial | False |

### Comparação entre tokenizadores

O tokenizador desenvolvido foi comparado com o tokenizador de referência da UFCG e com o tokenizador original do GPT-2, disponibilizado pela biblioteca `tiktoken`.

| Palavra | Próprio | UFCG | GPT-2 |
|---|---:|---:|---:|
| ação | 1 | 1 | 3 |
| informação | 1 | 1 | 4 |
| não | 1 | 1 | 2 |
| coração | 1 | 1 | 4 |
| dá-lo | 3 | 3 | 4 |
| fazê-lo | 4 | 4 | 5 |
| analisá-lo | 4 | 4 | 5 |
| estudássemos | 3 | 3 | 5 |
| cantaríamos | 3 | 3 | 5 |
| conjugações | 2 | 2 | 6 |
| hipersuperfícies | 4 | 4 | 6 |
| **Total** | **27** | **27** | **49** |

Os resultados exemplificam a capacidade do tokenizador próprio de representar palavras em português utilizando menos tokens que o tokenizador original do GPT-2.

O mesmo tokenizador foi utilizado nos dois modelos, garantindo condições comparáveis entre os experimentos.

---

## Arquitetura dos modelos

Os modelos utilizam uma arquitetura Transformer decoder-only, baseada na implementação de GPT-2 apresentada por Sebastian Raschka.

### Configuração arquitetural

| Parâmetro | Valor |
|---|---:|
| Tamanho do vocabulário | 16.000 |
| Comprimento do contexto | 256 |
| Dimensão dos embeddings | 256 |
| Número de cabeças de atenção | 4 |
| Número de blocos Transformer | 4 |
| Dimensão intermediária da Feed Forward | 1.024 |
| Dropout | 0,1 |
| QKV Bias | False |

A configuração utilizada é representada pelo seguinte dicionário:

```python
GPT_CONFIG = {
    "vocab_size": 16000,
    "context_length": 256,
    "emb_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False
}
```

### Componentes da arquitetura

- Embeddings de tokens.
- Embeddings posicionais.
- Atenção causal multi-head.
- Redes Feed Forward com ativação GELU.
- Conexões residuais.
- Camadas de normalização.
- Dropout.
- Camada linear de saída.

---

## Modificação arquitetural

A modificação investigada consiste na substituição de todas as camadas LayerNorm pela RMSNorm, proposta por Zhang e Sennrich (2019).

A LayerNorm utiliza a média e a variância das ativações para realizar a normalização, enquanto a RMSNorm utiliza a raiz da média dos quadrados das ativações, sem realizar a centralização pela média.

### LayerNorm vs. RMSNorm

| Característica | LayerNorm | RMSNorm |
|---|:---:|:---:|
| Centralização pela média | Sim | Não |
| Cálculo da variância | Sim | Não |
| Cálculo da média dos quadrados | Não diretamente | Sim |
| Parâmetro de escala | Sim | Sim |
| Parâmetro de deslocamento | Sim | Não |
| Parâmetros por camada | 512 | 256 |

### Implementação da RMSNorm

```python
class RMSNorm(nn.Module):

    def __init__(self, emb_dim):
        super().__init__()

        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):

        dtype_original = x.dtype
        x_fp32 = x.float()

        media_quadrados = x_fp32.pow(2).mean(
            dim=-1,
            keepdim=True
        )

        x_normalizado = x_fp32 * torch.rsqrt(
            media_quadrados + self.eps
        )

        return (self.scale * x_normalizado).to(
            dtype_original
        )
```

Foram substituídas nove camadas de normalização:

- Quatro camadas anteriores aos mecanismos de atenção.
- Quatro camadas anteriores às redes Feed Forward.
- Uma camada de normalização final.

### Comparação de parâmetros

| Métrica | Vanilla | RMSNorm |
|---|---:|---:|
| Camadas de normalização | 9 | 9 |
| Parâmetros por normalização | 512 | 256 |
| Total de parâmetros de normalização | 4.608 | 2.304 |
| Parâmetros totais | 11.414.016 | 11.411.712 |

A substituição resultou na eliminação de **2.304 parâmetros**, representando:

- Redução de 50% nos parâmetros das camadas de normalização.
- Redução de aproximadamente 0,0202% nos parâmetros totais.

### Hipótese

A utilização da RMSNorm pode proporcionar maior eficiência computacional sem comprometer significativamente a qualidade do modelo.

---

## Configuração do treinamento

Os experimentos foram realizados no Kaggle, utilizando aceleração por GPU e precisão mista.

| Hiperparâmetro | Valor |
|---|---|
| Semente aleatória | 123 |
| Épocas | 1 |
| Batch size | 128 |
| Context length | 256 |
| Stride | 256 |
| Otimizador | AdamW |
| Weight decay | 0,1 |
| Learning rate inicial | 0,00003 |
| Learning rate máximo | 0,001 |
| Learning rate mínimo | 0,000001 |
| Warmup | 5% |
| Passos de warmup | 41 |
| Learning rate schedule | Linear Warmup + Cosine Decay |
| Gradient clipping | 1,0 |
| Precisão mista | FP16 |
| GradScaler | Habilitado |
| Passos de treinamento | 837 |
| Tokens processados | 27.426.816 |
| Frequência de avaliação | 83 passos |
| Lotes por avaliação periódica | 5 |
| Frequência de checkpoint | 200 passos |

O weight decay foi aplicado exclusivamente aos parâmetros matriciais, enquanto o gradient clipping foi utilizado após o período de warmup.

Os dois experimentos utilizaram o mesmo orçamento de tokens, configuração de treinamento e semente aleatória.

---

## Resultados experimentais

### Qualidade dos modelos

| Métrica | Vanilla | RMSNorm | Variação |
|---|---:|---:|---:|
| Training Loss | 5,0308 | 5,0564 | +0,51% |
| Validation Loss | 5,1645 | 5,1705 | +0,12% |
| Training Perplexity | 153,0554 | 157,0242 | +2,59% |
| Validation Perplexity | 174,9500 | 176,0028 | +0,60% |
| BPB de validação | 1,4681 | 1,4694 | +0,09% |

Os valores de Loss e Perplexity correspondem à última avaliação periódica registrada durante o treinamento.

O BPB foi calculado utilizando as janelas completas do conjunto de validação.

Os resultados indicam desempenhos semelhantes entre os modelos, com uma pequena vantagem do Vanilla nas métricas de qualidade.

### Eficiência computacional

| Métrica | Vanilla | RMSNorm | Variação |
|---|---:|---:|---:|
| Parâmetros totais | 11.414.016 | 11.411.712 | -0,0202% |
| Throughput médio (tokens/s) | 85.104,91 | 88.734,45 | +4,26% |
| Pico de memória (MB) | 9.620 | 9.375 | -2,55% |
| Tempo registrado de treinamento (s) | 340 | 328 | -3,53% |

O modelo RMSNorm apresentou maior throughput, menor consumo de memória e menor tempo registrado de treinamento.

### Principais resultados

| Indicador | Resultado da RMSNorm |
|---|---:|
| Aumento de throughput | 4,26% |
| Redução do pico de memória | 2,55% |
| Redução do tempo registrado | 3,53% |
| Parâmetros eliminados | 2.304 |
| Aumento do BPB | 0,09% |

### Avaliação final

| Modelo | BPB de validação |
|---|---|
| Vanilla | 1,4681 | 
| RMSNorm | 1,4694 |

O script `evaluate.py` permite realizar a avaliação final quando o conjunto de teste for disponibilizado, sem necessidade de retreinamento.

---

## Estrutura do projeto

A organização prevista para os arquivos do projeto é:

```text
gpt2-atividade-llm/
│
├── README.md
├── config.json
├── evaluate.py
├── hashes_checkpoints.csv
│
├── notebooks/
│   └── atividade1-llm.ipynb
│
├── meu_tokenizador/
│   └── tokenizer.json
│
├── checkpoints/
│   ├── vanilla_otimizado_final.pt
│   ├── vanilla_otimizado_ultimo.pt
│   ├── rmsnorm_otimizado_final.pt
│   └── rmsnorm_otimizado_ultimo.pt
│
├── dados/
│   └── val.txt
│
├── logs/
│   ├── vanilla_otimizado.csv
│   └── rmsnorm_otimizado.csv
│
└── resultados/
    ├── vanilla_otimizado_bpb.txt
    ├── rmsnorm_otimizado_bpb.txt
    ├── comparacao_curvas_aprendizado.png
    ├── comparacao_eficiencia_computacional.png
    └── comparacao_geracoes.csv
```

### Descrição dos arquivos

| Arquivo | Descrição |
|---|---|
| `evaluate.py` | Script independente de avaliação e geração |
| `config.json` | Configurações dos experimentos |
| `tokenizer.json` | Tokenizador próprio treinado |
| `*_final.pt` | Pesos finais dos modelos |
| `*_ultimo.pt` | Últimos checkpoints de treinamento |
| `*.csv` | Logs e resultados experimentais |
| `hashes_checkpoints.csv` | Hashes SHA-256 dos modelos |
| `atividade1-llm.ipynb` | Notebook de desenvolvimento e treinamento |

Os arquivos de maior tamanho, incluindo os checkpoints, são disponibilizados por meio dos Datasets do Kaggle.

---

## Tecnologias utilizadas

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Hugging Face Tokenizers
- Tiktoken
- LLMs from Scratch
- Gdown
- Jupyter Notebook
- Kaggle

---

## Execução no Kaggle

O projeto pode ser executado diretamente no Kaggle a partir do repositório do GitHub, sem necessidade de instalar bibliotecas no computador ou realizar um novo treinamento dos modelos.

Os checkpoints dos modelos, o tokenizador e o conjunto de validação devem estar disponíveis no repositório.

### 1. Preparação do ambiente

1. Acesse o [Kaggle](https://www.kaggle.com/).
2. Crie um novo notebook vazio.
3. Habilite o acesso à internet nas configurações do notebook.
4. Habilite a GPU na opção Accelerator, caso disponível.

Não é necessário executar o notebook de treinamento para realizar a avaliação ou a geração de texto.

### 2. Clonagem do repositório

Execute a seguinte célula no notebook:

```python
!git clone https://github.com/nicolemaracaja/GPT2-Atividade-LLM.git /kaggle/working/projeto_gpt2
```

Em seguida, acesse a pasta do projeto:

```python
%cd /kaggle/working/projeto_gpt2
```

Verifique os arquivos disponíveis:

```python
!ls -lh
!ls -lh checkpoints/
!ls -lh dados/
!ls -lh meu_tokenizador/
```

A estrutura mínima necessária para a avaliação é:

```text
projeto_gpt2/
├── evaluate.py
├── meu_tokenizador/
│   └── tokenizer.json
├── checkpoints/
│   ├── vanilla_otimizado_final.pt
│   └── rmsnorm_otimizado_final.pt
└── dados/
    └── val.txt
```

Caso o repositório seja privado, será necessário possuir permissão de acesso e configurar a autenticação.

### 3. Dependências

O ambiente do Kaggle disponibiliza bibliotecas como PyTorch e NumPy previamente instaladas.

O script `evaluate.py` possui um mecanismo de instalação automática das dependências ausentes.

Caso seja necessário instalar manualmente as demais dependências, execute:

```python
!pip install tokenizers
!pip install --no-deps llms-from-scratch
```

O avaliador seleciona automaticamente o dispositivo de execução:

- GPU CUDA, quando disponível.
- CPU, caso contrário.

### 4. Avaliação no conjunto de validação

O script `evaluate.py` permite avaliar os modelos previamente treinados utilizando a métrica Bits per Byte (BPB).

Execute os comandos a partir da pasta raiz do repositório clonado.

#### Modelo Vanilla

```python
!python evaluate.py \
    --modelo vanilla \
    --texto dados/val.txt \
    --tokenizer meu_tokenizador/tokenizer.json \
    --checkpoint checkpoints/vanilla_otimizado_final.pt \
    --batch-size 32
```

#### Modelo RMSNorm

```python
!python evaluate.py \
    --modelo rmsnorm \
    --texto dados/val.txt \
    --tokenizer meu_tokenizador/tokenizer.json \
    --checkpoint checkpoints/rmsnorm_otimizado_final.pt \
    --batch-size 32
```

### Resultados esperados

| Modelo | Tokens avaliados | BPB |
|---|---:|---:|
| Vanilla | 1.576.192 | 1,4681 |
| RMSNorm | 1.576.192 | 1,4694 |

Os valores correspondem aos resultados obtidos experimentalmente no conjunto de validação.

Pequenas diferenças numéricas podem ocorrer de acordo com o dispositivo e as versões das bibliotecas utilizadas.

### 5. Avaliação em um novo conjunto de teste

O avaliador permite utilizar novos conjuntos de dados por meio do argumento `--texto`.

Quando o conjunto de teste for disponibilizado, basta adicionar o arquivo `test.txt` ao ambiente do Kaggle e informar seu caminho.

Para localizar o arquivo, utilize:

```python
!find /kaggle/input /kaggle/working -name "test.txt"
```

#### Modelo Vanilla

```python
!python evaluate.py \
    --modelo vanilla \
    --texto /caminho/para/test.txt \
    --tokenizer meu_tokenizador/tokenizer.json \
    --checkpoint checkpoints/vanilla_otimizado_final.pt \
    --batch-size 32
```

#### Modelo RMSNorm

```python
!python evaluate.py \
    --modelo rmsnorm \
    --texto /caminho/para/test.txt \
    --tokenizer meu_tokenizador/tokenizer.json \
    --checkpoint checkpoints/rmsnorm_otimizado_final.pt \
    --batch-size 32
```

Substitua `/caminho/para/test.txt` pelo caminho real do arquivo disponibilizado.

Os dois modelos devem ser avaliados utilizando o mesmo conjunto de teste, garantindo condições comparáveis.

### 6. Formato do arquivo de teste

O arquivo deve estar no formato de texto simples (`.txt`), utilizando codificação UTF-8.

Para conjuntos compostos por múltiplos documentos, recomenda-se utilizar o mesmo separador do corpus original:

```text
Primeiro documento.

<|endoftext|>

Segundo documento.

<|endoftext|>

Terceiro documento.
```

O script realiza automaticamente:

1. Carregamento do tokenizador.
2. Instanciação da arquitetura selecionada.
3. Carregamento dos pesos treinados.
4. Leitura e tokenização do conjunto de teste.
5. Construção das janelas de contexto.
6. Inferência sobre os dados.
7. Cálculo do Bits per Byte (BPB).

A avaliação utiliza janelas completas de 256 tokens, com os respectivos alvos deslocados em uma posição. Tokens restantes que não formam uma janela completa são descartados.

O arquivo precisa conter tokens suficientes para formar pelo menos uma janela completa e seus respectivos alvos.

> **Importante:** nenhum parâmetro dos modelos é atualizado durante a avaliação. Não é necessário retreinar os modelos quando um novo conjunto de teste for disponibilizado.

### 7. Exemplo de saída

```text
Modelo: vanilla
Dispositivo: cuda
Arquivo: dados/val.txt
Tokens avaliados: 1576192
BPB: 1.4681
```

O BPB representa a quantidade média de bits necessários para representar cada byte do texto avaliado.

Quanto menor o BPB, melhor o desempenho do modelo nessa métrica.

### 8. Redução do consumo de memória

Caso o ambiente apresente limitações de memória, é possível reduzir o tamanho do lote utilizando o argumento `--batch-size`.

```python
!python evaluate.py \
    --modelo vanilla \
    --texto dados/val.txt \
    --tokenizer meu_tokenizador/tokenizer.json \
    --checkpoint checkpoints/vanilla_otimizado_final.pt \
    --batch-size 8
```

A redução do tamanho do lote não altera os pesos treinados nem as janelas avaliadas, embora possa influenciar o tempo de execução.

---

## Geração de texto

O script `evaluate.py` também permite gerar textos utilizando os modelos previamente treinados.

A geração pode ser realizada no mesmo notebook do Kaggle utilizado para a avaliação, após a clonagem do repositório.

As seguintes estratégias de decodificação estão disponíveis:

| Estratégia | Descrição |
|---|---|
| Temperature | Controla a distribuição de probabilidades dos tokens |
| Top-k | Restringe a seleção aos k tokens com maior pontuação |
| Top-p | Restringe a seleção com base na probabilidade acumulada |

### Geração com o modelo Vanilla

```python
!python evaluate.py \
    --modo generate \
    --modelo vanilla \
    --tokenizer meu_tokenizador/tokenizer.json \
    --checkpoint checkpoints/vanilla_otimizado_final.pt \
    --prompt "Este trabalho tem como objetivo" \
    --temperature 1.0 \
    --top-k 50 \
    --max-tokens 100 \
    --seed 123
```

### Geração com o modelo RMSNorm

```python
!python evaluate.py \
    --modo generate \
    --modelo rmsnorm \
    --tokenizer meu_tokenizador/tokenizer.json \
    --checkpoint checkpoints/rmsnorm_otimizado_final.pt \
    --prompt "Este trabalho tem como objetivo" \
    --temperature 1.0 \
    --top-k 50 \
    --max-tokens 100 \
    --seed 123
```

### Exemplos de estratégias de decodificação

#### Temperature

A temperatura controla a concentração da distribuição de probabilidades.

Valores menores favorecem tokens mais prováveis, enquanto valores maiores aumentam a diversidade da geração.

```python
!python evaluate.py \
    --modo generate \
    --modelo vanilla \
    --tokenizer meu_tokenizador/tokenizer.json \
    --checkpoint checkpoints/vanilla_otimizado_final.pt \
    --prompt "Nos últimos anos," \
    --temperature 0.5
```

#### Top-k

Restringe a seleção aos k tokens com maior pontuação.

```python
!python evaluate.py \
    --modo generate \
    --modelo vanilla \
    --tokenizer meu_tokenizador/tokenizer.json \
    --checkpoint checkpoints/vanilla_otimizado_final.pt \
    --prompt "Nos últimos anos," \
    --top-k 50
```

#### Top-p

Seleciona dinamicamente um conjunto de tokens candidatos com base na probabilidade acumulada.

```python
!python evaluate.py \
    --modo generate \
    --modelo vanilla \
    --tokenizer meu_tokenizador/tokenizer.json \
    --checkpoint checkpoints/vanilla_otimizado_final.pt \
    --prompt "Nos últimos anos," \
    --top-p 0.9
```

#### Combinação de estratégias

As estratégias também podem ser utilizadas em conjunto.

```python
!python evaluate.py \
    --modo generate \
    --modelo rmsnorm \
    --tokenizer meu_tokenizador/tokenizer.json \
    --checkpoint checkpoints/rmsnorm_otimizado_final.pt \
    --prompt "No contexto brasileiro," \
    --temperature 0.8 \
    --top-k 50 \
    --top-p 0.9 \
    --max-tokens 100
```

### Prompts utilizados nos experimentos

Para a comparação qualitativa entre os modelos, foram utilizados três prompts fixos:

```text
Nos últimos anos,
```

```text
Este trabalho tem como objetivo
```

```text
No contexto brasileiro,
```

A comparação entre Vanilla e RMSNorm utilizou:

| Parâmetro | Valor |
|---|---:|
| Temperature | 1.0 |
| Top-k | 50 |
| Top-p | 1.0 |
| Máximo de novos tokens | 100 |
| Seed | 123 |

Os modelos demonstraram capacidade de reproduzir características do discurso acadêmico, como vocabulário formal, conectivos e estruturas introdutórias.

Entretanto, ainda apresentaram limitações relacionadas à coerência, repetição e formação de palavras.

---

## Argumentos do avaliador

O script `evaluate.py` disponibiliza uma interface de linha de comando que permite configurar a avaliação e a geração de texto.

| Argumento | Descrição | Valor padrão |
|---|---|---|
| `--modelo` | Seleciona `vanilla` ou `rmsnorm` | Informar o modelo |
| `--modo` | Avaliação (`bpb`) ou geração (`generate`) | `bpb` |
| `--texto` | Caminho do arquivo de avaliação | Corpus de validação |
| `--tokenizer` | Caminho do tokenizador | Localização automática |
| `--checkpoint` | Caminho dos pesos treinados | Localização automática |
| `--batch-size` | Tamanho do lote de avaliação | 128 |
| `--prompt` | Texto inicial para geração | Obrigatório na geração |
| `--temperature` | Temperatura da distribuição | 1.0 |
| `--top-k` | Número de tokens candidatos | Desativado |
| `--top-p` | Limite de probabilidade acumulada | 1.0 |
| `--max-tokens` | Número máximo de novos tokens | 100 |
| `--seed` | Semente aleatória da geração | 123 |

### Consultar os argumentos disponíveis

Execute uma célula no notebook do Kaggle:

```python
!python evaluate.py --help
```

### Caminhos dos arquivos

Embora o avaliador possua mecanismos de localização automática dos arquivos, recomenda-se informar explicitamente os caminhos do tokenizador, do checkpoint e do conjunto de avaliação.

Dessa forma, garante-se que os arquivos utilizados correspondam aos artefatos do repositório clonado.

---

## Reprodução do treinamento

O notebook de desenvolvimento contém todas as etapas de preparação do corpus, tokenização, construção dos modelos, treinamento e análise experimental.

O notebook está disponível no repositório:

```text
notebooks/atividade1-llm.ipynb
```

Para reproduzir os experimentos de treinamento, utilize o ambiente do Kaggle com aceleração por GPU.

### Controle de execução

Para evitar treinamentos desnecessários, foram definidos os seguintes controles:

```python
TREINAR_TOKENIZADOR = False
TREINAR_PRE_TOKENIZACAO = False
TREINAR_VANILLA = False
TREINAR_RMSNORM = False
```

Com os controles desativados, o notebook utiliza os artefatos previamente disponibilizados, desde que estejam presentes nos caminhos configurados.

### Datasets auxiliares

Os Datasets abaixo armazenam os artefatos utilizados durante o desenvolvimento e o treinamento dos modelos.

| Dataset | Finalidade |
|---|---|
| [GPT2 Checkpoint](https://www.kaggle.com/datasets/nicolebritomaracaj/gpt2-checkpoint) | Checkpoints Vanilla, tokenizador e dados pré-tokenizados |
| [GPT2 RMSNorm Checkpoints](https://www.kaggle.com/datasets/nicolebritomaracaj/gpt2-rmsnorm-checkpoints) | Checkpoints e resultados RMSNorm |

Esses Datasets são utilizados pelo notebook de desenvolvimento e não são necessários para a execução independente do avaliador, desde que os arquivos necessários estejam disponíveis no repositório clonado.

### Novo treinamento

Para realizar um novo treinamento, habilite os controles correspondentes e execute as células do notebook na ordem apresentada.

Para treinar o modelo Vanilla:

```python
TREINAR_VANILLA = True
```

Para treinar o modelo RMSNorm:

```python
TREINAR_RMSNORM = True
```

As configurações dos experimentos originais estão registradas no arquivo `config.json`.

> **Atenção:** novos experimentos devem utilizar nomes ou diretórios diferentes para evitar a sobrescrita dos checkpoints e logs oficiais.

A retomada integral do treinamento a partir de checkpoints requer validação adicional.

A avaliação e a geração de texto não exigem a execução dessas etapas de treinamento.

---

## Integridade dos checkpoints

Para garantir a identificação e verificar a integridade dos pesos finais, foram calculados hashes SHA-256.

### Vanilla

Arquivo:

```text
vanilla_otimizado_final.pt
```

SHA-256:

```text
2965c5531c511751e425fe046e539485a3750cc93b043a2081e9cb0d824f17e6
```

### RMSNorm

Arquivo:

```text
rmsnorm_otimizado_final.pt
```

SHA-256:

```text
84728b8eaf9db06bd5d6240cd2ca6cb6df30757708ded02d9ddeaee924944095
```

Os hashes também estão registrados no arquivo `hashes_checkpoints.csv`.

### Verificação no Linux

```bash
sha256sum checkpoints/vanilla_otimizado_final.pt
sha256sum checkpoints/rmsnorm_otimizado_final.pt
```

### Verificação no Windows

```powershell
Get-FileHash checkpoints/vanilla_otimizado_final.pt -Algorithm SHA256
Get-FileHash checkpoints/rmsnorm_otimizado_final.pt -Algorithm SHA256
```

Os valores obtidos devem corresponder aos hashes apresentados anteriormente.

---

## Reprodutibilidade e limitações

Para garantir condições comparáveis entre os experimentos, foram mantidos:

- O mesmo corpus de treinamento e validação.
- O mesmo tokenizador.
- A mesma semente aleatória.
- O mesmo orçamento de tokens.
- A mesma quantidade de passos.
- A mesma configuração arquitetural, exceto pela normalização.
- A mesma estratégia de aprendizado.
- A mesma configuração de geração na comparação qualitativa.

Os resultados correspondem a uma execução de treinamento para cada arquitetura. Portanto, não representam uma análise estatística baseada em múltiplas sementes aleatórias.

Diferenças de hardware, versões das bibliotecas e condições de execução podem influenciar as métricas computacionais e produzir pequenas diferenças numéricas.

Os modelos possuem aproximadamente 11,4 milhões de parâmetros e foram treinados durante uma época. Dessa forma, sua capacidade de geração é limitada quando comparada a modelos de linguagem de maior escala.

---

## Conclusão

A substituição da LayerNorm pela RMSNorm apresentou resultados favoráveis em relação à eficiência computacional nas condições experimentais investigadas.

O modelo RMSNorm apresentou:

- Aumento de aproximadamente **4,26% no throughput médio**.
- Redução de aproximadamente **2,55% no pico de memória**.
- Redução de aproximadamente **3,53% no tempo registrado de treinamento**.
- Eliminação de **2.304 parâmetros**.

Em relação à qualidade, foram observadas pequenas diferenças entre os modelos, com o BPB de validação apresentando uma variação de aproximadamente 0,09%.

Os resultados fornecem evidências preliminares de que a RMSNorm pode representar uma alternativa à LayerNorm em modelos Transformer de pequena escala, proporcionando ganhos computacionais com pequena variação nas métricas de qualidade.

---

## Referências

- RASCHKA, Sebastian. **Build a Large Language Model (From Scratch)**. Manning Publications, 2024.

- RASCHKA, Sebastian. **LLMs-from-scratch**. Disponível em: [GitHub](https://github.com/rasbt/LLMs-from-scratch).

- ZHANG, Biao; SENNRICH, Rico. **Root Mean Square Layer Normalization**. Advances in Neural Information Processing Systems, 2019. Disponível em: [arXiv:1910.07467](https://arxiv.org/abs/1910.07467).

- VASWANI, Ashish et al. **Attention Is All You Need**. Advances in Neural Information Processing Systems, 2017. Disponível em: [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).

- RADFORD, Alec et al. **Language Models are Unsupervised Multitask Learners**. OpenAI, 2019.

- HUGGING FACE. [Tokenizers Documentation](https://huggingface.co/docs/tokenizers/).

- PYTORCH. [PyTorch Documentation](https://pytorch.org/docs/stable/).

---

## Autoria

**Nicole Brito Maracajá**

Universidade Federal de Campina Grande — UFCG

Projeto acadêmico desenvolvido como parte das atividades de estudo e implementação de modelos de linguagem de grande escala.