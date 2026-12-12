# Projeto GPT-2 em português — Trilha da Graduação

## 1. Sobre o projeto

Este projeto apresenta o treinamento de um modelo de linguagem baseado na arquitetura GPT-2, utilizando um corpus em português composto por introduções de trabalhos acadêmicos da Universidade Federal de Campina Grande (UFCG). O projeto foi desenvolvido com base no livro Build a Large Language Model (From Scratch), de Sebastian Raschka, e nas implementações disponibilizadas em seu repositório oficial.

O principal objetivo é investigar os impactos da substituição da Layer Normalization (LayerNorm) pela Root Mean Square Layer Normalization (RMSNorm), considerando a qualidade do modelo e sua eficiência computacional.

Dois modelos foram treinados e comparados:

- GPT-2 Vanilla: arquitetura original com LayerNorm.
- GPT-2 RMSNorm: arquitetura modificada com RMSNorm.

Ambos foram treinados do zero, utilizando o mesmo tokenizador, orçamento de tokens, configuração arquitetural, semente aleatória e estratégia de treinamento.

## 2. Funcionalidades

- Treinamento de um tokenizador Byte-Level BPE em português.
- Comparação entre o tokenizador próprio, o tokenizador de referência da UFCG e o tokenizador original do GPT-2.
- Treinamento de um modelo Transformer decoder-only.
- Implementação da RMSNorm.
- Comparação experimental entre LayerNorm e RMSNorm.
- Treinamento com precisão mista.
- Armazenamento de checkpoints e logs.
- Avaliação utilizando Loss, Perplexity e Bits per Byte (BPB).
- Análise de throughput, consumo de memória e tempo de treinamento.
- Geração de texto com Temperature, Top-k e Top-p.
- Avaliação independente de novos conjuntos de teste.
- Execução no Kaggle ou em ambiente local.

3. Conjunto de dados

O corpus utilizado é composto por introduções de trabalhos acadêmicos da UFCG, escritos em português.

O conjunto de dados foi dividido em três subconjuntos:

Subconjunto

Finalidade

Treinamento

Aprendizado dos parâmetros dos modelos e treinamento do tokenizador

Validação

Acompanhamento do desempenho durante o treinamento

Teste

Avaliação final da capacidade de generalização

O conjunto de teste é disponibilizado posteriormente pelo professor e não é utilizado durante o treinamento ou ajuste dos modelos.

Após a pré-tokenização, foram obtidas as seguintes quantidades de tokens:

Subconjunto

Quantidade de tokens

Treinamento

27.454.726

Validação

1.576.385

4. Tokenização

Foi desenvolvido um tokenizador próprio utilizando o algoritmo Byte-Level Byte Pair Encoding (BPE), treinado exclusivamente sobre o conjunto de treinamento.

Configuração do tokenizador

Parâmetro

Valor

Algoritmo

Byte-Level BPE

Tamanho do vocabulário

16.000

Frequência mínima

2

Token especial

<|endoftext|>

ID do token especial

0

Adição de espaço inicial

Não

O tokenizador foi comparado com o tokenizador de referência da UFCG e com o tokenizador original do GPT-2, disponibilizado pela biblioteca tiktoken.

Exemplos de segmentação

Palavra

Tokenizador próprio

UFCG

GPT-2

ação

1

1

3

informação

1

1

4

não

1

1

2

coração

1

1

4

dá-lo

3

3

4

estudássemos

3

3

5

cantaríamos

3

3

5

conjugações

2

2

6

Os resultados exemplificam a capacidade do tokenizador próprio de representar palavras em português utilizando menos tokens que o tokenizador original do GPT-2.

O mesmo tokenizador foi utilizado nos dois experimentos, garantindo que a comparação não fosse influenciada por diferenças na tokenização.

5. Arquitetura dos modelos

Os modelos utilizam uma arquitetura Transformer decoder-only, baseada no GPT-2 apresentado por Sebastian Raschka.

Configuração arquitetural

Parâmetro

Valor

Tamanho do vocabulário

16.000

Comprimento do contexto

256

Dimensão dos embeddings

256

Número de cabeças de atenção

4

Número de blocos Transformer

4

Dimensão intermediária da Feed Forward

1.024

Dropout

0,1

QKV Bias

False

A arquitetura é composta por embeddings de tokens e posições, mecanismos de atenção causal multi-head, redes Feed Forward, conexões residuais, camadas de normalização e uma camada linear de saída.

6. Modificação arquitetural: RMSNorm

A modificação investigada consiste na substituição de todas as camadas LayerNorm pela RMSNorm, proposta por Zhang e Sennrich (2019).

Enquanto a LayerNorm utiliza a média e a variância das ativações para realizar a normalização, a RMSNorm utiliza a raiz da média dos quadrados das ativações, sem realizar a centralização pela média.

Comparação entre as normalizações

Característica

LayerNorm

RMSNorm

Centralização pela média

Sim

Não

Cálculo da variância

Sim

Não

Cálculo da média dos quadrados

Não diretamente

Sim

Parâmetro de escala

Sim

Sim

Parâmetro de deslocamento

Sim

Não

Parâmetros por camada

512

256

Foram substituídas nove camadas de normalização:

Quatro camadas anteriores aos mecanismos de atenção.

Quatro camadas anteriores às redes Feed Forward.

Uma camada de normalização final.

Quantidade de parâmetros

Métrica

Vanilla

RMSNorm

Camadas de normalização

9

9

Parâmetros de normalização

4.608

2.304

Parâmetros totais

11.414.016

11.411.712

A substituição resultou na eliminação de 2.304 parâmetros, representando uma redução de 50% nos parâmetros das camadas de normalização e aproximadamente 0,0202% nos parâmetros totais do modelo.

A hipótese investigada é que a RMSNorm pode proporcionar maior eficiência computacional sem comprometer significativamente a qualidade do modelo.

7. Configuração do treinamento

Os experimentos foram realizados no Kaggle, utilizando aceleração por GPU.

Hiperparâmetro

Valor

Semente aleatória

123

Épocas

1

Batch size

128

Comprimento do contexto

256

Stride

256

Otimizador

AdamW

Weight decay

0,1

Learning rate inicial

0,00003

Learning rate máximo

0,001

Learning rate mínimo

0,000001

Warmup

5%

Passos de warmup

41

Learning rate schedule

Linear Warmup + Cosine Decay

Gradient clipping

1,0

Precisão mista

FP16

GradScaler

Habilitado

Passos de treinamento

837

Tokens processados

27.426.816

Frequência de avaliação

83 passos

Lotes por avaliação periódica

5

Frequência de checkpoint

200 passos

O weight decay foi aplicado aos parâmetros matriciais, enquanto o gradient clipping foi utilizado após o período de warmup.

Os dois modelos foram submetidos ao mesmo orçamento de tokens e às mesmas configurações de treinamento, permitindo investigar os efeitos da substituição da camada de normalização.

8. Resultados experimentais

8.1. Qualidade dos modelos

Métrica

Vanilla

RMSNorm

Variação

Training Loss

5,0308

5,0564

+0,51%

Validation Loss

5,1645

5,1705

+0,12%

Training Perplexity

153,0554

157,0242

+2,59%

Validation Perplexity

174,9500

176,0028

+0,60%

BPB — Validação

1,4681

1,4694

+0,09%

Os valores de Loss e Perplexity correspondem à última avaliação periódica registrada durante o treinamento. O BPB foi calculado sobre as janelas completas do conjunto de validação.

Os resultados indicam que os modelos apresentaram desempenhos semelhantes em termos de qualidade, com uma pequena vantagem para o modelo Vanilla.

8.2. Eficiência computacional

Métrica

Vanilla

RMSNorm

Variação

Parâmetros totais

11.414.016

11.411.712

−0,0202%

Throughput médio (tokens/s)

85.104,91

88.734,45

+4,26%

Pico de memória (MB)

9.620

9.375

−2,55%

Tempo registrado de treinamento (s)

340

328

−3,53%

O modelo RMSNorm apresentou maior throughput, menor consumo de memória e menor tempo registrado de treinamento.

Esses resultados fornecem evidências favoráveis à hipótese investigada, considerando as condições específicas dos experimentos realizados.

8.3. Avaliação final

Modelo

BPB — Validação

BPB — Teste

Vanilla

1,4681

Aguardando disponibilização

RMSNorm

1,4694

Aguardando disponibilização

O script evaluate.py permite realizar a avaliação final assim que o conjunto de teste for disponibilizado, sem necessidade de modificar ou retreinar os modelos.

9. Estrutura do projeto

A estrutura recomendada para organização dos arquivos é:

gpt2-ptbr-rmsnorm/
├── README.md
├── config.json
├── evaluate.py
├── hashes_checkpoints.csv
├── notebooks/
│   └── atividade1-llm.ipynb
├── meu_tokenizador/
│   └── tokenizer.json
├── checkpoints/
│   ├── vanilla_otimizado_final.pt
│   ├── vanilla_otimizado_ultimo.pt
│   ├── rmsnorm_otimizado_final.pt
│   └── rmsnorm_otimizado_ultimo.pt
├── dados/
│   └── val.txt
├── logs/
│   ├── vanilla_otimizado.csv
│   └── rmsnorm_otimizado.csv
└── resultados/
    ├── vanilla_otimizado_bpb.txt
    ├── rmsnorm_otimizado_bpb.txt
    ├── comparacao_curvas_aprendizado.png
    ├── comparacao_eficiencia_computacional.png
    └── comparacao_geracoes.csv

Os arquivos principais são:

Arquivo

Descrição

evaluate.py

Avaliação de BPB e geração de texto

config.json

Configurações dos experimentos

tokenizer.json

Tokenizador próprio treinado

*_final.pt

Pesos finais dos modelos

*_ultimo.pt

Checkpoints intermediários de treinamento

*.csv

Logs e resultados experimentais

hashes_checkpoints.csv

Identificação e verificação dos pesos finais

atividade1-llm.ipynb

Desenvolvimento, treinamento e análise experimental

Os pesos dos modelos e o tokenizador também são disponibilizados por meio dos Datasets do Kaggle.

10. Tecnologias e dependências

O projeto utiliza as seguintes tecnologias:

Python

PyTorch

NumPy

Pandas

Matplotlib

Hugging Face Tokenizers

Tiktoken

LLMs from Scratch

Gdown

Kaggle Notebooks

Para a execução independente do avaliador, são necessárias principalmente as bibliotecas torch, numpy, tokenizers e llms-from-scratch.

O script possui um mecanismo de instalação automática das dependências ausentes.

11. Execução no Kaggle

11.1. Preparação do ambiente

Crie um novo notebook no Kaggle.

Adicione o Dataset GPT2 Avaliação, identificado por nicolebritomaracaj/gpt2-avaliao.

Habilite a GPU, caso disponível.

Habilite o acesso à internet caso seja necessário instalar dependências.

O Dataset de avaliação contém o script, o tokenizador, os pesos finais dos dois modelos e o arquivo de validação.

gpt2-avaliao/
├── evaluate.py
├── checkpoints/
│   ├── vanilla_otimizado_final.pt
│   └── rmsnorm_otimizado_final.pt
├── meu_tokenizador/
│   └── tokenizer.json
└── dados/
    └── val.txt

Não é necessário executar o notebook de treinamento para utilizar os modelos.

11.2. Avaliação no conjunto de validação

Vanilla:

!python /kaggle/input/datasets/nicolebritomaracaj/gpt2-avaliao/evaluate.py \
    --modelo vanilla \
    --texto /kaggle/input/datasets/nicolebritomaracaj/gpt2-avaliao/dados/val.txt

RMSNorm:

!python /kaggle/input/datasets/nicolebritomaracaj/gpt2-avaliao/evaluate.py \
    --modelo rmsnorm \
    --texto /kaggle/input/datasets/nicolebritomaracaj/gpt2-avaliao/dados/val.txt

Resultados esperados:

Modelo

Tokens avaliados

BPB

Vanilla

1.576.192

1,4681

RMSNorm

1.576.192

1,4694

11.3. Avaliação em um novo conjunto de teste

O script permite avaliar novos conjuntos de dados utilizando o argumento --texto.

Adicione o conjunto de teste ao ambiente do Kaggle e informe o caminho correspondente ao arquivo.

Vanilla:

!python /kaggle/input/datasets/nicolebritomaracaj/gpt2-avaliao/evaluate.py \
    --modelo vanilla \
    --texto /caminho/para/test.txt

RMSNorm:

!python /kaggle/input/datasets/nicolebritomaracaj/gpt2-avaliao/evaluate.py \
    --modelo rmsnorm \
    --texto /caminho/para/test.txt

Substitua /caminho/para/test.txt pelo caminho real do conjunto de teste.

Para localizar um arquivo chamado test.txt no Kaggle, pode-se utilizar:

!find /kaggle/input -name "test.txt"

O avaliador realiza automaticamente:

Carregamento do tokenizador.

Instanciação da arquitetura correspondente.

Carregamento dos pesos treinados.

Leitura e tokenização do conjunto de teste.

Construção das janelas de contexto.

Inferência sobre os dados.

Cálculo do BPB.

O arquivo de entrada deve estar no formato de texto simples, com codificação UTF-8. Para múltiplos documentos, recomenda-se manter o separador <|endoftext|> em uma linha própria, conforme o corpus original.

A avaliação utiliza janelas completas de 256 tokens de entrada e seus respectivos alvos deslocados em uma posição. Tokens restantes que não formam uma janela completa são descartados.

Nenhuma etapa de treinamento é realizada durante a avaliação.

12. Execução local — VS Code ou terminal

Os modelos também podem ser executados localmente, sem depender do ambiente do Kaggle.

12.1. Preparação dos arquivos

Baixe o repositório e os arquivos do Dataset GPT2 Avaliação.

Certifique-se de que o script, o tokenizador e os checkpoints estejam organizados da seguinte maneira:

gpt2-ptbr-rmsnorm/
├── evaluate.py
├── meu_tokenizador/
│   └── tokenizer.json
├── checkpoints/
│   ├── vanilla_otimizado_final.pt
│   └── rmsnorm_otimizado_final.pt
└── dados/
    └── val.txt

Abra a pasta gpt2-ptbr-rmsnorm no VS Code e acesse o terminal integrado.

12.2. Criação do ambiente virtual

Linux ou macOS:

python3 -m venv .venv
source .venv/bin/activate

Windows — PowerShell:

python -m venv .venv
.\.venv\Scripts\Activate.ps1

12.3. Instalação das dependências

python -m pip install --upgrade pip

python -m pip install torch numpy tokenizers

python -m pip install --no-deps llms-from-scratch

Para executar também o notebook de desenvolvimento e treinamento, instale as dependências adicionais:

python -m pip install pandas matplotlib tiktoken gdown jupyter

O avaliador seleciona automaticamente a GPU CUDA, quando disponível. Caso contrário, utiliza a CPU.

A execução em CPU é suportada pelo código, mas pode apresentar um tempo de processamento maior.

12.4. Avaliação no conjunto de validação

Execute os comandos a partir da pasta raiz do projeto.

Vanilla:

python evaluate.py --modelo vanilla --texto dados/val.txt

RMSNorm:

python evaluate.py --modelo rmsnorm --texto dados/val.txt

12.5. Avaliação em um novo conjunto de teste

Disponibilize o arquivo test.txt na pasta dados.

Vanilla:

python evaluate.py --modelo vanilla --texto dados/test.txt

RMSNorm:

python evaluate.py --modelo rmsnorm --texto dados/test.txt

Também é possível informar um caminho absoluto para um arquivo localizado fora da pasta do projeto.

python evaluate.py --modelo vanilla --texto "/caminho/para/test.txt"

12.6. Redução do consumo de memória

Caso o computador não possua memória suficiente para processar o tamanho de lote padrão, utilize o argumento --batch-size.

python evaluate.py --modelo vanilla --texto dados/test.txt --batch-size 8

python evaluate.py --modelo rmsnorm --texto dados/test.txt --batch-size 8

A redução do tamanho do lote não modifica os pesos dos modelos nem o conjunto de janelas avaliadas. Pequenas diferenças numéricas podem ocorrer em função do dispositivo e da precisão das operações.

12.7. Formato da saída

O avaliador apresenta uma saída semelhante à seguinte:

Modelo: vanilla
Dispositivo: cpu
Arquivo: dados/val.txt
Tokens avaliados: 1576192
BPB: 1.4681

O dispositivo e os valores apresentados dependem do ambiente de execução, do modelo e do conjunto de dados utilizado.

13. Geração de texto

O script também permite gerar textos utilizando os modelos previamente treinados.

São disponibilizadas três estratégias de decodificação:

Temperature: controla a distribuição de probabilidades dos tokens.

Top-k: restringe a seleção aos k tokens com maior pontuação.

Top-p: restringe a seleção a um conjunto de tokens determinado pela probabilidade acumulada.

13.1. Geração no Kaggle

Vanilla:

!python /kaggle/input/datasets/nicolebritomaracaj/gpt2-avaliao/evaluate.py \
    --modo generate \
    --modelo vanilla \
    --prompt "Este trabalho tem como objetivo" \
    --temperature 1.0 \
    --top-k 50 \
    --max-tokens 100 \
    --seed 123

RMSNorm:

!python /kaggle/input/datasets/nicolebritomaracaj/gpt2-avaliao/evaluate.py \
    --modo generate \
    --modelo rmsnorm \
    --prompt "Este trabalho tem como objetivo" \
    --temperature 1.0 \
    --top-k 50 \
    --max-tokens 100 \
    --seed 123

13.2. Geração em ambiente local

Vanilla:

python evaluate.py --modo generate --modelo vanilla --prompt "Este trabalho tem como objetivo" --temperature 1.0 --top-k 50 --max-tokens 100 --seed 123

RMSNorm:

python evaluate.py --modo generate --modelo rmsnorm --prompt "Este trabalho tem como objetivo" --temperature 1.0 --top-k 50 --max-tokens 100 --seed 123

13.3. Exemplos de estratégias de decodificação

Temperature:

python evaluate.py --modo generate --modelo vanilla --prompt "Nos últimos anos," --temperature 0.5

Top-k:

python evaluate.py --modo generate --modelo vanilla --prompt "Nos últimos anos," --top-k 50

Top-p:

python evaluate.py --modo generate --modelo vanilla --prompt "Nos últimos anos," --top-p 0.9

As estratégias também podem ser combinadas.

python evaluate.py --modo generate --modelo rmsnorm --prompt "No contexto brasileiro," --temperature 0.8 --top-k 50 --top-p 0.9 --max-tokens 100

13.4. Prompts utilizados nos experimentos

Para a comparação qualitativa dos modelos, foram utilizados três prompts fixos:

Nos últimos anos,

Este trabalho tem como objetivo

No contexto brasileiro,

Os modelos demonstraram capacidade de reproduzir características do discurso acadêmico, como vocabulário formal, conectivos, estruturas introdutórias e referências à organização de trabalhos científicos.

Entretanto, ainda apresentaram limitações relacionadas à coerência, repetição e formação de palavras, considerando o tamanho dos modelos e o orçamento de treinamento utilizado.

14. Argumentos do avaliador

Argumento

Descrição

Valor padrão

--modelo

Modelo: vanilla ou rmsnorm

Obrigatório

--modo

Avaliação (bpb) ou geração (generate)

bpb

--texto

Caminho do arquivo de avaliação

Corpus de validação

--tokenizer

Caminho do tokenizador

Localização automática

--checkpoint

Caminho dos pesos treinados

Localização automática

--batch-size

Tamanho do lote de avaliação

128

--prompt

Texto inicial para geração

Obrigatório na geração

--temperature

Temperatura da distribuição

1.0

--top-k

Número de tokens candidatos

Desativado

--top-p

Limite de probabilidade acumulada

1.0

--max-tokens

Número máximo de novos tokens

100

--seed

Semente aleatória da geração

123

Para consultar os argumentos disponíveis:

python evaluate.py --help

Também é possível informar explicitamente os caminhos do tokenizador e do checkpoint.

python evaluate.py --modelo vanilla --texto dados/test.txt --tokenizer meu_tokenizador/tokenizer.json --checkpoint checkpoints/vanilla_otimizado_final.pt

15. Reprodução do treinamento

O notebook de desenvolvimento contém as etapas de preparação do corpus, treinamento do tokenizador, pré-tokenização, construção dos modelos, treinamento e análise experimental.

Para evitar treinamentos desnecessários, foram definidos controles de execução:

TREINAR_TOKENIZADOR = False
TREINAR_PRE_TOKENIZACAO = False
TREINAR_VANILLA = False
TREINAR_RMSNORM = False

Com esses controles desativados, o notebook utiliza os artefatos previamente disponibilizados, quando presentes nos caminhos configurados.

Para recuperar os resultados originais no Kaggle, utilize os seguintes Datasets:

Dataset

Finalidade

nicolebritomaracaj/gpt2-checkpoint

Checkpoints Vanilla, tokenizador e artefatos associados

nicolebritomaracaj/gpt2-rmsnorm-checkpoints

Checkpoints e resultados RMSNorm

nicolebritomaracaj/gpt2-avaliao

Avaliação independente e geração de texto

Caso seja necessário realizar um novo treinamento, habilite os controles correspondentes e execute as células do notebook na ordem apresentada.

Novos experimentos devem utilizar nomes ou diretórios diferentes, evitando a sobrescrita dos checkpoints e logs oficiais.

As configurações utilizadas nos experimentos originais estão registradas no arquivo config.json.

16. Checkpoints e integridade dos arquivos

Os checkpoints finais contêm os parâmetros treinados dos modelos e são utilizados pelo script de avaliação.

Para verificar a integridade dos arquivos, foram calculados hashes SHA-256.

Vanilla — vanilla_otimizado_final.pt:

2965c5531c511751e425fe046e539485a3750cc93b043a2081e9cb0d824f17e6

RMSNorm — rmsnorm_otimizado_final.pt:

84728b8eaf9db06bd5d6240cd2ca6cb6df30757708ded02d9ddeaee924944095

Os hashes também estão registrados no arquivo hashes_checkpoints.csv.

Para verificar os arquivos em Linux:

sha256sum checkpoints/vanilla_otimizado_final.pt
sha256sum checkpoints/rmsnorm_otimizado_final.pt

No Windows, utilizando PowerShell:

Get-FileHash checkpoints/vanilla_otimizado_final.pt -Algorithm SHA256
Get-FileHash checkpoints/rmsnorm_otimizado_final.pt -Algorithm SHA256

17. Reprodutibilidade e limitações

Para garantir condições comparáveis entre os experimentos, foram mantidos:

O mesmo corpus de treinamento e validação.

O mesmo tokenizador.

A mesma semente aleatória.

O mesmo orçamento de tokens.

A mesma quantidade de passos.

A mesma configuração de aprendizado.

A mesma configuração de geração na comparação qualitativa.

Os resultados correspondem a uma execução de treinamento para cada arquitetura. Portanto, não representam uma análise estatística baseada em múltiplas sementes aleatórias.

Diferenças de hardware, versões das bibliotecas e condições de execução podem influenciar métricas computacionais e produzir pequenas diferenças numéricas.

Os modelos possuem aproximadamente 11,4 milhões de parâmetros e foram treinados durante uma época. Dessa forma, sua capacidade de geração é limitada quando comparada a modelos de linguagem de maior escala.

18. Conclusão

A substituição da LayerNorm pela RMSNorm apresentou resultados favoráveis em relação à eficiência computacional nas condições experimentais investigadas.

O modelo RMSNorm apresentou:

Aumento de aproximadamente 4,26% no throughput médio.

Redução de aproximadamente 2,55% no pico de memória.

Redução de aproximadamente 3,53% no tempo registrado de treinamento.

Redução de 2.304 parâmetros.

Em relação à qualidade, foram observadas pequenas diferenças entre os modelos, com o BPB de validação apresentando uma variação de aproximadamente 0,09%.

Os resultados fornecem evidências preliminares de que a RMSNorm pode representar uma alternativa à LayerNorm em modelos Transformer de pequena escala, proporcionando ganhos computacionais com pequena variação nas métricas de qualidade.

19. Referências

RASCHKA, Sebastian. Build a Large Language Model (From Scratch). Manning Publications, 2024.

RASCHKA, Sebastian. LLMs-from-scratch. GitHub. https://github.com/rasbt/LLMs-from-scratch

ZHANG, Biao; SENNRICH, Rico. Root Mean Square Layer Normalization. Advances in Neural Information Processing Systems, 2019. https://arxiv.org/abs/1910.07467

VASWANI, Ashish et al. Attention Is All You Need. Advances in Neural Information Processing Systems, 2017. https://arxiv.org/abs/1706.03762

RADFORD, Alec et al. Language Models are Unsupervised Multitask Learners. OpenAI, 2019.

HUGGING FACE. Tokenizers Documentation. https://huggingface.co/docs/tokenizers/

PYTORCH. PyTorch Documentation. https://pytorch.org/docs/stable/

20. Autoria

Nicole Brito Maracajá

Projeto acadêmico desenvolvido na Universidade Federal de Campina Grande (UFCG).
