# Synthesis

[English](README.en.md) · [Resultados medidos](docs/results.md) · [Ficha dos dados](docs/data.md) · [Modelo e infraestrutura](docs/model.md) · [Professor](docs/teacher.md) · [LoRA](docs/lora.md)

**Com o mesmo orçamento de treino, coletar mais exemplos das categorias em que o modelo erra melhora a generalização?** Synthesis permite testar essa hipótese com um Transformer causal treinado do zero. A demonstração roda em CPU, em português, sem chaves, pesos pré-treinados ou rede após a instalação.

As três tarefas são somar inteiros, comparar números e inverter dígitos. Cada uma tem três faixas de dificuldade, três formatos usuais de pergunta e um formato reservado. A resposta tem verificação determinística.

## Primeiro experimento

Use Python 3.12 para reproduzir o ambiente de referência. A distribuição se chama `synthesis-research` e instala o comando `synthesis`.

```bash
git clone https://github.com/abimaeltech/synthesis.git
cd synthesis
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
synthesis demo --profile cpu --seed 42 --output runs/demo
```

Em Linux sem GPU, para instalar apenas a variante CPU do PyTorch, execute `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu` antes da instalação editável. Consulte a [matriz oficial do PyTorch](https://pytorch.org/get-started/previous-versions/) para a variante CUDA. Para conferir o ambiente, use `synthesis doctor`.

Trecho da saída em CPU ARM64, Python 3.12.13 e PyTorch 2.8.0, com uma semente e 108 perguntas no teste comum.

```json
{"seed": 42, "initial_macro": 0.0, "adaptive": {"test_macro": 0.1574074074074074, "tokens": 6144, "loss": 1.910971334460335}}
```

O modelo de 88.004 parâmetros acertou 17 comparações e nenhuma soma ou inversão. A perda caiu de 5,681 para 1,911 nats por token no teste. A inferência abaixo devolveu `{"answer": "15"}`, embora a resposta correta seja 19. A demonstração verifica o funcionamento do treinamento e mostra seus limites.

```bash
synthesis predict --run runs/demo --prompt "Quanto é 12 + 7?"
synthesis evaluate --run runs/demo --input runs/demo/test/novel.jsonl
```

Abra `runs/demo/report.md` para comparar o modelo inicial e o selecionado. Os detalhes estão em `results.json`. O manifesto registra ambiente, revisão, configuração e hashes. Os dados ficam em `warmup/`, `validation/`, `adaptive/round-*/` e `test/`. O checkpoint `best.pt` inclui vocabulário e configuração. Escolha uma pasta vazia para cada execução nova.

## Como funciona

```mermaid
flowchart TD
  G[Operação e operandos canônicos] --> S{Partição por hash}
  S -->|treino| F[Gerar, verificar e deduplicar]
  F --> W[Aquecimento compartilhado]
  W --> U[Uniforme]
  W --> A[Adaptativa]
  S -->|validação| V[Erros por tarefa e dificuldade]
  U --> V
  A --> V
  V --> P[Alocar coleta e selecionar checkpoints]
  P -->|próxima rodada| R[Novos grupos de treino e exemplos anteriores]
  R --> U
  R --> A
  P -->|fim| C[Congelar modelos]
  S -->|teste reservado| T[Formatos usuais e inéditos]
  T --> E[Avaliação final]
  C --> E
  E --> M[Relatório e métricas]
```

### Comparação pareada

```bash
synthesis compare --config configs/comparison.yaml --output runs/comparison
```

1. Em cada semente, as políticas carregam o mesmo estado após o aquecimento, com os mesmos pesos, otimizador e amostrador. A partição de um grupo precede a escolha do enunciado. As paráfrases e os descendentes permanecem nessa partição.
2. A política uniforme divide os pedidos igualmente. A adaptativa calcula `r = (erros + 1) / (n + 2)` por categoria na validação. Cada probabilidade vale `0,8 × r / soma(r) + 0,2 / K` para K categorias. O arredondamento por maiores restos preserva o total com pelo menos uma vaga por categoria. Os empates usam sorteio reproduzível.
3. Cada rodada coleta grupos de treino inéditos. A fração desejada de exemplos antigos no conjunto da rodada é 25%, limitada ao histórico disponível. A seleção ocorre sem reposição. As duas políticas usam o mesmo fluxo de sorteio para cada posição em comum de uma categoria. Cada par de semente e rodada tem seu próprio fluxo.
4. O orçamento conta **tokens supervisionados** da resposta e EOS. O protocolo usa 8.192 no aquecimento e 8.192 em cada uma das três rodadas. Tokens de entrada, passos e custos podem diferir. Com `patience: 0` o protocolo gasta o orçamento integral. Com paciência positiva, a parada antecipada exige estagnação simultânea nos dois braços.
5. Vence o checkpoint com maior acurácia macro na validação, seguido da menor perda e da rodada mais antiga. A rodada zero é o aquecimento. O relatório distingue o orçamento gasto dos tokens até a seleção. Somente após congelar as escolhas são gerados e avaliados os testes, incluindo os formatos inéditos para os mesmos operandos.
6. A acurácia usa geração autorregressiva sem gabarito e comparação exata após NFC e remoção de espaços externos. A média macro dá o mesmo peso a cada uma das nove categorias. A perda usa o prefixo correto e pondera por tokens. O relatório calcula diferenças pareadas em pontos percentuais e desvio padrão amostral entre sementes.

A configuração de pesquisa usa as sementes 42, 43 e 44, com 72 grupos de teste por categoria e semente. No [experimento em CPU](docs/results.md), a acurácia macro média foi 15,90% na adaptativa e 15,64% na uniforme. A diferença pareada de +0,26 ponto percentual teve desvio padrão de 2,07 pontos. **A evidência é insuficiente para escolher uma política.** As tarefas medem respostas curtas e estruturadas. Evite extrapolar para competência linguística geral.

## Etapas independentes

```bash
synthesis generate --split train --seed 42 --per-group 16 --shard-size 48 --output runs/raw
synthesis validate --input runs/raw/approved.jsonl --output runs/checked
synthesis train --input runs/checked/approved.jsonl --config configs/ci.yaml --output runs/student
synthesis resume --run runs/student
synthesis generate --split test --seed 42 --per-group 4 --output runs/holdout
synthesis evaluate --run runs/student --input runs/holdout/approved.jsonl --output runs/eval.json
synthesis export --input runs/checked/approved.jsonl --output runs/messages.jsonl
```

- `train` usa `warm_tokens` em um conjunto fixo e salva o último estado. `demo --policy uniform` e `demo --policy adaptive` executam o ciclo completo individual. Para inferência após uma comparação, use por exemplo `--run runs/comparison/seed-42/adaptive`.
- Para retomar uma geração, repita `generate` com os mesmos parâmetros. Para treinos e comparações, use `resume --run PASTA` no diretório raiz da execução. Preserve código, versões, topologia e arquivos originais. O limite `max_seconds` é cooperativo por invocação, verificado entre passos e etapas. Uma geração, validação ou avaliação em andamento pode ultrapassá-lo. Limites de tamanho e tentativas também se aplicam.
- Consulte `synthesis COMANDO --help` para opções. O carregador YAML aceita apenas campos conhecidos e verifica tipos e limites. Ao detectar déficit, consulte `stats.json` antes de ajustar o orçamento em outra pasta.
- [Adicionar uma tarefa, importar dados próprios e avaliar exemplos humanos](docs/data.md). Declare origem e permissão. Itens sem verificador seguem para revisão. Trate o conteúdo como dado não confiável. Mantenha arquivos reais em armazenamento privado.
- [Gerar instruções, variar e destilar com professor local](docs/teacher.md). A geração usa um serviço separado. Desligue-o antes de treinar o aluno na mesma GPU. O experimento pareado usa as regras locais.
- [Executar em uma GPU ou com vários processos e nós](docs/model.md) e [ajustar um modelo local com PEFT](docs/lora.md).

## Cobertura e próximos passos

| Situação | Recursos |
| --- | --- |
| Testados em CPU | Geração, auditoria, fragmentos, treino, inferência, retomada, comparação pareada e DDP com dois processos Gloo em uma máquina |
| Testados em ambiente controlado | Contrato HTTP do professor em servidor local, ajuste LoRA e retomada com modelo aleatório minúsculo em CPU |
| Implementados, aguardando validação na infraestrutura | RTX 3090, precisão mista CUDA, LoRA em GPU, NCCL entre nós e servidor vLLM real |
| Planejados | QLoRA, FSDP, submissão via Slurm e painel web |

Antes de ampliar a escala, acompanhe regressões por grupo nas curvas de validação, frequência de formatos e grupos únicos por rodada. Compare a distribuição solicitada com a aprovada. Uma categoria difícil pode receber mais pedidos e ainda perder cobertura por rejeições. Para estudar viés do professor e degradação entre gerações, mantenha um conjunto humano autorizado isolado, registre a profundidade da linhagem e compare réplicas com proporções fixas de dados originais. Reserve o teste para o fim de cada protocolo previamente definido.

## Desenvolvimento

```bash
ruff check .
ruff format --check .
python -m pytest -q
synthesis demo --config configs/ci.yaml --output runs/quick
```

Veja [como contribuir](CONTRIBUTING.md). O código original e os exemplos sintéticos distribuídos aqui usam [Apache-2.0](LICENSE). Dependências, pesos externos e dados importados mantêm condições próprias.
