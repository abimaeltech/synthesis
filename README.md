<h1 align="center">
  <img src="docs/assets/synthesis.webp" alt="Synthesis" width="100%">
</h1>

<p align="center">
  <strong>Gere dados sintéticos, treine um Transformer e meça o que ele aprendeu.</strong><br>
  O experimento roda em CPU, sem chaves ou pesos pré-treinados, e funciona offline após a instalação.
</p>

<p align="center">
  <a href="pyproject.toml"><img src="docs/assets/stack.svg" alt="Python 3.11 a 3.13 · PyTorch 2.8.0 · Apache 2.0" width="436"></a>
</p>

<p align="center">
  <a href="#primeiros-passos">Primeiros passos</a> &nbsp;·&nbsp;
  <a href="#resultados">Resultados</a> &nbsp;·&nbsp;
  <a href="#protocolo">Protocolo</a> &nbsp;·&nbsp;
  <a href="#guias">Guias</a> &nbsp;·&nbsp;
  <a href="README.en.md"><strong>English</strong></a>
</p>

## Primeiros passos

O Synthesis compara duas formas de escolher exemplos para treinar um modelo de linguagem. Uma distribui os pedidos por igual. A outra coleta mais exemplos nas categorias em que o modelo erra na validação.

Para ver o ciclo completo, use **Python 3.12** e execute a demonstração com a semente 42.

```bash
git clone https://github.com/abimaeltech/synthesis.git
cd synthesis
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
synthesis demo --profile cpu --seed 42 --output runs/demo
```

Abra `runs/demo/report.md` no seu editor para comparar o modelo inicial com o treinado. Use uma pasta vazia para cada execução nova.

<details>
<summary><strong>Instalação em Linux, CUDA e diagnóstico</strong></summary>

Em Linux sem GPU, você pode instalar a variante CPU do PyTorch antes da instalação editável.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

Para CUDA, consulte a [matriz oficial do PyTorch](https://pytorch.org/get-started/previous-versions/). A distribuição `synthesis-research` instala o comando `synthesis`. Confira o ambiente com `synthesis doctor`.

</details>

<details>
<summary><strong>Saída real da demonstração e inferência</strong></summary>

Em CPU ARM64, com Python 3.12.13 e PyTorch 2.8.0, o modelo de 88.004 parâmetros usou 6.144 tokens supervisionados. A perda no teste caiu de 5,681 para 1,911 nats por token. Estes são os campos da saída para a semente 42.

```json
{
  "seed": 42,
  "initial_macro": 0.0,
  "adaptive": {
    "test_macro": 0.1574074074074074,
    "tokens": 6144,
    "loss": 1.910971334460335
  }
}
```

O modelo acertou 17 das 108 perguntas, todas de comparação. Para a soma abaixo, respondeu `15`. O resultado correto é `19`.

```bash
synthesis predict --run runs/demo --prompt "Quanto é 12 + 7?"
synthesis evaluate --run runs/demo --input runs/demo/test/novel.jsonl
```

O diretório inclui `best.pt` com pesos, vocabulário e configuração, `results.json` com as métricas e `manifest.json` com ambiente, revisão e hashes. Os dados ficam em `warmup/`, `validation/`, `adaptive/round-*/` e `test/`.

</details>

## Resultados

**Com o mesmo orçamento de treino, a coleta adaptativa melhora a generalização?** Comparamos as duas políticas em três sementes pareadas. Cada política recebeu 32.768 tokens supervisionados por semente. O teste usou 648 grupos de operandos por semente, cada um em dois formatos de pergunta.

<img src="docs/assets/paired-pt.svg" width="100%" alt="Diferença de acurácia macro da adaptativa em relação à uniforme. Nas sementes 42, 43 e 44, as diferenças foram +2,62, −1,23 e −0,62 pontos percentuais em enunciados usuais e +3,40, +0,62 e −0,62 nos inéditos.">

Nos enunciados usuais, a adaptativa alcançou **15,90%** de acurácia macro e a uniforme, **15,64%**. A diferença média de +0,26 ponto percentual foi pequena em relação ao desvio padrão de 2,07 pontos entre sementes.

> [!NOTE]
> **Os dados são insuficientes para escolher uma política.** Quase todos os acertos vieram da comparação de números. No teste usual, os modelos selecionados acertaram apenas duas das 1.296 somas e nenhuma inversão. Essas tarefas não medem competência linguística geral.

[Resultados por tarefa e semente](docs/results.md) · [Configuração da pesquisa](configs/comparison.yaml) · [Ficha dos dados](docs/data.md)

Para reproduzir a comparação, execute o comando abaixo e abra `runs/comparison/report.md`.

```bash
synthesis compare --config configs/comparison.yaml --output runs/comparison
```

## Protocolo

O modelo aprende três tarefas em português. Cada uma tem três níveis de dificuldade e três formas usuais de perguntar. Uma quarta forma fica reservada ao teste.

| Tarefa | Exemplo | Resposta | O que muda com a dificuldade |
| --- | --- | :---: | --- |
| Soma | Quanto é 12 + 7? | `19` | Faixa dos operandos |
| Comparação | Compare 48 e 26. | `>` | Faixa dos operandos |
| Inversão | Inverta 012300. | `003210` | Comprimento da sequência |

```mermaid
flowchart TD
  G[Operação e operandos canônicos] --> S{Partição por hash}
  S -->|Treino| W[Verificação e aquecimento comum]
  W --> U[Uniforme]
  W --> A[Adaptativa]
  S -->|Validação| V[Medir erros de cada política]
  U --> V
  A --> V
  V -->|Nova rodada| R[Gerar, filtrar e misturar com o histórico]
  R --> U
  R --> A
  V -->|Fim do treino| C[Congelar os modelos escolhidos]
  S -->|Teste reservado| T[Enunciados usuais e inéditos]
  C --> E[Avaliar e comparar]
  T --> E
  classDef uniform fill:#AC9BFF,color:#0A1426,stroke:#7360C0
  classDef adaptive fill:#56E5CB,color:#0A1426,stroke:#228A79
  class U uniform
  class A adaptive
```

<details>
<summary><strong>Como as políticas escolhem os dados</strong></summary>

1. O hash da operação e dos operandos canônicos define a partição antes da escolha do enunciado. Paráfrases e descendentes ficam juntos. As duas políticas partem dos mesmos pesos, otimizador e estado do amostrador após o aquecimento.
2. A política uniforme divide os pedidos igualmente. A adaptativa calcula `r = (erros + 1) / (n + 2)` por categoria na validação. Para K categorias, cada probabilidade vale `0,8 × r / soma(r) + 0,2 / K`. O arredondamento por maiores restos preserva o total e garante pelo menos uma vaga por categoria. Um sorteio reproduzível resolve os empates.
3. A cada rodada, o gerador coleta grupos de treino inéditos. Exemplos anteriores ocupam até 25% do conjunto da rodada, conforme o histórico disponível, com seleção sem reposição. Cada par de semente e rodada tem um fluxo de sorteio próprio, compartilhado pelas políticas nas posições em comum de cada categoria.

</details>

<details>
<summary><strong>Como o orçamento, a seleção e a avaliação funcionam</strong></summary>

- **Orçamento.** Contamos os tokens da resposta e EOS. Cada política recebe 8.192 no aquecimento e 8.192 em cada uma das três rodadas. Tokens de entrada, passos e custos podem diferir. Com `patience: 0`, o protocolo usa o orçamento integral. Com paciência positiva, a parada antecipada exige estagnação nas duas políticas.
- **Seleção.** Escolhemos o checkpoint com maior acurácia macro na validação. A menor perda e depois a rodada mais antiga resolvem empates. A rodada zero é o aquecimento. O relatório distingue o gasto total dos tokens até a seleção. O teste só entra após congelar as escolhas.
- **Métricas.** O modelo gera respostas a partir da pergunta. A comparação exata aplica NFC e remove espaços externos. A média macro dá o mesmo peso às nove categorias. A perda usa o prefixo correto e pondera por tokens. O relatório calcula diferenças pareadas em pontos percentuais e desvio padrão amostral entre sementes.

</details>

## Guias

| Quero… | Guia |
| --- | --- |
| Criar uma tarefa, importar dados ou avaliar exemplos humanos | [Dados e verificadores](docs/data.md) |
| Gerar instruções, variar enunciados e destilar respostas | [Professor local](docs/teacher.md) |
| Entender a máscara causal, retomar o treino ou usar várias máquinas | [Modelo, GPU e DDP](docs/model.md) |
| Ajustar um modelo local com Transformers e PEFT | [LoRA](docs/lora.md) |
| Conferir métricas, dispersão e hashes | [Experimento de referência](docs/results.md) |

<details>
<summary><strong>Executar cada etapa pela CLI</strong></summary>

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
- Para retomar uma geração, repita `generate` com os mesmos parâmetros. Para treinos e comparações, use `resume --run PASTA` na raiz da execução. Preserve código, versões, topologia e arquivos originais.
- Consulte `synthesis COMANDO --help` para opções. O carregador YAML verifica campos, tipos e limites. O prazo `max_seconds` é verificado entre passos e etapas. Uma geração, validação ou avaliação em andamento pode ultrapassá-lo. Em caso de déficit, confira `stats.json` antes de ajustar os limites de amostras e tentativas em outra pasta.

</details>

<details>
<summary><strong>Auditar qualidade, privacidade e diversidade</strong></summary>

Declare origem e permissão dos dados. Itens sem verificador seguem para revisão. Trate o conteúdo como dado não confiável e mantenha arquivos privados fora do Git. A geração com professor usa um serviço separado. Desligue-o antes de treinar o aluno na mesma GPU. A comparação de referência usa apenas regras locais.

Acompanhe regressões por categoria, frequência dos enunciados e grupos únicos por rodada. Compare a distribuição solicitada com a aprovada. Categorias difíceis podem perder cobertura por rejeições. Para estudar o viés do professor e a degradação entre gerações, isole um conjunto humano autorizado, registre a profundidade da linhagem e compare réplicas com proporções fixas de dados originais. Reserve o teste para o fim do protocolo.

</details>

## Cobertura

| Situação | Recursos |
| --- | --- |
| Testados em CPU | Geração, auditoria, fragmentos, treino, inferência, retomada, comparação pareada e DDP com dois processos Gloo em uma máquina |
| Testados em ambiente controlado | Servidor HTTP local do professor e ajuste LoRA com retomada em um modelo aleatório minúsculo |
| Aguardam validação em infraestrutura real | [RTX 3090](configs/rtx3090.yaml), precisão mista CUDA, LoRA em GPU, [NCCL entre nós](configs/cluster.yaml) e servidor vLLM |
| Planejados | QLoRA, FSDP, integração com Slurm e painel web |

## pstack

O plugin [pstack](https://github.com/cursor/plugins/tree/main/pstack) está em [`.cursor/`](.cursor/README.md). No Cursor, execute `/setup-pstack` e depois `/poteto-mode` para o fluxo de trabalho com verificação.

## Contribua

Veja o [guia de contribuição](CONTRIBUTING.md) e execute as verificações locais antes de enviar mudanças.

```bash
ruff check .
ruff format --check .
python -m pytest -q
synthesis demo --config configs/ci.yaml --output runs/quick
```

O código original e os exemplos sintéticos distribuídos aqui usam [Apache-2.0](LICENSE). Dependências, pesos externos e dados importados mantêm condições próprias.

<p align="center">
  <a href="docs/assets/logo.svg"><img src="docs/assets/logo.svg" alt="Synthesis · logotipo vetorial" width="48"></a>
</p>
