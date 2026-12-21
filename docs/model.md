# Modelo causal, orçamento e retomada

## O que o aluno vê

O aluno padrão começa com pesos aleatórios e tem 88.004 parâmetros, dois blocos, quatro cabeças por bloco e largura 48. Usa posições aprendidas, normalização antes de cada subcamada, atenção causal e uma rede de duas camadas com GELU. As tarefas compartilham o vocabulário UTF-8 local. Os índices de 0 a 255 representam bytes. Os quatro índices restantes são PAD (256), BOS (257), SEP (258) e EOS (259).

No exemplo `1+1`, com resposta `2`, a perda usa duas posições.

| Posição | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Entrada | BOS | 1 | + | 1 | SEP | 2 | PAD |
| Alvo da perda | — | — | — | — | 2 | EOS | — |

O preenchimento à direita só ocorre quando necessário para formar o lote. A [máscara causal do PyTorch](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html) impede que uma posição consulte o futuro, inclusive o preenchimento. As posições marcadas com traço ficam fora da entropia cruzada via `ignore_index=-100`. O contexto padrão é 128 posições de entrada. O exemplo precisa caber inteiro e `max_new_tokens` deve comportar os bytes da resposta e EOS. A violação interrompe a execução com uma mensagem de ajuste.

A perda de avaliação é a média do logaritmo negativo da probabilidade por token supervisionado, em nats, condicionada aos bytes anteriores corretos. A acurácia é medida em outra passagem. O decodificador começa somente com BOS, enunciado e SEP, seleciona o token mais provável a cada passo e encerra em EOS ou no limite de geração ou de contexto. Bytes inválidos e símbolos especiais inesperados produzem o caractere de substituição. Cada tarefa aplica sua métrica à resposta completa. O teste unitário de memorização comprova a atualização do modelo em um lote pequeno. A estimativa de generalização vem dos conjuntos reservados.

## Como interpretar o orçamento

- `tokens` conta bytes-alvo e EOS que contribuíram para atualizações. Cada etapa embaralha os exemplos, percorre a permutação e inicia outra se necessário. Para atingir o orçamento exato, apenas o último exemplo da etapa pode contribuir com um prefixo dos alvos. A validação do comprimento completo ocorre antes desse ajuste.
- `input_tokens` conta posições de entrada processadas sem PAD, incluindo BOS, enunciado e SEP. Tarefas com respostas mais curtas podem exigir mais entradas e passos para gastar o mesmo orçamento supervisionado. Compare também passos, tempo e memória. Igualdade de tokens supervisionados não implica igualdade de operações.
- `train_s` soma o tempo monotônico de amostragem e atualização dos passos, inclusive os recuperados de checkpoints. Exclui a gravação de arquivos e o tempo entre execuções.
- AdamW usa taxa constante, 0,003 por padrão, decaimento 0,01 e norma máxima de gradiente 1. O lote efetivo máximo é `batch_size × accumulation × WORLD_SIZE`. Para manter esse lote ao mudar a quantidade de processos, ajuste os dois primeiros fatores. A configuração precisa ser a mesma dentro de cada par experimental.
- O perfil CPU usa FP32. Em CUDA, `precision: auto` seleciona BF16 quando há suporte nativo ou FP16 com escalonamento de gradientes. Tentativas FP16 descartadas por transbordamento são repetidas de forma limitada sem avançar o amostrador. O custo em tempo inclui essas tentativas. A [documentação de precisão mista](https://docs.pytorch.org/docs/2.8/notes/amp_examples.html) explica a ordem da acumulação, remoção da escala e limitação da norma.

## Retomada

`synthesis resume --run runs/demo` usa a configuração salva. Preserve o diretório completo. Ao retomar um job distribuído use o mesmo comando de lançamento em todos os nós, substituindo `demo ...` ou `compare ...` por `resume --run CAMINHO`.

A gravação de um checkpoint usa um arquivo temporário no diretório de destino e substituição atômica. Cada processo fornece seu estado aleatório de Python e PyTorch, inclusive o gerador CUDA local quando aplicável. O processo principal grava o vocabulário, a configuração, os pesos, o estado de AdamW, o escalonador de precisão, a rodada, a permutação e a posição do amostrador. A taxa de aprendizado constante dispensa um agendador.

O arquivo `progress.pt` guarda uma etapa em andamento. `save_every` define o intervalo em passos, com zero para salvar apenas ao terminar a etapa ou ao atingir o prazo de treino. Uma interrupção brusca pode exigir refazer trabalho desde a última gravação. O motor verifica a assinatura dos dados ordenados e o orçamento antes de continuar uma etapa incompleta. Depois de confirmar o estado e as métricas em `end.pt`, o orquestrador remove o progresso temporário. O checkpoint `best.pt` corresponde à seleção por validação.

O carregamento para inferência usa CPU e FP32, inclusive para pesos treinados em CUDA. Use somente checkpoints locais de procedência confiável. O [carregador restrito do PyTorch](https://docs.pytorch.org/docs/2.8/notes/serialization.html) reduz os riscos do formato, mas ainda exige cuidado com arquivos de terceiros. Para reproduzir os resultados preserve código, dados, versões, topologia, precisão, hardware e número de threads. A ordem das reduções e a escolha de kernels podem alterar os últimos dígitos, o desempate na geração e as rodadas seguintes.

## Uma GPU

Em uma instalação do PyTorch com CUDA funcional, verifique `synthesis doctor` e execute o perfil conservador para uma RTX 3090 de 24 GB.

```bash
CUDA_VISIBLE_DEVICES=0 synthesis demo --config configs/rtx3090.yaml --output runs/rtx
```

O perfil usa microbatches de 16 exemplos com duas acumulações. Meça o pico de memória antes de aumentar esses valores. Encerre o processo do professor após gerar e validar os dados e antes de carregar o aluno na mesma GPU. Este exemplo requer validação em hardware CUDA.

## Dois processos em uma máquina

O perfil `cluster` usa [DistributedDataParallel](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html) com Gloo em CPU e NCCL em CUDA. Para testar em CPU, inicie os dois processos pelo mesmo ambiente virtual e use uma porta local livre.

```bash
# No macOS, selecione a interface de loopback para o Gloo.
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
CUDA_VISIBLE_DEVICES="" torchrun --nproc-per-node=2 \
  --master-addr=127.0.0.1 --master-port=29512 \
  -m synthesis demo --config configs/ci.yaml --profile cluster --output runs/ddp
```

Os processos reconstroem a mesma ordem de treino e consomem índices intercalados. O último microbatch pode ter tamanhos diferentes por processo. Quem ficar sem alvos ainda participa da redução com contribuição zero. Cada perda local somada é multiplicada por `WORLD_SIZE / tokens_globais_do_passo` antes da média de gradientes do DDP. A sincronização fica para o último microbatch da acumulação. Na avaliação, os processos dividem os índices sem repetir exemplos e somam acertos, observações, perdas e tokens por categoria. O teste local com dois processos Gloo verifica essa coordenação em CPU. GPU e rede entre máquinas exigem testes próprios.

## Vários nós

Use hosts confiáveis na mesma rede privada, versões iguais, uma GPU visível por processo e o mesmo diretório de saída em um sistema de arquivos compartilhado com substituição atômica. Em cada nó, defina `MASTER_ADDR` com o endereço interno do primeiro host e `NODE_RANK` com o índice exclusivo do nó (0 ou 1 neste exemplo). Ajuste a porta, a quantidade de GPUs por host e o caminho compartilhado. Remova qualquer seleção de interface de loopback antes de executar em vários nós.

```bash
export NNODES=2
export GPUS_PER_NODE=2
export MASTER_PORT=29513
torchrun --nnodes="$NNODES" --nproc-per-node="$GPUS_PER_NODE" \
  --node-rank="${NODE_RANK:?defina NODE_RANK}" \
  --master-addr="${MASTER_ADDR:?defina MASTER_ADDR}" --master-port="$MASTER_PORT" \
  -m synthesis compare --config configs/cluster.yaml --output /shared/runs/comparison
```

O [torchrun](https://docs.pytorch.org/docs/2.8/elastic/run.html) fornece os índices globais e locais. O processo global zero grava os checkpoints e os relatórios. Cada processo mantém o modelo e a lista de dados em memória. Para cargas grandes, dimensione a memória por processo. O exemplo multinó ainda requer validação no cluster.
