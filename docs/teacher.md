# Geração com um professor local

O adaptador usa o [contrato de chat do vLLM](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/) em `/v1/chat/completions`. Não instala o servidor nem baixa modelos. O experimento de referência usa as regras locais e dispensa esse serviço.

## Executar

Em um ambiente separado, escolha um modelo que você tenha direito de usar, com pesos e template de chat locais. Para um servidor vLLM já instalado, um exemplo é

```bash
vllm serve /caminho/local/do/modelo --host 127.0.0.1 --port 8000 --served-model-name professor-local
```

Ajuste o identificador servido, a revisão efetiva e as condições de uso em [teacher.yaml](../configs/teacher.yaml). A revisão é declarada pelo operador e identifica o cache. Um alias de servidor pode mudar de pesos sem avisar. Rode os comandos abaixo na raiz do Synthesis com o ambiente do projeto ativo.

```bash
synthesis teacher --mode instruct --config configs/teacher.yaml --input examples/demo.jsonl --output runs/instructions
synthesis teacher --mode vary --config configs/teacher.yaml --input examples/demo.jsonl --output runs/variations
synthesis teacher --mode distill --config configs/teacher.yaml --input examples/demo.jsonl --output runs/distilled
```

Antes do treino, pare o servidor para liberar a memória do professor. Por exemplo, use `Ctrl+C` no terminal do vLLM e confira a memória disponível na GPU. Os comandos de geração não controlam o processo do servidor.

## Contrato e qualidade

A entrada é um JSONL de registros aprovados de treino. Cada semente produz no máximo um descendente. O registro mantém tarefa, operandos, grupo, dificuldade, partição e IDs dos ancestrais. O professor nunca recebe o gabarito local.

| Modo | Semente enviada | JSON exigido em `choices[0].message.content` |
| --- | --- | --- |
| `instruct` | Operação, operandos e enunciados permitidos | `{"prompt":"Some 48 e 26.","answer":"74"}` |
| `vary` | Também inclui a pergunta original | `{"prompt":"Some 48 e 26."}` |
| `distill` | Operação, operandos e pergunta original | `{"answer":"74"}` |

A geração de instruções é restrita à gramática verificável de cada tarefa. O professor escolhe uma formulação admitida. No modo `vary`, o alvo já verificado é herdado. Nos outros dois, o verificador recalcula o resultado e descarta respostas incorretas. Enunciados livres podem trocar a operação ou acrescentar restrições. Eles são rejeitados pelas tarefas da demonstração. O retorno do servidor é sempre tratado como texto.

Use `--seen caminho/anteriores.jsonl` para incluir o histórico aprovado na deduplicação. Em `instruct` e `vary`, as sementes já entram nesse histórico. A destilação reutiliza os enunciados e produz um conjunto de **substituição**. Não concatene as linhas destiladas com as respectivas sementes. O mesmo limiar de quase duplicatas e as regras de partição da [camada de dados](data.md) se aplicam.

## Custos e retomada

O limite inicial por fragmento é de 256 sementes, com duas solicitações concorrentes e até três tentativas por requisição. Erros de transporte, HTTP 408, 429 e 5xx permitem repetição com espera exponencial. Respostas incorretas encerram a tentativa daquela semente. A janela de geração limita novas requisições, e o cliente impõe tempo limite por conexão e leitura. O corpo de resposta é limitado a 64 KiB. Não se seguem redirecionamentos.

Cada saída contém `approved.jsonl`, `rejected.jsonl`, `review.jsonl`, `stats.json` e um cache local. Para retomar, repita o comando com os mesmos parâmetros e diretório. A chave do cache inclui configuração e conteúdo do pedido. Os arquivos são reescritos em ordem de entrada, sem anexar linhas repetidas. Falhas transitórias não são armazenadas no cache. Para uma nova amostra, altere a semente e use outra pasta.

O relatório registra déficit, chamadas, acertos de cache, duração de geração e de validação e contagens por filtro. `prompt_tokens` e `completion_tokens` somam o uso que o serviço informou para respostas novas lidas com sucesso, incluindo candidatas depois rejeitadas. `usage_missing` conta respostas válidas do protocolo sem essa informação. Tentativas interrompidas podem consumir tokens desconhecidos. Esses contadores não representam uma fatura. Se faltar algum exemplo, o comando salva os resultados parciais e retorna erro.

## Privacidade e avaliação

Por padrão só são aceitos `127.0.0.1`, `localhost` e `::1`. O uso de outro host exige `--allow-external`, HTTPS e sementes das regras públicas de demonstração. Não use a opção com material privado. Adote apenas servidores autorizados sem cobrança. URLs com credenciais e parâmetros são recusadas. O adaptador não injeta chaves ou usa proxies do ambiente. Mantenha dados, cache e resultados locais fora do Git.

Mesmo com acerto determinístico, o professor pode favorecer frases frequentes e rejeitar mais casos difíceis. Compare cobertura de grupos, frequências de formulações e rejeições por dificuldade a cada geração. Reduções nessas medidas podem explicar ganhos aparentes. Para tarefas abertas, use a fila de revisão e identifique o caráter subjetivo do julgamento. Concordância de modelos sozinha não verifica a resposta.

`python -m pytest -q tests/test_teacher.py` usa um servidor HTTP controlado em loopback e testa os três modos, repetições, cache, isolamento de partições e saídas inválidas. Não mede qualidade de um professor real.
