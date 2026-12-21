# Ficha de dados e guia de tarefas

## Ficha do conjunto de demonstração

O gerador `rules-v1` cria exercícios em português do Brasil a partir de sorteios locais. A unidade de amostragem é um grupo de operandos de uma tarefa. Cada linha aprovada contém uma pergunta e uma resposta curta correta por construção e verificada antes do treino. O [exemplo publicado](../examples/demo.jsonl) contém nove registros de treino gerados com a semente 42 e licença Apache-2.0. As execuções completas geram amostras maiores conforme a configuração. Nenhum peso, texto de usuário ou corpus externo compõe esse exemplo.

| Tarefa | `easy` | `medium` | `hard` | Resposta esperada |
| --- | --- | --- | --- | --- |
| `sum` | 0 a 99 | 100 a 999 | 1.000 a 9.999 | Soma decimal sem separadores |
| `compare` | 0 a 99 | 100 a 999 | 1.000 a 9.999 | Um sinal entre `<`, `=` e `>` na ordem apresentada |
| `reverse` | 4 dígitos | 6 dígitos | 8 dígitos | Ordem inversa com todos os zeros |

As faixas indicam o tamanho da entrada. A dificuldade empírica pode variar por modelo. Nas duas primeiras tarefas os operandos são inteiros sorteados uniformemente na mesma faixa. Na comparação, em 10% dos sorteios, o segundo valor recebe o primeiro para assegurar casos de igualdade. As frequências finais variam após particionamento e deduplicação. Na inversão, todos os dígitos são equiprováveis e zeros à esquerda contam. A acurácia é a fração de respostas exatas após remover espaços nas extremidades da previsão e aplicar [normalização Unicode NFC](https://docs.python.org/3/library/unicodedata.html#unicodedata.normalize). Por exemplo, `003210` é o inverso de `012300`. Responder `3210` conta como erro.

### Partições, descendência e diversidade

1. A chave canônica inclui a tarefa e os operandos. Ordenamos numericamente os pares de soma e comparação para manter as duas ordens na mesma partição. O comparador ainda respeita a ordem original ao calcular o sinal.
2. O SHA-256 da chave em JSON compacto define `group_id`. O inteiro hexadecimal módulo dez reserva restos 0–7 para treino, 8 para validação e 9 para teste. Essas proporções aproximam o tamanho das populações disponíveis, enquanto as contagens solicitadas definem a amostra efetiva. A partição de um grupo independe da semente, da rodada e da paráfrase.
3. Depois da atribuição, o gerador escolhe entre três enunciados por tarefa. A quarta forma fica reservada ao teste linguístico. O experimento avalia os mesmos operandos de teste nas formas usuais e inéditas. Compare os resultados de forma pareada, sem somar as duas amostras como observações independentes.
4. O `id` inclui o grupo e um resumo da pergunta normalizada, da resposta e dos IDs ancestrais. Cada ancestral declarado deve pertencer ao mesmo grupo. A validação recalcula a chave, a partição, os enunciados possíveis, a resposta e o ID. Os hashes ajudam a verificar consistência. A autorização de uso e a autenticidade da origem exigem controle independente.

Cada pedido usa fluxos pseudoaleatórios próprios por semente, partição, categoria e posição. Assim, mudar a quantidade pedida de uma categoria preserva os sorteios das outras. A geração por regras exclui grupos já aprovados no histórico, inclusive em rodadas anteriores. A validação de paráfrases permite variantes distintas na mesma partição.

### Como reproduzir a amostra

A partir da raiz com o ambiente instalado, execute os comandos abaixo. A última linha deve terminar com sucesso.

```bash
synthesis generate --seed 42 --split train --per-group 1 --shard-size 3 --output runs/sample
synthesis validate --input runs/sample/approved.jsonl --output runs/audit
synthesis export --input runs/audit/approved.jsonl --output runs/messages.jsonl
cmp examples/demo.jsonl runs/sample/approved.jsonl
```

Repita o comando `generate` com os mesmos parâmetros para continuar uma interrupção. Os fragmentos completos em `shards/` são gravados atomicamente, encadeados por hash e revalidados. A agregação reescreve os JSONL sem acrescentar cópias. Mudanças de configuração exigem outra pasta. Os índices e os dados aprovados ficam em memória. Para coleções maiores, dimensione os pedidos de acordo com a memória do host.

## Verificação e auditoria

O [esquema 1.0](../examples/record.schema.json) descreve a estrutura de cada linha UTF-8. O validador também verifica o significado por tarefa. Aceita até 100.000 linhas por arquivo, 32 KiB por linha e 256 bytes por campo de texto. A geração local limita cada pedido a 100.000 registros e interrompe ao acumular 100.000 rejeições. O padrão é de 100 tentativas por posição. Em caso de déficit, examine as categorias em `stats.json`, reduza quantidades ou eleve `--max-attempts` em uma pasta nova. Em faixas pequenas o número de grupos distintos é finito.

- `approved.jsonl` contém exemplos com `status=approved`. A exportação SFT exige exclusivamente linhas aprovadas de treino. Cada linha exportada contém `messages` com papéis `user` e `assistant`.
- `rejected.jsonl` registra a primeira causa de cada rejeição. Para JSON ilegível ou linhas excessivas, registra a posição e o erro. Os itens inválidos podem carecer de campos do esquema.
- `review.jsonl` guarda tarefas sem verificador, marcadas com `assessment=subjective` para revisão humana. A concordância de professores é evidência insuficiente para aprovação automática.
- `stats.json` mostra contagens antes e depois de cada filtro. `rejected` inclui itens enviados à revisão. `draws` inclui sorteios descartados por partição antes de produzir perguntas. A taxa de rejeição considera somente candidatos materializados. Os comandos de validação e importação retornam código de erro se houver qualquer rejeição ou nenhuma aprovação.

A deduplicação exata normaliza a pergunta com NFC, uniformiza maiúsculas e minúsculas e reduz sequências de espaços. Para quase duplicatas, aplica [SequenceMatcher](https://docs.python.org/3/library/difflib.html#difflib.SequenceMatcher.ratio) sobre perguntas normalizadas em ordem lexicográfica dentro do **mesmo grupo**. A rejeição ocorre para uma razão maior ou igual a `--threshold` (padrão 0,95). Trocar um dígito pode mudar o problema inteiro. Por isso os grupos distintos ficam fora da comparação aproximada mesmo com limiar baixo. Use `--seen caminho/approved.jsonl` com `validate`, `import` ou `teacher` para considerar também o histórico.

## Importação e avaliação externa

Declare uma origem própria e documente a permissão de uso. As origens `rules` e `teacher` são reservadas. A condição de uso padrão é `private`. Mantenha dados externos, revisões e exportações em armazenamento privado. O exemplo abaixo é sintético e serve para testar o formato.

```bash
mkdir -p runs
printf '%s\n' '{"task":"sum","operands":["12","7"],"prompt":"Quanto é 12 + 7?","answer":"19"}' > runs/input.jsonl
synthesis import --origin exemplo-local --input runs/input.jsonl --output runs/imported
```

Informe operandos e resposta como texto. Se `split` estiver ausente, a chave determina a partição. Informar uma partição incompatível gera rejeição. As tarefas de referência aceitam apenas enunciados verificáveis pelos moldes em [tasks.py](../src/synthesis/tasks.py). Frases livres de tarefas conhecidas podem ser rejeitadas mesmo quando corretas. Para incorporar outra formulação, registre e teste um molde antes de iniciar o protocolo.

Para avaliar exemplos humanos autorizados, reserve antecipadamente um conjunto externo compatível com a partição de teste. Verifique que os `group_id` também são disjuntos dos grupos do teste sintético se desejar evidência independente. Importe com a origem real e passe o arquivo aprovado a `synthesis evaluate --run runs/demo --input runs/human/approved.jsonl --split test` após congelar o modelo. Não ajuste o gerador ou os hiperparâmetros com esses resultados.

## Como adicionar uma tarefa

Em [tasks.py](../src/synthesis/tasks.py), registre uma instância de `Task` em `TASKS` antes da definição de `CATEGORIES`. Por exemplo, para copiar os dígitos, reutilize o gerador e a validação de operandos da inversão.

```python
from dataclasses import replace

TASKS["copy"] = replace(
    TASKS["reverse"],
    solve=lambda operands: operands[0],
    templates=("Copie {}.", "Escreva {}.", "Repita {}."),
    held_out="Transcreva {}.",
    metric=exact,
)
```

Para uma família diferente, implemente `draw(rng, level)` com o gerador recebido, `level(operands)` com validação e `ValueError` para entradas incompatíveis, `canonical(operands)` para agrupar equivalências e `solve(operands)` para o alvo determinístico. A métrica `metric(expected, prediction)` devolve um booleano. Use moldes estáticos com um espaço reservado `{}` por operando, sem executar texto gerado. Verifique o comprimento em bytes e os limites de contexto e decodificação.

Adicione casos de borda, respostas erradas e testes de partição em [test_data.py](../tests/test_data.py). Se alterar o conjunto padrão, atualize a ficha e regenere `examples/demo.jsonl` com uma linha por categoria, respeitando as condições de redistribuição. Ajuste os orçamentos para cobrir o novo total de categorias antes de comparar políticas. O laço de treinamento permanece igual.
