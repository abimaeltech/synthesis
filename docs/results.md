# Comparação pareada em CPU

**A evidência é insuficiente para escolher uma política.** Nos enunciados usuais, a adaptativa obteve média 0,26 ponto percentual acima da uniforme. A diferença foi positiva em uma das três sementes. O desvio padrão das diferenças chegou a 2,07 pontos. Nos enunciados inéditos, a vantagem média foi de 1,13 ponto, também com mudança de sinal entre sementes.

| Formato | Uniforme | Adaptativa | Diferença média em pp | DP pareado em pp |
| --- | ---: | ---: | ---: | ---: |
| Usual | 15,64% | 15,90% | +0,26 | 2,07 |
| Inédito | 4,32% | 5,45% | +1,13 | 2,06 |

| Semente | Usual, adaptativa menos uniforme (pp) | Inédito, adaptativa menos uniforme (pp) |
| --- | ---: | ---: |
| 42 | +2,62 | +3,40 |
| 43 | −1,23 | +0,62 |
| 44 | −0,62 | −0,62 |

## O que os acertos mostram

Cada semente avalia 648 grupos de teste, 72 em cada combinação de tarefa e dificuldade, com o mesmo conjunto entre políticas. Os dois formatos compartilham operandos. Grupos também podem se repetir entre sementes. O desvio padrão descreve a variação entre três pares. As réplicas no mesmo computador servem para conferir reprodução e não aumentam esse tamanho de amostra.

No teste usual, os modelos selecionados acertaram apenas duas das 1.296 somas e nenhuma das 1.296 inversões, considerando as duas políticas e as três sementes. Todos os demais acertos vieram da comparação de números. As diferenças entre políticas refletem sobretudo a tarefa com respostas de um símbolo. O experimento deixa em aberto se outra escala de treino ou outras famílias produziriam o mesmo efeito.

## Como conferir

A execução usou o [código 8896489](https://github.com/abimaeltech/synthesis/commit/88964893482b9a57fa6f4729c52add637e3724d1), [configs/comparison.yaml](../configs/comparison.yaml), macOS ARM64, Python 3.12.13, PyTorch 2.8.0 em FP32 e duas threads. Cada braço recebeu 32.768 tokens supervisionados por semente. A contagem inclui aquecimento e rodadas posteriores à seleção do melhor checkpoint. Consulte as diferenças de tokens de entrada na tabela de cada semente. Tempos e RSS refletem a carga local, com outros processos ativos, e servem apenas como observações desta execução.

```bash
synthesis compare --config configs/comparison.yaml --output runs/comparison
python - <<'PYTHON'
import hashlib
import json
from pathlib import Path

run = Path("runs/comparison")
info = json.loads((run / "manifest.json").read_text())
for name, expected in info["data_sha256"].items():
    assert hashlib.sha256((run / name).read_bytes()).hexdigest() == expected
mapping = json.dumps(info["data_sha256"], sort_keys=True, separators=(",", ":"))
print(hashlib.sha256(mapping.encode()).hexdigest())
PYTHON
```

A impressão digital dos 84 arquivos JSONL, incluindo auditoria e filas vazias, foi `8d5ce4476c072a46fab05c600f003a9ee1d60f7b8de62b473b94f1dfdd64a963`. Mudanças de plataforma podem alterar decisões adaptativas, afetando também esse resumo. A seção seguinte reproduz as tabelas geradas em `report.md`. Os dados e pesos completos ficam no diretório da execução.

## Métricas por categoria

### Semente 42

139.780 parâmetros · contexto 96 · RSS máximo de 199.83 MiB no processo principal · parada por orçamento.

| Política | Rodada (tokens até a seleção) | Tokens alvo / previstos | Desvio | Entrada | Rejeição | Geração (s) | Treino (s) | Validação (s) | Testes (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 0 (8192) | 32768 / 32768 | +0 | 186706 | 1.33% | 0.905 | 14.383 | 7.213 | 1.822 |
| adaptive | 1 (16384) | 32768 / 32768 | +0 | 179343 | 1.33% | 0.793 | 12.981 | 4.156 | 1.944 |

#### Teste

| Grupo | n | inicial (acurácia / perda) | uniform (acurácia / perda) | adaptive (acurácia / perda) |
|---|---:|---:|---:|---:|
| compare:easy | 72 | 0.00% / 6.048 | 50.00% / 0.526 | 59.72% / 0.485 |
| compare:hard | 72 | 0.00% / 5.909 | 38.89% / 0.573 | 54.17% / 0.550 |
| compare:medium | 72 | 0.00% / 5.823 | 43.06% / 0.541 | 43.06% / 0.510 |
| reverse:easy | 72 | 0.00% / 5.608 | 0.00% / 2.042 | 0.00% / 1.871 |
| reverse:hard | 72 | 0.00% / 5.625 | 0.00% / 2.266 | 0.00% / 2.078 |
| reverse:medium | 72 | 0.00% / 5.601 | 0.00% / 2.203 | 0.00% / 1.995 |
| sum:easy | 72 | 0.00% / 5.556 | 1.39% / 1.915 | 0.00% / 1.718 |
| sum:hard | 72 | 0.00% / 5.552 | 0.00% / 2.099 | 0.00% / 1.894 |
| sum:medium | 72 | 0.00% / 5.534 | 0.00% / 2.091 | 0.00% / 1.817 |
| **Macro / perda global** | 648 | 0.00% / 5.637 | 14.81% / 1.901 | 17.44% / 1.722 |

#### Enunciados inéditos

| Grupo | n | inicial (acurácia / perda) | uniform (acurácia / perda) | adaptive (acurácia / perda) |
|---|---:|---:|---:|---:|
| compare:easy | 72 | 0.00% / 6.131 | 0.00% / 1.217 | 0.00% / 2.105 |
| compare:hard | 72 | 0.00% / 5.633 | 19.44% / 0.768 | 47.22% / 0.649 |
| compare:medium | 72 | 0.00% / 6.237 | 0.00% / 1.184 | 2.78% / 1.833 |
| reverse:easy | 72 | 0.00% / 5.480 | 0.00% / 3.125 | 0.00% / 3.246 |
| reverse:hard | 72 | 0.00% / 5.619 | 0.00% / 3.009 | 0.00% / 3.436 |
| reverse:medium | 72 | 0.00% / 5.621 | 0.00% / 2.888 | 0.00% / 2.961 |
| sum:easy | 72 | 0.00% / 5.388 | 0.00% / 2.716 | 0.00% / 2.938 |
| sum:hard | 72 | 0.00% / 5.600 | 0.00% / 2.254 | 0.00% / 2.651 |
| sum:medium | 72 | 0.00% / 5.407 | 0.00% / 3.460 | 0.00% / 3.813 |
| **Macro / perda global** | 648 | 0.00% / 5.612 | 2.16% / 2.636 | 5.56% / 2.941 |

A rejeição considera os candidatos de treino gerados dentro da partição. Tempos por política incluem o aquecimento compartilhado. Custos comuns, curvas de validação e amostragem constam em `results.json`.

### Semente 43

139.780 parâmetros · contexto 96 · RSS máximo de 199.83 MiB no processo principal · parada por orçamento.

| Política | Rodada (tokens até a seleção) | Tokens alvo / previstos | Desvio | Entrada | Rejeição | Geração (s) | Treino (s) | Validação (s) | Testes (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 3 (32768) | 32768 / 32768 | +0 | 188130 | 1.07% | 0.533 | 9.963 | 3.084 | 7.522 |
| adaptive | 3 (32768) | 32768 / 32768 | +0 | 179892 | 0.96% | 0.522 | 10.482 | 3.859 | 7.145 |

#### Teste

| Grupo | n | inicial (acurácia / perda) | uniform (acurácia / perda) | adaptive (acurácia / perda) |
|---|---:|---:|---:|---:|
| compare:easy | 72 | 0.00% / 5.932 | 50.00% / 0.487 | 40.28% / 0.479 |
| compare:hard | 72 | 0.00% / 5.947 | 52.78% / 0.511 | 41.67% / 0.533 |
| compare:medium | 72 | 0.00% / 6.063 | 37.50% / 0.552 | 45.83% / 0.531 |
| reverse:easy | 72 | 0.00% / 5.679 | 0.00% / 1.868 | 0.00% / 1.859 |
| reverse:hard | 72 | 0.00% / 5.645 | 0.00% / 2.086 | 0.00% / 2.083 |
| reverse:medium | 72 | 0.00% / 5.682 | 0.00% / 2.026 | 0.00% / 2.011 |
| sum:easy | 72 | 0.00% / 5.751 | 0.00% / 1.621 | 1.39% / 1.616 |
| sum:hard | 72 | 0.00% / 5.722 | 0.00% / 1.898 | 0.00% / 1.864 |
| sum:medium | 72 | 0.00% / 5.694 | 0.00% / 1.708 | 0.00% / 1.661 |
| **Macro / perda global** | 648 | 0.00% / 5.730 | 15.59% / 1.709 | 14.35% / 1.694 |

#### Enunciados inéditos

| Grupo | n | inicial (acurácia / perda) | uniform (acurácia / perda) | adaptive (acurácia / perda) |
|---|---:|---:|---:|---:|
| compare:easy | 72 | 0.00% / 6.065 | 0.00% / 4.182 | 0.00% / 3.610 |
| compare:hard | 72 | 0.00% / 5.939 | 40.28% / 0.890 | 45.83% / 0.702 |
| compare:medium | 72 | 0.00% / 6.044 | 0.00% / 4.602 | 0.00% / 3.789 |
| reverse:easy | 72 | 0.00% / 5.595 | 0.00% / 4.113 | 0.00% / 4.840 |
| reverse:hard | 72 | 0.00% / 5.683 | 0.00% / 4.964 | 0.00% / 5.278 |
| reverse:medium | 72 | 0.00% / 5.715 | 0.00% / 3.538 | 0.00% / 4.057 |
| sum:easy | 72 | 0.00% / 5.639 | 0.00% / 2.564 | 0.00% / 2.368 |
| sum:hard | 72 | 0.00% / 5.740 | 0.00% / 4.452 | 0.00% / 3.990 |
| sum:medium | 72 | 0.00% / 5.797 | 0.00% / 4.304 | 0.00% / 4.244 |
| **Macro / perda global** | 648 | 0.00% / 5.744 | 4.48% / 4.005 | 5.09% / 4.089 |

A rejeição considera os candidatos de treino gerados dentro da partição. Tempos por política incluem o aquecimento compartilhado. Custos comuns, curvas de validação e amostragem constam em `results.json`.

### Semente 44

139.780 parâmetros · contexto 96 · RSS máximo de 199.83 MiB no processo principal · parada por orçamento.

| Política | Rodada (tokens até a seleção) | Tokens alvo / previstos | Desvio | Entrada | Rejeição | Geração (s) | Treino (s) | Validação (s) | Testes (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 2 (24576) | 32768 / 32768 | +0 | 185691 | 1.18% | 1.262 | 37.178 | 12.394 | 29.002 |
| adaptive | 1 (16384) | 32768 / 32768 | +0 | 178304 | 1.18% | 1.486 | 53.193 | 15.772 | 7.950 |

#### Teste

| Grupo | n | inicial (acurácia / perda) | uniform (acurácia / perda) | adaptive (acurácia / perda) |
|---|---:|---:|---:|---:|
| compare:easy | 72 | 0.00% / 5.690 | 56.94% / 0.427 | 58.33% / 0.436 |
| compare:hard | 72 | 0.00% / 5.614 | 41.67% / 0.482 | 43.06% / 0.516 |
| compare:medium | 72 | 0.00% / 5.864 | 50.00% / 0.523 | 41.67% / 0.548 |
| reverse:easy | 72 | 0.00% / 5.724 | 0.00% / 1.870 | 0.00% / 1.890 |
| reverse:hard | 72 | 0.00% / 5.781 | 0.00% / 2.082 | 0.00% / 2.082 |
| reverse:medium | 72 | 0.00% / 5.804 | 0.00% / 2.019 | 0.00% / 2.103 |
| sum:easy | 72 | 0.00% / 5.767 | 0.00% / 1.738 | 0.00% / 1.803 |
| sum:hard | 72 | 0.00% / 5.772 | 0.00% / 1.750 | 0.00% / 1.879 |
| sum:medium | 72 | 0.00% / 5.742 | 0.00% / 1.764 | 0.00% / 1.811 |
| **Macro / perda global** | 648 | 0.00% / 5.763 | 16.51% / 1.697 | 15.90% / 1.747 |

#### Enunciados inéditos

| Grupo | n | inicial (acurácia / perda) | uniform (acurácia / perda) | adaptive (acurácia / perda) |
|---|---:|---:|---:|---:|
| compare:easy | 72 | 0.00% / 5.600 | 1.39% / 1.992 | 9.72% / 3.122 |
| compare:hard | 72 | 0.00% / 5.850 | 15.28% / 1.446 | 0.00% / 3.174 |
| compare:medium | 72 | 0.00% / 5.791 | 40.28% / 0.660 | 41.67% / 0.601 |
| reverse:easy | 72 | 0.00% / 5.961 | 0.00% / 4.374 | 0.00% / 3.899 |
| reverse:hard | 72 | 0.00% / 5.741 | 0.00% / 4.624 | 0.00% / 3.496 |
| reverse:medium | 72 | 0.00% / 5.829 | 0.00% / 4.394 | 0.00% / 3.015 |
| sum:easy | 72 | 0.00% / 5.886 | 0.00% / 2.209 | 0.00% / 2.734 |
| sum:hard | 72 | 0.00% / 5.931 | 0.00% / 3.576 | 0.00% / 3.552 |
| sum:medium | 72 | 0.00% / 5.962 | 0.00% / 5.141 | 0.00% / 3.269 |
| **Macro / perda global** | 648 | 0.00% / 5.848 | 6.33% / 3.780 | 5.71% / 3.203 |

A rejeição considera os candidatos de treino gerados dentro da partição. Tempos por política incluem o aquecimento compartilhado. Custos comuns, curvas de validação e amostragem constam em `results.json`.
