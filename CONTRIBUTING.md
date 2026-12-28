# Contribuir com o Synthesis

Use uma branch de trabalho e abra um pull request com a motivação, os arquivos alterados e os comandos realmente executados. Informe hardware e versões relevantes. Separe resultados medidos de propostas.

## Verificação local

Instale o ambiente do [README](README.md). A CI verifica o código com Ruff e pytest, treina a demonstração mínima e executa dois processos Gloo.

```bash
python -m pip check
ruff check .
ruff format --check .
python -m pytest -q
synthesis demo --config configs/ci.yaml --output runs/smoke
```

O teste opcional com PEFT usa pesos criados localmente. Para executá-lo, instale `python -m pip install -e ".[dev,lora]"` e repita os testes. Para modificar transporte ou treinamento distribuído, execute também o [teste com dois processos](docs/model.md).

## Critérios de revisão

- Para [adicionar tarefas](docs/data.md), inclua exemplos corretos e respostas erradas independentes do verificador, casos de borda e testes de invariância de partição entre paráfrases.
- Ao mudar o protocolo, registre sementes, orçamentos, regra de seleção e métrica antes da avaliação final. Teste que mudanças nos resultados de teste não alteram coleta ou seleção. Compare perda e acurácia por categoria.
- Preserve o modo offline sem chaves. Para integrações, use serviços simulados locais ou modelos construídos do zero nos testes.
- Não envie pesos, saídas de execuções, credenciais, informações pessoais nem textos sem autorização de redistribuição. Revise `git diff --cached` e inclua apenas os arquivos necessários. Contribua com código compatível com Apache-2.0.
- Atualize as duas versões do README quando mudar comandos públicos. Reproduza qualquer número novo em ambiente limpo e documente os limites da evidência.
- Os arquivos do pstack em `.cursor/` seguem a licença MIT do plugin. Não misture essa árvore com o código Apache-2.0 do experimento.
