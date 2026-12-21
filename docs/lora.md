# Ajuste supervisionado com LoRA

O comando `synthesis lora` ajusta um modelo causal local em um dispositivo. É uma etapa opcional, independente da comparação pareada entre políticas. Para medir o efeito da geração de dados no protocolo de referência, use `synthesis compare`.

## Primeira execução em uma GPU

1. Em ambiente com PyTorch habilitado para CUDA, instale os extras com `python -m pip install -e ".[dev,lora]"`.
2. Disponha de uma cópia autorizada de um modelo causal compatível com [Transformers](https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/model) em `models/base`, com pesos safetensors, `config.json` e tokenizador com EOS. O carregamento é local e não habilita código remoto. Comece com um modelo pequeno, de até cerca de 1 bilhão de parâmetros, e tokenizador rápido autocontido.
3. Confira [lora.yaml](../configs/lora.yaml). Troque `target_modules` conforme os nomes das projeções da arquitetura. O exemplo usa `q_proj` e `v_proj`. Valide a licença da base e dos dados. Encerre o servidor do professor se ele ocupar a GPU.
4. Escolha o JSONL interno de treino já aprovado, como `examples/demo.jsonl` ou `runs/variations/approved.jsonl`.

```bash
synthesis doctor
synthesis lora --config configs/lora.yaml --input examples/demo.jsonl --output runs/lora
```

O perfil inicial para ensaio em uma RTX 3090 de 24 GB combina uma sequência por microlote, oito microlotes por atualização, janela de 256 tokens, posto 8 e recomputação de ativações. A memória efetiva depende do modelo, vocabulário e kernels. A configuração não foi medida nessa placa. Reduza a janela sem cortar alvos ou use uma base menor se faltar memória. A precisão `auto` seleciona BF16 nativo quando disponível em CUDA, FP16 com escalonamento de gradientes nas demais GPUs CUDA e FP32 em CPU. Veja o [guia de precisão mista do PyTorch](https://docs.pytorch.org/docs/stable/amp.html).

## Convenções de treino

O formato é BOS quando disponível, pergunta seguida de quebra de linha, resposta e EOS. Pergunta e resposta são tokenizadas separadamente para fixar a fronteira. A rotina descarta a perda do prefixo e do preenchimento via `-100`, recusa respostas com tokens desconhecidos ou sequências acima do limite e pondera as perdas dos microlotes pelo número real de tokens supervisionados. A última atualização da época pode ter menos exemplos. AdamW usa taxa constante e norma máxima do gradiente de 1. A implementação treina apenas os parâmetros do adaptador [LoRA do PEFT](https://huggingface.co/docs/peft/package_reference/lora).

`manifest.json` contém configuração, hashes de dados e arquivos da base, versões, ambiente e número de parâmetros treináveis. `results.json` contém passos, tokens supervisionados, precisão e perda da última atualização. Essa perda não estima generalização. `adapter/` guarda o adaptador e o tokenizador. Para usá-lo com a mesma base, carregue a base local com `AutoModelForCausalLM.from_pretrained` e aplique `PeftModel.from_pretrained(base, "runs/lora/adapter", local_files_only=True)`. A CLI `predict` do experimento de referência usa o Transformer próprio.

## Retomada e validação

O checkpoint atômico `state.pt` armazena o adaptador, otimizador, escala, estados aleatórios e passo global. A ordem dos dados é reconstruída pela semente e época. O limite de tempo por invocação considera o laço de treino e é verificado entre atualizações. Para retomar após um checkpoint, use

```bash
synthesis lora --config configs/lora.yaml --input examples/demo.jsonl --output runs/lora --resume
```

A retomada exige configuração, dados, base, código do treinador, precisão e dependências compatíveis. Use apenas checkpoints próprios. Em interrupção antes do primeiro checkpoint, recomece em outro diretório. Os valores podem divergir entre dispositivos.

Para verificar o caminho completo sem baixar pesos, rode `python -m pytest -q tests/test_lora.py` com os extras instalados. O teste gera localmente uma pequena Llama aleatória e um vocabulário, treina o adaptador em CPU, interrompe após uma atualização e compara todos os tensores finais com a execução contínua. Esse teste não mede capacidade linguística ou desempenho em CUDA.
