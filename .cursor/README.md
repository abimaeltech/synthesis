# pstack neste repositório

Este diretório adiciona o plugin [pstack](https://github.com/cursor/plugins/tree/main/pstack) (`cursor/plugins`, versão 0.15.51) ao Synthesis, sem alterar o código Python do experimento.

## Layout

| Caminho | Função |
| --- | --- |
| `.cursor/plugins/pstack/` | Cópia fiel do pacote upstream: manifesto, skills, agents, docs, automações, assets e licença MIT |
| `.cursor/skills/pstack/` | Skills que o Cursor carrega no projeto. Os diretórios irmãos preservam os caminhos relativos `../<skill>/SKILL.md` usados por `poteto-mode` |
| `.cursor/agents/` | Subagentes `poteto-agent` e `comment-sicko` |
| `.cursor/plugins/PSTACK_SOURCE.txt` | Commit, versão e licença da origem |

O pstack 0.15.51 não inclui rules, commands nem hooks. O `/setup-pstack` grava a escolha de modelos em `~/.cursor/rules/pstack-models.mdc`, fora deste repositório.

A automação Benny permanece inativa em `.cursor/plugins/pstack/automations/benny/`. Ela só entra em uso se alguém seguir `FOR_AGENTS.md`.

## Como começar

1. Abra o Synthesis no Cursor.
2. Execute `/setup-pstack`, escolha o orçamento de raciocínio e os modelos.
3. Use `/poteto-mode` no início de uma tarefa que exija rigor.

Se o plugin pstack já estiver instalado pela marketplace, desative uma das cópias para evitar skills duplicadas.

Os arquivos do pstack usam a [licença MIT](plugins/pstack/LICENSE). O restante do Synthesis continua em Apache-2.0.
