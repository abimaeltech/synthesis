"""Token-weighted loss, unweighted macro accuracy and paired differences."""

from pathlib import Path
from statistics import mean, stdev

from .io import save_json


def summarize(groups: dict) -> dict:
    if not groups or any(g["n"] <= 0 or g["tokens"] <= 0 for g in groups.values()):
        raise ValueError("A avaliação precisa de exemplos com alvos em cada categoria.")
    rows = {k: {**g, "accuracy": g["correct"] / g["n"]} for k, g in sorted(groups.items())}
    tokens = sum(g["tokens"] for g in rows.values())
    return {
        "n": sum(g["n"] for g in rows.values()),
        "macro": mean(g["accuracy"] for g in rows.values()),
        "tokens": tokens,
        "loss": sum(g["loss"] * g["tokens"] for g in rows.values()) / tokens,
        "groups": rows,
    }


def _distribution(values: list[float]) -> dict:
    return {
        "mean": mean(values),
        "sd": stdev(values) if len(values) > 1 else None,
        "values": values,
    }


def paired(runs: list[dict], split: str) -> dict:
    pairs = [r["policies"] for r in runs]
    groups = runs[0]["initial"][split]["groups"]

    def delta(pair, key=None):
        a = pair["adaptive"][split]
        u = pair["uniform"][split]
        if key is None:
            return 100 * (a["macro"] - u["macro"])
        return 100 * (a["groups"][key]["accuracy"] - u["groups"][key]["accuracy"])

    return {
        "delta_pp": _distribution([delta(p) for p in pairs]),
        "groups_delta_pp": {key: _distribution([delta(p, key) for p in pairs]) for key in groups},
        **{
            arm: _distribution([100 * p[arm][split]["macro"] for p in pairs])
            for arm in ("adaptive", "uniform")
        },
    }


def render(output: Path, runs: list[dict], comparison: bool) -> dict:
    paired_stats = {s: paired(runs, s) for s in ("test", "novel")} if comparison else {}
    results = {"runs": runs, "paired": paired_stats}
    lines = [
        "# Synthesis",
        "",
        "Demonstração com uma semente. Não permite inferência estatística."
        if len(runs) == 1
        else f"{len(runs)} sementes. A dispersão é o desvio padrão amostral entre sementes.",
        "",
        "Acurácia macro por tarefa e dificuldade. Perda em nats por token supervisionado. "
        "Os dois formatos de teste reutilizam os mesmos grupos e devem ser analisados separadamente.",
        "",
    ]
    for split, summary in paired_stats.items():
        d = summary["delta_pp"]
        sd = "indisponível" if d["sd"] is None else f"{d['sd']:.3f} pp"
        lines.extend(
            [f"**{split}** · adaptativa menos uniforme = {d['mean']:+.3f} pp (DP {sd}).", ""]
        )
    for r in runs:
        arms = r["policies"]
        memory = (
            f"RSS máximo de {r['peak_rss_mib']} MiB"
            if r["peak_rss_mib"] is not None
            else "RSS indisponível"
        )
        if r["peak_cuda_mib"] is not None:
            memory += f" · GPU {r['peak_cuda_mib']} MiB"
        lines += [
            f"## Semente {r['seed']}",
            "",
            f"{r['parameters']:,} parâmetros · contexto {r['context']} · "
            f"{memory} no processo principal · parada por {r['stop']}.",
            "",
            "| Política | Rodada (tokens até a seleção) | Tokens alvo / previstos | Desvio | Entrada | "
            "Rejeição | Geração (s) | Treino (s) | Validação (s) | Testes (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, a in arms.items():
            lines.append(
                f"| {name} | {a['selected_round']} ({a['selected_tokens']}) | {a['tokens']} / {a['budget']} | "
                f"{a['deviation']:+d} | {a['input_tokens']} | {a['rejection_rate']:.2%} | "
                f"{a['generation_s']:.3f} | {a['train_s']:.3f} | {a['validation_s']:.3f} | "
                f"{a['test_s']:.3f} |"
            )
        for split, title in (("test", "Teste"), ("novel", "Enunciados inéditos")):
            models = {"inicial": r["initial"], **arms}
            lines += [
                "",
                f"### {title}",
                "",
                "| Grupo | n | "
                + " | ".join(f"{name} (acurácia / perda)" for name in models)
                + " |",
                "|---|---:|" + "---:|" * len(models),
            ]
            for k, g in r["initial"][split]["groups"].items():
                cells = [m[split]["groups"][k] for m in models.values()]
                lines.append(
                    f"| {k} | {g['n']} | "
                    + " | ".join(f"{v['accuracy']:.2%} / {v['loss']:.3f}" for v in cells)
                    + " |"
                )
            lines.append(
                f"| **Macro / perda global** | {r['initial'][split]['n']} | "
                + " | ".join(
                    f"{m[split]['macro']:.2%} / {m[split]['loss']:.3f}" for m in models.values()
                )
                + " |"
            )
        lines += [
            "",
            "A rejeição considera os candidatos de treino gerados dentro da partição. "
            "Tempos por política incluem o aquecimento compartilhado. "
            "Custos comuns, curvas de validação e amostragem constam em `results.json`.",
            "",
        ]
    save_json(output / "results.json", results)
    (output / "report.md").write_text("\n".join(lines), encoding="utf8")
    return results
