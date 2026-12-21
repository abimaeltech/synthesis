"""Command line interface to the complete experiment and each individual step."""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

from .data import CATEGORIES, export_messages, generate_shards, read_records, validate_file
from .io import digest, environment, save_json
from .options import POLICIES, PROFILES
from .report import summarize


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="synthesis", description="Experimentos com dados sintéticos"
    )
    commands = root.add_subparsers(required=True, dest="action")
    commands.add_parser("doctor", help="exibir capacidades e versões locais")
    for name, help_text in (
        ("demo", "treinar e avaliar uma política"),
        ("compare", "comparar políticas com sementes pareadas"),
        ("train", "treinar com JSONL aprovado"),
        ("resume", "retomar uma execução"),
        ("predict", "gerar resposta do checkpoint escolhido"),
        ("evaluate", "avaliar um checkpoint congelado"),
        ("generate", "gerar fragmentos locais ou continuar geração"),
        ("validate", "auditar JSONL do Synthesis"),
        ("import", "importar dados próprios com origem"),
        ("export", "exportar mensagens para SFT"),
        ("teacher", "gerar exemplos com um professor"),
        ("lora", "ajustar modelo local com PEFT"),
    ):
        p = commands.add_parser(name, help=help_text, description=help_text)
        if name in ("predict", "resume", "evaluate"):
            p.add_argument("--run", type=Path, required=True)
        if name not in ("predict", "resume"):
            p.add_argument("--output", type=Path, required=name != "evaluate")
        if name in ("train", "validate", "import", "export", "teacher", "lora", "evaluate"):
            p.add_argument("--input", type=Path, required=True)
        if name in ("demo", "compare", "train", "resume", "teacher", "lora"):
            p.add_argument("--config", type=Path, required=name in ("compare", "teacher", "lora"))
        if name in ("demo", "compare", "train"):
            p.add_argument("--profile", choices=PROFILES)
        if name in ("demo", "train", "generate"):
            p.add_argument("--seed", type=int, default=42 if name == "generate" else None)
        if name in ("validate", "import", "teacher"):
            p.add_argument("--seen", type=Path, help="histórico aprovado para detectar duplicatas")
        if name in ("validate", "import", "generate"):
            p.add_argument("--threshold", type=float, default=0.95)
        if name == "generate":
            p.add_argument("--split", choices=("train", "validation", "test"), default="train")
            p.add_argument("--per-group", type=int, default=16)
            p.add_argument("--novel", action="store_true")
            p.add_argument("--shard-size", type=int, default=128)
            p.add_argument("--max-attempts", type=int, default=100)
        if name == "import":
            p.add_argument("--origin", required=True)
            p.add_argument("--license", default="private")
        if name == "predict":
            p.add_argument("--prompt", required=True)
        if name == "evaluate":
            p.add_argument("--split", choices=("validation", "test"), default="test")
        if name == "demo":
            p.add_argument("--policy", choices=POLICIES)
        if name == "teacher":
            p.add_argument("--mode", choices=("instruct", "vary", "distill"), default="vary")
            p.add_argument("--allow-external", action="store_true")
        if name == "lora":
            p.add_argument("--resume", action="store_true")
    return root


def _evaluate(args) -> dict:
    from .model import Engine

    rows = read_records(args.input)
    if not rows or any(row.split != args.split for row in rows):
        raise ValueError(f"Use somente registros aprovados da partição {args.split}.")
    path = args.run / "best.pt"
    engine = Engine.from_checkpoint(path)
    scores = summarize(engine.evaluate(rows))
    scores.update(
        input_sha256=digest(args.input),
        checkpoint_sha256=digest(path),
        origins=sorted({r.origin for r in rows}),
        split=args.split,
    )
    if args.output:
        if args.output.exists():
            raise ValueError("Escolha um novo arquivo JSON para a avaliação externa.")
        save_json(args.output, scores)
    return scores


def _run_job(args):
    from .config import load_config
    from .experiment import execute

    if args.action == "resume":
        directory = args.run
        cfg = load_config(args.config) if args.config else None
    else:
        directory = args.output
        seed = getattr(args, "seed", None)
        cfg = load_config(
            args.config,
            profile=args.profile,
            policy=getattr(args, "policy", None),
            seeds=[seed] if seed is not None else None,
        )
    result = execute(directory, args.action, cfg, getattr(args, "input", None))
    if "runs" not in result:
        return result
    return {
        "report": str(directory / "report.md"),
        "seeds": [
            {
                "seed": r["seed"],
                "initial_macro": r["initial"]["test"]["macro"],
                **{
                    arm: {
                        "test_macro": a["test"]["macro"],
                        "tokens": a["tokens"],
                        "loss": a["test"]["loss"],
                    }
                    for arm, a in r["policies"].items()
                },
            }
            for r in result["runs"]
        ],
        "delta_pp": result["paired"].get("test", {}).get("delta_pp"),
    }


def dispatch(args):
    name = args.action
    if name == "doctor":
        import torch

        env = environment()
        return {
            k: env[k]
            for k in ("python", "platform", "architecture", "cpu_count", "gpu", "dependencies")
        } | {
            "cuda_available": torch.cuda.is_available(),
            "gloo": torch.distributed.is_gloo_available(),
            "nccl": torch.distributed.is_nccl_available(),
        }
    if name in ("train", "resume", "demo", "compare"):
        return _run_job(args)
    if name == "predict":
        from .model import Engine

        return {"answer": Engine.from_checkpoint(args.run / "best.pt").predict(args.prompt)}
    if name == "evaluate":
        return _evaluate(args)
    if name == "generate":
        if args.per_group <= 0:
            raise ValueError("--per-group deve ser positivo.")
        return generate_shards(
            args.output,
            dict.fromkeys(CATEGORIES, args.per_group),
            args.split,
            args.seed,
            shard_size=args.shard_size,
            novel=args.novel,
            max_attempts=args.max_attempts,
            threshold=args.threshold,
        )
    if name in ("validate", "import"):
        if args.seen and args.seen.resolve() in {
            (args.output / file).resolve()
            for file in ("approved.jsonl", "rejected.jsonl", "review.jsonl", "stats.json")
        }:
            raise ValueError("Escolha outra pasta para preservar o histórico de --seen.")
        stats = validate_file(
            args.input,
            args.output,
            origin=getattr(args, "origin", None),
            license=getattr(args, "license", "private"),
            seen=read_records(args.seen) if args.seen else [],
            threshold=args.threshold,
        )
        if stats["rejected"] or not stats["accepted"]:
            raise ValueError(
                f"Aprovados: {stats['accepted']}, rejeitados ou em revisão: {stats['rejected']}. Consulte {args.output / 'stats.json'}."
            )
        return stats
    if name == "export":
        return {"exported": export_messages(args.input, args.output)}
    if name == "teacher":
        from .teacher import run_teacher

        return run_teacher(
            args.config,
            args.input,
            args.output,
            mode=args.mode,
            allow_external=args.allow_external,
            seen=args.seen,
        )
    if name == "lora":
        from .lora import run_lora

        return run_lora(args.config, args.input, args.output, resume=args.resume)
    raise ValueError("Comando desconhecido.")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
        if os.environ.get("RANK", "0") == "0":
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        EOFError,
        pickle.UnpicklingError,
    ) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        hint = "Repita o comando para continuar."
        if args.action in ("train", "demo", "compare", "resume"):
            hint = "Para continuar o treino use synthesis resume --run PASTA."
        elif args.action == "lora":
            hint = "Se houver state.pt, repita o comando com --resume."
        print(f"Interrompido. {hint}", file=sys.stderr)
        return 130
