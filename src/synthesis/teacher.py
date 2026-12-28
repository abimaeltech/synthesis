"""Bounded chat-completions client. Treat all responses as untrusted data."""

import hashlib
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass
from functools import partial
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from pathlib import Path
from threading import Timer
from urllib.parse import SplitResult, urlsplit

from .data import Record, derived, read_records, validate, variants
from .io import digest, read_yaml, save_json
from .storage import save_dataset


@dataclass(frozen=True)
class TeacherConfig:
    endpoint: str
    model: str
    revision: str
    license: str
    temperature: float = 0.2
    max_tokens: int = 96
    seed: int = 42
    concurrency: int = 2
    attempts: int = 3
    timeout_seconds: float = 15
    max_seconds: float = 300
    max_examples: int = 256
    threshold: float = 0.95

    def __post_init__(self):
        for key in ("endpoint", "model", "revision", "license"):
            v = getattr(self, key)
            if not isinstance(v, str) or not v.strip() or len(v.encode()) > 256:
                raise ValueError(f"{key} inválido no YAML do professor")
        for key, low, high in (
            ("max_tokens", 1, 1024),
            ("seed", 0, 2**31 - 1),
            ("concurrency", 1, 32),
            ("attempts", 1, 8),
            ("max_examples", 1, 10000),
        ):
            v = getattr(self, key)
            if type(v) is not int or not low <= v <= high:
                raise ValueError(f"{key} deve ser inteiro de {low} a {high}")
        for key, low, high in (
            ("timeout_seconds", 0.01, 300),
            ("max_seconds", 0.01, 86400),
            ("threshold", 0.01, 1),
            ("temperature", 0, 2),
        ):
            v = getattr(self, key)
            if type(v) not in (int, float) or not low <= v <= high:
                raise ValueError(f"{key} deve estar entre {low} e {high}")


def _endpoint(endpoint: str, allow_external: bool) -> tuple[SplitResult, bool]:
    url = urlsplit(endpoint)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or url.port == 0
        or not url.path.endswith("/chat/completions")
    ):
        raise ValueError("Informe URL HTTP(S) de chat/completions sem credenciais nem parâmetros")
    remote = url.hostname not in {"localhost", "127.0.0.1", "::1"}
    if remote and (not allow_external or url.scheme != "https"):
        raise ValueError("Professor externo exige HTTPS e --allow-external")
    return url, remote


def _body(seed: Record, cfg: TeacherConfig, mode: str) -> dict:
    # Send only canonical task data. Never send record metadata, IDs or gold answers.
    data: dict = {"task": seed.task, "operands": seed.operands}
    if mode == "distill":
        data["prompt"] = seed.prompt
        instruction = 'Resolva o enunciado. Responda apenas em JSON {"answer":"..."}'
    else:
        data["allowed"] = [p for p in variants(seed) if p != seed.prompt]
        if mode == "vary":
            data["prompt"] = seed.prompt
            instruction = 'Parafraseie o enunciado. Responda apenas em JSON {"prompt":"..."}'
        else:
            instruction = (
                "Crie e resolva uma instrução com os operandos dados. "
                'Responda apenas em JSON {"prompt":"...", "answer":"..."}'
            )
        instruction += ". Use exatamente uma das alternativas de allowed como prompt"
    return {
        "model": cfg.model,
        "max_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
        "seed": cfg.seed,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": instruction + ". Preserve zeros. Para compare use <, = ou >.",
            },
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ],
    }


class _RequestError(Exception):
    def __init__(self, reason: str, retry: bool = False):
        super().__init__(reason)
        self.retry = retry


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Chaves JSON repetidas")
    return result


def _post(url: SplitResult, body: dict, timeout: float) -> dict:
    # No redirects, ambient proxies, URL credentials or provider SDK fallback.
    client = HTTPSConnection if url.scheme == "https" else HTTPConnection
    host = "127.0.0.1" if url.hostname == "localhost" else url.hostname
    conn = client(host, url.port or client.default_port, timeout=timeout)
    start = time.monotonic()
    timer = None
    try:
        conn.connect()
        # The standard socket timeout alone does not limit a slow trickle of bytes.
        stream = conn.sock

        def interrupt():
            with suppress(OSError):
                stream.shutdown(socket.SHUT_RDWR)

        timer = Timer(max(0.0, timeout - (time.monotonic() - start)), interrupt)
        timer.start()
        conn.request(
            "POST", url.path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise _RequestError(
                    f"http_{response.status}",
                    response.status in (408, 429) or response.status >= 500,
                )
            raw = response.read(65537)
    finally:
        if timer:
            timer.cancel()
        conn.close()
    if len(raw) > 65536:
        raise _RequestError("response_too_large")
    try:
        result = json.loads(raw, object_pairs_hook=_unique)
        content = result["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError
        content.encode("utf-8")
    except (ValueError, KeyError, IndexError, TypeError, RecursionError) as e:
        raise _RequestError("invalid_envelope") from e
    usage = result.get("usage")
    keys = ("prompt_tokens", "completion_tokens")
    if isinstance(usage, dict) and all(
        type(usage.get(k)) is int and 0 <= usage[k] <= 2**31 for k in keys
    ):
        usage = {k: usage[k] for k in keys}
    else:
        usage = None
    return {"content": content, "usage": usage}


def _cached(path: Path) -> dict | None:
    # Unreadable or off-schema files are misses so a later run can overwrite them.
    try:
        result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(result, dict) or "usage" not in result:
        return None
    content, usage = result.get("content"), result["usage"]
    if not isinstance(content, str):
        return None
    try:
        content.encode("utf-8")
    except UnicodeEncodeError:
        return None
    if usage is None:
        return {"content": content, "usage": None}
    keys = ("prompt_tokens", "completion_tokens")
    if isinstance(usage, dict) and all(
        type(usage.get(k)) is int and 0 <= usage[k] <= 2**31 for k in keys
    ):
        return {"content": content, "usage": {k: usage[k] for k in keys}}
    return None


def _query(
    seed: Record, *, cfg: TeacherConfig, mode: str, cache: Path, url: SplitResult, deadline: float
) -> tuple[dict, int]:
    body = _body(seed, cfg, mode)
    key = json.dumps([asdict(cfg), body], sort_keys=True).encode()
    path = cache / (hashlib.sha256(key).hexdigest() + ".json")
    cached = _cached(path)
    if cached is not None:
        return cached, 0
    attempts = 0
    for _ in range(cfg.attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {"error": "time_budget"}, attempts
        attempts += 1
        try:
            result = _post(url, body, min(remaining, cfg.timeout_seconds))
        except _RequestError as e:
            error = str(e)
            if not e.retry:
                break
        except (OSError, HTTPException):
            error = "transport_error"
        else:
            save_json(path, result)
            return result, attempts
        if attempts < cfg.attempts:
            time.sleep(min(0.1 * 2 ** (attempts - 1), max(0.0, deadline - time.monotonic())))
    return {"error": error}, attempts


def _candidate(seed: Record, cfg: TeacherConfig, mode: str, content: str) -> Record:
    data = json.loads(content, object_pairs_hook=_unique)
    fields = {"instruct": {"prompt", "answer"}, "vary": {"prompt"}, "distill": {"answer"}}
    if (
        not isinstance(data, dict)
        or data.keys() != fields[mode]
        or any(not isinstance(v, str) or not v.strip() for v in data.values())
    ):
        raise ValueError("invalid_fields")
    prompt = data.get("prompt", seed.prompt)
    answer = data.get("answer", seed.answer)
    prompt.encode("utf-8")
    answer.encode("utf-8")
    return derived(
        seed,
        prompt,
        answer,
        model=cfg.model,
        revision=cfg.revision,
        seed=cfg.seed,
        sampling={"temperature": cfg.temperature, "max_tokens": cfg.max_tokens, "mode": mode},
        license=cfg.license,
    )


def run_teacher(
    config: str | Path,
    input_path: str | Path,
    output: str | Path,
    *,
    mode: str = "vary",
    allow_external: bool = False,
    seen: str | Path | None = None,
) -> dict:
    """Generate one candidate per seed in input order, reusing completed requests."""
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        raise ValueError("Execute o professor uma vez por fragmento, sem torchrun")
    if mode not in ("instruct", "vary", "distill"):
        raise ValueError("Modo do professor deve ser instruct, vary ou distill")
    try:
        cfg = TeacherConfig(**read_yaml(Path(config)))
    except TypeError as e:
        raise ValueError("Confira campos em configs/teacher.yaml") from e
    url, remote = _endpoint(cfg.endpoint, allow_external)
    seeds = read_records(Path(input_path))
    history = read_records(Path(seen)) if seen else []
    if not 1 <= len(seeds) <= cfg.max_examples:
        raise ValueError(f"Use fragmentos com 1 a {cfg.max_examples} sementes")
    if any(s.split != "train" for s in seeds):
        raise ValueError("O professor só aceita sementes de treino")
    if remote and any(
        s.origin != "rules"
        or s.license != "Apache-2.0"
        or s.generator_version != "rules-v1"
        or s.lineage
        or s.task not in ("sum", "compare", "reverse")
        or s.prompt not in variants(s)
        for s in seeds
    ):
        raise ValueError("Tráfego externo só admite sementes públicas das regras de demonstração")

    out = Path(output)
    targets = {
        (out / name).resolve()
        for name in ("approved.jsonl", "rejected.jsonl", "review.jsonl", "stats.json")
    }
    if any(Path(p).resolve() in targets for p in (input_path, config, seen) if p):
        raise ValueError("Escolha outro diretório de saída para preservar a entrada")
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    query = partial(
        _query, cfg=cfg, mode=mode, cache=cache, url=url, deadline=start + cfg.max_seconds
    )
    candidates, invalid = [], []
    stats = dict(
        mode=mode,
        requested=len(seeds),
        attempts=0,
        cache_hits=0,
        prompt_tokens=0,
        completion_tokens=0,
        usage_missing=0,
    )
    with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
        for seed, (result, attempts) in zip(seeds, pool.map(query, seeds), strict=True):
            stats["attempts"] += attempts
            if "error" in result:
                invalid.append({"seed_id": seed.id, "reasons": [result["error"]]})
                continue
            if attempts == 0:
                stats["cache_hits"] += 1
            elif result["usage"] is None:
                stats["usage_missing"] += 1
            else:
                for key in ("prompt_tokens", "completion_tokens"):
                    stats[key] += result["usage"][key]
            try:
                candidates.append(_candidate(seed, cfg, mode, result["content"]).to_dict())
            except (ValueError, RecursionError):
                invalid.append(
                    {
                        "seed_id": seed.id,
                        "content": result["content"],
                        "reasons": ["invalid_content"],
                    }
                )

    checking = time.monotonic()
    if mode != "distill":
        history.extend(seeds)
    accepted, rejected, filters = validate(candidates, seen=history, threshold=cfg.threshold)
    stats.update(
        approved=len(accepted),
        deficit=len(seeds) - len(accepted),
        filters={
            "response": {"before": len(seeds), "after": len(candidates)},
            **filters["filters"],
        },
        invalid_responses=len(invalid),
        generation_seconds=checking - start,
        validation_seconds=time.monotonic() - checking,
    )
    for row in invalid:
        row["status"] = "rejected"
    save_dataset(
        out,
        accepted,
        invalid + rejected,
        {
            **stats,
            "config": asdict(cfg),
            "input_sha256": digest(Path(input_path)),
            "seen_sha256": digest(Path(seen)) if seen else None,
        },
    )
    if stats["deficit"]:
        raise RuntimeError(
            f"Déficit de {stats['deficit']} exemplo(s). Verifique {out / 'rejected.jsonl'}"
        )
    return stats
