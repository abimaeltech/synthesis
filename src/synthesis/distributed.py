"""torchrun lifecycle and per-rank selection for one device per process."""

import os

import torch
import torch.distributed as dist


def initialize(profile: str) -> None:
    if profile not in ("cpu", "single_gpu", "cluster"):
        raise ValueError("Escolha o perfil cpu, single_gpu ou cluster")
    if profile != "cluster":
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            raise ValueError("Use o perfil cluster com torchrun")
        if profile == "single_gpu" and not torch.cuda.is_available():
            raise ValueError("single_gpu requer CUDA. Use o perfil cpu nesta máquina")
        return
    if dist.is_initialized():
        return
    if not all(
        key in os.environ
        for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
    ):
        raise ValueError("Inicie o perfil cluster com torchrun --standalone --nproc-per-node=2")
    if torch.cuda.is_available():
        local = int(os.environ["LOCAL_RANK"])
        if local >= torch.cuda.device_count():
            raise ValueError("Use no máximo um processo por GPU visível")
        torch.cuda.set_device(local)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    else:
        dist.init_process_group("gloo")


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def is_main() -> bool:
    return rank() == 0


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def shutdown() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def device_for(profile: str) -> torch.device:
    initialize(profile)
    if profile == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda", torch.cuda.current_device())


def precision_for(device: torch.device, requested: str) -> str:
    if device.type == "cpu":
        if requested not in ("auto", "fp32"):
            raise ValueError("Em CPU use precisão auto ou fp32")
        return "fp32"
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if requested == "bf16" and not bf16:
        raise ValueError("BF16 indisponível nesta GPU. Use precisão auto")
    return ("bf16" if bf16 else "fp16") if requested == "auto" else requested
