"""Память GPU: веса модели и KV-кэш.

Веса: число параметров × байт на параметр (зависит от квантизации).
KV-кэш: для каждого токена в контексте каждый слой хранит ключи и значения
по всем KV heads: 2 × слои × KV heads × head dim × байт на значение.
Grouped-query attention (KV heads меньше, чем attention heads) сокращает KV-кэш
в разы, поэтому считать надо по KV heads, а не по attention heads.
"""
from __future__ import annotations

import math

from .catalog import BYTES_PER_PARAM, KV_BYTES, QUANT_OVERHEAD, Model

GB = 1e9
VRAM_UTILIZATION = 0.90     # доля памяти, которую отдаёт движку инференса (как gpu_memory_utilization в vLLM)
RUNTIME_RESERVE_GB = 1.5    # на каждый GPU: CUDA-контекст, активации, буферы


def weights_gb(model: Model, quant: str) -> float:
    return model.params_b * BYTES_PER_PARAM[quant] * QUANT_OVERHEAD.get(quant, 1.0)


def round_half_up(x: float) -> int:
    """Округление половины вверх, как Math.round в веб-версии.

    Встроенный round() округляет половину к чётному (round(11878.5) = 11878), а Math.round вверх (11879),
    поэтому Python и страница расходились на 1 байт KV-кэша на токен.
    """
    return math.floor(x + 0.5)


def kv_bytes_per_token(model: Model, kv_dtype: str) -> int:
    if model.kv_bytes_per_token_fp16:   # MLA и сжатое внимание: размер задан явно
        return round_half_up(model.kv_bytes_per_token_fp16 * KV_BYTES[kv_dtype] / 2)
    return 2 * model.layers * model.kv_heads * model.head_dim * KV_BYTES[kv_dtype]


def kv_gb_per_sequence(model: Model, kv_dtype: str, tokens: int) -> float:
    return kv_bytes_per_token(model, kv_dtype) * tokens / GB


def kv_capacity_gb(model: Model, quant: str, vram_gb: float, tp: int) -> float:
    """Память под KV-кэш на одну реплику из tp GPU после размещения весов."""
    return tp * (vram_gb * VRAM_UTILIZATION - RUNTIME_RESERVE_GB) - weights_gb(model, quant)
