#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Juan Carlo Sagre 2026
# Apache License
"""Gutenberg Chaotic Primordial Unified SSM v0.4.0 — Pure-SSM Multimodal Engine.

Unifies:
  1. Gutenberg Chaotic Primordial (Text & Math Selective Diagonal SSM + Gated Delta-Rule
     Associative Memory + BPE/Byte Tokenizers + LoRA + Progressive Lateral Isolation).
  2. Gutenberg Chaos Diffusion v0.01 / U-DiS v1.17 (2D Image & 3D Video Symmetric U-DiS
     with 4-Way CrossScan2D, Multi-Scale Vision-Mamba SSM, Rectified Flow & Heun Sampler,
     and Cold-Start Mixed-Bucket Latent Bootstrap).
  3. U-DiS 1D Audio Engine (Bidirectional Selective SSM for Mel-Spectrogram / Audio Latents).

Design Constraints:
  - 100% Pure SSM (Zero Softmax / Quadratic Attention layers).
  - Default 500-token context window (seq_len=500) with exact arbitrary-length chunked scans.
  - CPU-model-aware thread resolver capped at <= 4 threads by default (adjustable via --threads).
  - Self-contained, cold-start ready, and verified via built-in --mode self-test.

Author: Juan Carlo Sagre
License: Apache-2.0
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import heapq
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint


ARCHITECTURE_NAME = "Gutenberg Chaotic Primordial Unified SSM"
ARCHITECTURE_VERSION = "0.4.0"
COMPATIBLE_VERSION_PREFIXES = ("0.3.", "0.4.")
CHECKPOINT_SCHEMA_VERSION = 4
ADAPTER_SCHEMA_VERSION = 1
DATASET_CACHE_SCHEMA_VERSION = 4
CHECKPOINT_NAME_PATTERN = re.compile(r"^Test(\d+)$")
ADAPTER_NAME_PATTERN = re.compile(r"^Adapter(\d+)$")

DEFAULT_SEQ_LEN = 500
DEFAULT_MAX_AUTO_THREADS = 4

PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
DELIM_TOKEN_ID = 3
SPECIAL_TOKENS = 4
BYTE_VOCAB_SIZE = SPECIAL_TOKENS + 256  # 260
DEFAULT_BPE_VOCAB_SIZE = 2048

# Keeps multi-letter words/punctuation grouped while keeping digits 0-9 atomic
# so carry/borrow math aligns digit-for-digit.
_BPE_PRETOKEN_RE = re.compile(r" ?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+|\s+")

_CHUNK_SCAN_BUFFER_CACHE: dict[
    tuple[int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _get_chunk_scan_buffers(
    c_len: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cache static triangular masks and identity matrices across steps and layers."""
    key = (c_len, str(device), dtype)
    cached = _CHUNK_SCAN_BUFFER_CACHE.get(key)
    if cached is not None:
        return cached
    strict_tril_bool = torch.tril(
        torch.ones((c_len, c_len), device=device, dtype=torch.bool),
        diagonal=-1,
    )
    strict_tril_float = strict_tril_bool.to(dtype=dtype)
    eye = torch.eye(c_len, device=device, dtype=dtype).view(1, 1, c_len, c_len)
    buffers = (strict_tril_bool, strict_tril_float, eye)
    _CHUNK_SCAN_BUFFER_CACHE[key] = buffers
    return buffers


# ==========================================================================
# CPU MODEL DETECTION & THREAD SCHEDULING (DEFAULT <= 4 THREADS, ADJUSTABLE)
# ==========================================================================
def detect_cpu_model() -> str:
    """Best-effort CPU model string across Windows, Linux, and macOS."""
    cpu_name = platform.processor().strip()
    sys_name = platform.system()
    try:
        if sys_name == "Linux" and Path("/proc/cpuinfo").is_file():
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    cpu_name = line.split(":", 1)[1].strip()
                    break
        elif sys_name == "Windows":
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "name"], stderr=subprocess.DEVNULL, text=True
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip() and ln.strip().lower() != "name"]
            if lines:
                cpu_name = lines[0]
        elif sys_name == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], stderr=subprocess.DEVNULL, text=True
            ).strip()
            if out:
                cpu_name = out
    except Exception:
        pass
    return cpu_name or "Generic CPU"


def resolve_threads(requested_threads: int = 0, max_auto_threads: int = DEFAULT_MAX_AUTO_THREADS) -> int:
    """Resolve PyTorch CPU threads: auto-scales to CPU model while capping at <= 4 threads."""
    if requested_threads < 0:
        raise ValueError("--threads must be >= 0 (0 = auto-detect based on CPU model, capped at <= 4)")
    if max_auto_threads < 1:
        raise ValueError("--max-auto-threads must be >= 1")
    if requested_threads > 0:
        return int(requested_threads)

    logical = os.cpu_count() or 2
    physical_est = max(1, logical // 2)
    cpu_model = detect_cpu_model().lower()

    # Low-power SBC / ARM / RISC-V / dual-core mobile chips stay at 2 threads;
    # desktop/laptop multi-core CPUs (e.g. Ryzen 5 4600G) default to min(4, physical_est).
    if any(tag in cpu_model for tag in ("raspberry", "cortex-a", "riscv", "atom", "celeron")):
        auto_threads = min(2, physical_est)
    else:
        auto_threads = min(max_auto_threads, physical_est)
    return max(1, auto_threads)


def configure_cpu_runtime(requested_threads: int = 0, max_auto_threads: int = DEFAULT_MAX_AUTO_THREADS) -> dict[str, Any]:
    """Configure thread counts and denormal flushing for low-RAM CPU execution."""
    threads = resolve_threads(requested_threads, max_auto_threads=max_auto_threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))
    torch.set_flush_denormal(True)
    torch.set_num_threads(threads)
    return {
        "cpu_model": detect_cpu_model(),
        "logical_cores": os.cpu_count() or 1,
        "active_threads": threads,
        "auto_capped": requested_threads == 0,
    }


# ==========================================================================
# CONFIGURATION DATACLASSES (100% PURE SSM — ZERO ATTENTION)
# ==========================================================================
MATH_DOMAIN_PREFIXES: tuple[str, ...] = (
    "Add:",
    "Sub:",
    "Mul:",
    "Base10:",
    "PreAlg:",
    "Alg:",
    "Geom:",
    "Trig:",
    "Calc:",
)


@dataclass(frozen=True)
class ModelConfig:
    """Serializable Pure-SSM language & reasoning configuration (default 500-token context)."""

    vocab_size: int = DEFAULT_BPE_VOCAB_SIZE
    max_seq_len: int = DEFAULT_SEQ_LEN
    d_model: int = 256
    num_layers: int = 4
    state_size: int = 16
    memory_heads: int = 8
    conv_kernel_size: int = 3
    ssm_chunk_size: int = 16
    ffn_expansion: float = 2.0
    dropout: float = 0.05
    use_associative_memory: bool = True
    lateral_core_dim: int = 0
    lateral_core_layers: int = 0
    story_prefixes: tuple[str, ...] = ("Story:", "story:")

    def validate(self) -> None:
        if self.vocab_size < 8:
            raise ValueError("vocab_size must be at least 8")
        if self.max_seq_len < 4:
            raise ValueError("max_seq_len must be at least 4")
        if self.d_model < 8:
            raise ValueError("d_model must be at least 8")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if self.state_size < 1:
            raise ValueError("state_size must be at least 1")
        if self.memory_heads < 1:
            raise ValueError("memory_heads must be at least 1")
        if self.d_model % self.memory_heads != 0:
            raise ValueError("d_model must be divisible by memory_heads")
        if self.conv_kernel_size < 1:
            raise ValueError("conv_kernel_size must be at least 1")
        if self.ssm_chunk_size < 1:
            raise ValueError("ssm_chunk_size must be at least 1")
        if self.ffn_expansion <= 0.0:
            raise ValueError("ffn_expansion must be strictly positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the interval [0, 1)")
        if not (0 <= self.lateral_core_dim < self.d_model):
            raise ValueError("lateral_core_dim must satisfy 0 <= lateral_core_dim < d_model")
        if self.lateral_core_dim > 0 and (self.lateral_core_dim % self.memory_heads) != 0:
            raise ValueError("lateral_core_dim must be divisible by memory_heads")
        if not (0 <= self.lateral_core_layers <= self.num_layers):
            raise ValueError("lateral_core_layers must satisfy 0 <= lateral_core_layers <= num_layers")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        allowed = set(cls.__dataclass_fields__.keys())
        normalized = {k: v for k, v in values.items() if k in allowed}
        if "story_prefixes" in normalized and isinstance(normalized["story_prefixes"], list):
            normalized["story_prefixes"] = tuple(str(p) for p in normalized["story_prefixes"])
        config = cls(**normalized)
        config.validate()
        return config


@dataclass(frozen=True)
class UDiSConfig:
    """Serializable configuration for the Pure-SSM U-DiS v1.17 Image & Video engine."""

    in_channels: int = 4
    patch_size: int = 1
    d_model: int = 64
    depth: int = 4
    chunk_size: int = 4
    d_state: int = 8
    dt_rank: int = 8
    frequency_embedding_size: int = 256
    timestep_scale: float = 1000.0
    dt_init_min: float = 1e-3
    dt_init_max: float = 1e-1
    dt_init_mode: str = "log_uniform"
    ssm_gate_init: float = 0.025
    mlp_gate_init: float = 0.025
    spatial_ssm_expand: int = 2
    vision_mamba_base_grid_height: int = 52
    vision_mamba_base_grid_width: int = 16
    vision_mamba_coarse_factor: int = 4
    vision_mamba_position_gain_init: float = 0.05
    vision_mamba_context_gate_init: float = 0.10
    vision_mamba_mid_context_factor: int = 2
    vision_mamba_mid_position_gain_init: float = 0.025
    vision_mamba_mid_context_gate_init: float = 0.05
    udis_skip_gate_init: float = 0.50
    udis_output_gate_init: float = 0.10
    vision_spatial_conv_gate_init: float = 0.10
    enable_temporal_ssm: bool = True
    temporal_gate_init: float = 0.05


@dataclass(frozen=True)
class AudioUDiSConfig:
    """Serializable configuration for 1D Audio Rectified-Flow Pure-SSM U-DiS Engine."""

    in_channels: int = 80
    patch_size: int = 1
    d_model: int = 128
    depth: int = 2
    d_state: int = 16
    frequency_embedding_size: int = 256
    timestep_scale: float = 1000.0
    skip_gate_init: float = 0.50
    output_gate_init: float = 0.10


# ==========================================================================
# TOKENIZERS (LOSSLESS BYTE & INVERTED-INDEX SUBWORD BPE)
# ==========================================================================
class BaseTokenizer(Protocol):
    pad_id: int
    bos_id: int
    eos_id: int
    delim_id: int
    vocab_size: int

    def encode(
        self, text: str, add_bos: bool = True, add_eos: bool = True
    ) -> list[int]: ...

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str: ...

    def to_dict(self) -> dict[str, Any]: ...

    def signature(self) -> str: ...


class ByteLevelTokenizer:
    """Lossless UTF-8 byte-level tokenizer with zero out-of-vocabulary tokens."""

    def __init__(self) -> None:
        self.pad_id = PAD_TOKEN_ID
        self.bos_id = BOS_TOKEN_ID
        self.eos_id = EOS_TOKEN_ID
        self.delim_id = DELIM_TOKEN_ID
        self.vocab_size = BYTE_VOCAB_SIZE

    def encode(
        self, text: str, add_bos: bool = True, add_eos: bool = True
    ) -> list[int]:
        raw = text.encode("utf-8", errors="replace")
        tokens = [b + SPECIAL_TOKENS for b in raw]
        if add_bos:
            tokens = [self.bos_id] + tokens
        if add_eos:
            tokens = tokens + [self.eos_id]
        return tokens

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str:
        byte_vals: list[int] = []
        for tid in token_ids:
            if tid < SPECIAL_TOKENS:
                if not skip_special and tid == self.delim_id:
                    byte_vals.append(ord("\n"))
                continue
            if tid < self.vocab_size:
                byte_vals.append(tid - SPECIAL_TOKENS)
        return bytes(byte_vals).decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, Any]:
        return {"type": "byte", "vocab_size": self.vocab_size}

    def signature(self) -> str:
        return "byte_v1_260"


class SubwordBPETokenizer:
    """Fast lossless byte-fallback BPE subword tokenizer with serialized merge table."""

    def __init__(self, merges: Optional[list[tuple[int, int]]] = None) -> None:
        self.pad_id = PAD_TOKEN_ID
        self.bos_id = BOS_TOKEN_ID
        self.eos_id = EOS_TOKEN_ID
        self.delim_id = DELIM_TOKEN_ID
        self.merges: list[tuple[int, int]] = list(merges) if merges else []
        self.merge_ranks: dict[tuple[int, int], int] = {}
        self.id_to_bytes: list[bytes] = [b"", b"", b"", b"\n"] + [
            bytes([b]) for b in range(256)
        ]
        for rank_idx, pair in enumerate(self.merges):
            left_id, right_id = int(pair[0]), int(pair[1])
            new_id = len(self.id_to_bytes)
            self.merge_ranks[(left_id, right_id)] = rank_idx
            self.id_to_bytes.append(self.id_to_bytes[left_id] + self.id_to_bytes[right_id])
            assert new_id == BYTE_VOCAB_SIZE + rank_idx
        self.vocab_size = len(self.id_to_bytes)
        self._encode_cache: dict[bytes, tuple[int, ...]] = {}

    @classmethod
    def train(
        cls,
        texts: list[str],
        vocab_size: int = DEFAULT_BPE_VOCAB_SIZE,
        max_sample_texts: int = 8000,
        max_sample_bytes: int = 2_000_000,
    ) -> "SubwordBPETokenizer":
        if vocab_size < BYTE_VOCAB_SIZE:
            raise ValueError(
                f"BPE vocab_size must be >= {BYTE_VOCAB_SIZE}, received {vocab_size}"
            )
        target_merges = vocab_size - BYTE_VOCAB_SIZE
        if target_merges == 0 or not texts:
            return cls(merges=[])

        pretoken_counts: Counter[bytes] = Counter()
        bytes_scanned = 0
        for txt in texts[:max_sample_texts]:
            for piece in _BPE_PRETOKEN_RE.findall(txt):
                raw = piece.encode("utf-8", errors="replace")
                if len(raw) >= 2:
                    pretoken_counts[raw] += 1
            bytes_scanned += len(txt)
            if bytes_scanned >= max_sample_bytes:
                break

        words: list[list[int]] = []
        freqs: list[int] = []
        pair_counts: dict[tuple[int, int], int] = {}
        pair_to_words: dict[tuple[int, int], set[int]] = {}

        for raw, freq in pretoken_counts.items():
            toks = [b + SPECIAL_TOKENS for b in raw]
            w_idx = len(words)
            words.append(toks)
            freqs.append(freq)
            for i in range(len(toks) - 1):
                pair = (toks[i], toks[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                pair_to_words.setdefault(pair, set()).add(w_idx)

        pair_heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= 2
        ]
        heapq.heapify(pair_heap)

        learned_merges: list[tuple[int, int]] = []
        for merge_idx in range(target_merges):
            best_pair: Optional[tuple[int, int]] = None
            while pair_heap:
                neg_cnt, cand = heapq.heappop(pair_heap)
                cur_cnt = pair_counts.get(cand, 0)
                if cur_cnt >= 2 and cur_cnt == -neg_cnt:
                    best_pair = cand
                    break
            if best_pair is None:
                break

            new_id = BYTE_VOCAB_SIZE + merge_idx
            learned_merges.append(best_pair)
            p0, p1 = best_pair
            affected_indices = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)

            for w_idx in affected_indices:
                toks = words[w_idx]
                freq = freqs[w_idx]
                old_pairs = Counter(zip(toks, toks[1:]))

                merged: list[int] = []
                i = 0
                n = len(toks)
                while i < n:
                    if i + 1 < n and toks[i] == p0 and toks[i + 1] == p1:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(toks[i])
                        i += 1

                words[w_idx] = merged
                new_pairs = Counter(zip(merged, merged[1:]))

                for pair, cnt in old_pairs.items():
                    if pair == best_pair:
                        continue
                    updated = pair_counts.get(pair, 0) - cnt * freq
                    if updated <= 0:
                        pair_counts.pop(pair, None)
                    else:
                        pair_counts[pair] = updated
                    if pair not in new_pairs:
                        word_set = pair_to_words.get(pair)
                        if word_set is not None:
                            word_set.discard(w_idx)

                for pair, cnt in new_pairs.items():
                    new_total = pair_counts.get(pair, 0) + cnt * freq
                    pair_counts[pair] = new_total
                    pair_to_words.setdefault(pair, set()).add(w_idx)
                    if new_total >= 2:
                        heapq.heappush(pair_heap, (-new_total, pair))

        return cls(merges=learned_merges)

    def _encode_piece(self, raw: bytes) -> tuple[int, ...]:
        if len(raw) == 1:
            return (raw[0] + SPECIAL_TOKENS,)
        cached = self._encode_cache.get(raw)
        if cached is not None:
            return cached

        toks = [b + SPECIAL_TOKENS for b in raw]
        if len(toks) >= 2 and self.merge_ranks:
            ranks = self.merge_ranks
            while len(toks) >= 2:
                best_rank = len(self.merges) + 1
                best_pair: Optional[tuple[int, int]] = None
                for i in range(len(toks) - 1):
                    pair = (toks[i], toks[i + 1])
                    r = ranks.get(pair)
                    if r is not None and r < best_rank:
                        best_rank = r
                        best_pair = pair
                if best_pair is None:
                    break
                new_id = BYTE_VOCAB_SIZE + best_rank
                p0, p1 = best_pair
                merged: list[int] = []
                i = 0
                n = len(toks)
                while i < n:
                    if i + 1 < n and toks[i] == p0 and toks[i + 1] == p1:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(toks[i])
                        i += 1
                toks = merged

        res = tuple(toks)
        if len(self._encode_cache) < 65536:
            self._encode_cache[raw] = res
        return res

    def encode(
        self, text: str, add_bos: bool = True, add_eos: bool = True
    ) -> list[int]:
        tokens: list[int] = [self.bos_id] if add_bos else []
        for piece in _BPE_PRETOKEN_RE.findall(text):
            raw = piece.encode("utf-8", errors="replace")
            tokens.extend(self._encode_piece(raw))
        if add_eos:
            tokens.append(self.eos_id)
        return tokens

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str:
        chunks: list[bytes] = []
        id_map = self.id_to_bytes
        v_size = self.vocab_size
        for tid in token_ids:
            if tid < SPECIAL_TOKENS:
                if not skip_special and tid == self.delim_id:
                    chunks.append(b"\n")
                continue
            if tid < v_size:
                chunks.append(id_map[tid])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "bpe",
            "vocab_size": self.vocab_size,
            "merges": [[int(a), int(b)] for a, b in self.merges],
        }

    def signature(self) -> str:
        digest = hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        return f"bpe_v1_{self.vocab_size}_{digest}"


def tokenizer_from_dict(payload: Optional[dict[str, Any]]) -> BaseTokenizer:
    if not payload or payload.get("type", "byte") == "byte":
        return ByteLevelTokenizer()
    if payload.get("type") == "bpe":
        raw_merges = payload.get("merges", [])
        merges = [(int(pair[0]), int(pair[1])) for pair in raw_merges]
        tok = SubwordBPETokenizer(merges=merges)
        expected_vocab = payload.get("vocab_size")
        if expected_vocab is not None and int(expected_vocab) != tok.vocab_size:
            raise ValueError(
                f"Serialized BPE vocab_size ({expected_vocab}) does not match "
                f"reconstructed vocab_size ({tok.vocab_size})"
            )
        return tok
    raise ValueError(f"Unsupported tokenizer type: {payload.get('type')!r}")


# ==========================================================================
# DATASET PACKING & MULTI-FORMAT RECORD LOADER (DEFAULT 500-TOKEN CONTEXT)
# ==========================================================================
def _extract_record_text(record: Any) -> str:
    if isinstance(record, str):
        return record.strip()
    if not isinstance(record, dict):
        return ""

    if "messages" in record and isinstance(record["messages"], list):
        parts: list[str] = []
        has_assistant = False
        for msg in record["messages"]:
            if isinstance(msg, dict):
                role = str(msg.get("role", "user")).strip()
                content = str(msg.get("content", "")).strip()
                if content:
                    parts.append(f"{role}: {content}")
                    if role.lower() == "assistant":
                        has_assistant = True
        if not has_assistant:
            for target_key in ("target", "completion", "response", "output", "answer"):
                target_val = record.get(target_key)
                if isinstance(target_val, str) and target_val.strip():
                    parts.append(f"assistant: {target_val.strip()}")
                    break
        return "\n".join(parts).strip()

    if "instruction" in record and ("output" in record or "response" in record or "target" in record):
        inst = str(record.get("instruction", "")).strip()
        inp = str(record.get("input", "")).strip()
        out = str(record.get("output", record.get("response", record.get("target", "")))).strip()
        if inst and out:
            if inp:
                return f"Instruction: {inst}\nInput: {inp}\nResponse: {out}".strip()
            return f"Instruction: {inst}\nResponse: {out}".strip()

    if "word" in record and ("definition" in record or "meaning" in record):
        w = str(record.get("word", "")).strip()
        defn = str(record.get("definition", record.get("meaning", ""))).strip()
        ex = str(record.get("example", "")).strip()
        if w and defn:
            base = f"Word: {w} | Meaning: {defn}"
            return f"{base} | Example: {ex}" if ex else base

    for key in ("text", "story", "content", "document", "body", "passage"):
        if key in record and isinstance(record[key], str) and record[key].strip():
            return record[key].strip()

    if "prompt" in record and ("response" in record or "completion" in record or "target" in record):
        prompt = str(record.get("prompt", "")).strip()
        reply = str(record.get("response", record.get("completion", record.get("target", "")))).strip()
        if prompt or reply:
            return f"User: {prompt}\nAssistant: {reply}".strip()

    if "input" in record and "output" in record:
        inp = str(record.get("input", "")).strip()
        out = str(record.get("output", "")).strip()
        if inp or out:
            return f"Input: {inp}\nOutput: {out}".strip()

    if "question" in record and "answer" in record:
        q = str(record.get("question", "")).strip()
        a = str(record.get("answer", "")).strip()
        if q or a:
            return f"Question: {q}\nAnswer: {a}".strip()

    return ""


class PackedSequenceDataset:
    """Packs tokenized documents into contiguous [N, seq_len + 1] blocks (default seq_len=500)."""

    def __init__(
        self,
        token_stream: torch.Tensor,
        seq_len: int = DEFAULT_SEQ_LEN,
        prepacked_blocks: Optional[torch.Tensor] = None,
    ) -> None:
        if seq_len < 4:
            raise ValueError("seq_len must be at least 4")
        block_size = seq_len + 1
        if prepacked_blocks is not None:
            if prepacked_blocks.ndim != 2 or prepacked_blocks.shape[1] != block_size:
                raise ValueError(
                    f"prepacked_blocks must have shape [N, {block_size}], "
                    f"received {tuple(prepacked_blocks.shape)}"
                )
            if prepacked_blocks.shape[0] < 1:
                raise ValueError("prepacked_blocks must contain at least 1 block")
            self.blocks = prepacked_blocks.contiguous()
            self.seq_len = seq_len
            return

        num_blocks = token_stream.numel() // block_size
        if num_blocks < 1:
            raise ValueError(
                f"Insufficient tokens ({token_stream.numel()}) for seq_len={seq_len}. "
                f"Provide more text or reduce --seq-len."
            )
        trimmed = token_stream[: num_blocks * block_size]
        self.blocks = trimmed.view(num_blocks, block_size).contiguous()
        self.seq_len = seq_len

    def __len__(self) -> int:
        return int(self.blocks.shape[0])

    def sample_batch(
        self, batch_size: int, generator: torch.Generator, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total = len(self)
        indices = torch.randint(0, total, (batch_size,), generator=generator)
        batch = self.blocks[indices].to(device=device, dtype=torch.long)
        return batch[:, :-1], batch[:, 1:]


def _pack_isolated_documents(
    docs: list[list[int]], seq_len: int = DEFAULT_SEQ_LEN, pad_gap: int = 2
) -> PackedSequenceDataset:
    """Pack complete documents per 500-token block with PAD gaps so QA pairs never split mid-answer."""
    block_size = seq_len + 1
    blocks: list[list[int]] = []
    current: list[int] = []

    for doc in docs:
        if not doc:
            continue
        if len(doc) >= block_size:
            if current:
                current.extend([PAD_TOKEN_ID] * (block_size - len(current)))
                blocks.append(current)
                current = []
            for start in range(0, len(doc), seq_len):
                piece = doc[start : start + block_size]
                if len(piece) < block_size:
                    piece = piece + [PAD_TOKEN_ID] * (block_size - len(piece))
                blocks.append(piece)
            continue

        needed = len(doc) if not current else (pad_gap + len(doc))
        if len(current) + needed <= block_size:
            if current:
                current.extend([PAD_TOKEN_ID] * pad_gap)
            current.extend(doc)
        else:
            current.extend([PAD_TOKEN_ID] * (block_size - len(current)))
            blocks.append(current)
            current = list(doc)

    if current:
        current.extend([PAD_TOKEN_ID] * (block_size - len(current)))
        blocks.append(current)

    if not blocks:
        raise ValueError(
            f"Insufficient documents to form a single block of seq_len={seq_len}."
        )
    prepacked = torch.tensor(blocks, dtype=torch.int32)
    return PackedSequenceDataset(
        torch.empty(0, dtype=torch.int32),
        seq_len=seq_len,
        prepacked_blocks=prepacked,
    )


def _iter_records_from_file(file_path: Path) -> Iterator[Any]:
    suffix = file_path.suffix.lower()
    if file_path.name.lower().endswith((".jsonl.gz", ".ndjson.gz")):
        import gzip
        with gzip.open(file_path, "rt", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    try:
                        yield json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
        return

    if suffix in (".jsonl", ".ndjson"):
        with file_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    try:
                        yield json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
        return

    if suffix == ".json":
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return
        if isinstance(payload, list):
            for item in payload:
                yield item
        elif isinstance(payload, dict):
            for key in ("data", "rows", "records", "examples", "train"):
                if isinstance(payload.get(key), list):
                    for item in payload[key]:
                        yield item
                    return
            yield payload
        return

    if suffix in (".txt", ".md"):
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        chunks = raw.split("\n\n") if "\n\n" in raw else raw.splitlines()
        for chunk in chunks:
            cleaned = chunk.strip()
            if cleaned:
                yield cleaned
        return

    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore
            table = pq.read_table(file_path)
            for row in table.to_pylist():
                yield row
        except ImportError:
            pass
        return

    if suffix == ".arrow":
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.ipc as pa_ipc  # type: ignore
            with pa.memory_map(str(file_path), "r") as source:
                try:
                    reader = pa_ipc.open_stream(source)
                    for batch in reader:
                        for row in batch.to_pylist():
                            yield row
                except Exception:
                    source.seek(0)
                    reader = pa_ipc.open_file(source)
                    for i in range(reader.num_record_batches):
                        for row in reader.get_batch(i).to_pylist():
                            yield row
            return
        except ImportError:
            pass


def _compute_dataset_cache_path(
    cache_dir: Path,
    resolved_data_path: Path,
    files: list[Path],
    seq_len: int,
    val_ratio: float,
    seed: int,
    max_docs: int,
    math_replay_ratio: float,
    tokenizer_sig: str,
) -> Path:
    file_sig: list[tuple[str, int, int]] = []
    for f_path in files:
        stat = f_path.stat()
        rel = (
            f_path.relative_to(resolved_data_path).as_posix()
            if resolved_data_path.is_dir()
            else f_path.name
        )
        file_sig.append((rel, int(stat.st_size), int(stat.st_mtime)))

    manifest = {
        "cache_schema": DATASET_CACHE_SCHEMA_VERSION,
        "resolved_path": str(resolved_data_path),
        "files": file_sig,
        "seq_len": int(seq_len),
        "val_ratio": round(float(val_ratio), 6),
        "seed": int(seed),
        "max_docs": int(max_docs),
        "math_replay_ratio": round(float(math_replay_ratio), 6),
        "tokenizer_sig": tokenizer_sig,
    }
    digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return cache_dir / f"blocks_{digest}.pt"


def load_jsonl_datasets(
    data_path: Path,
    tokenizer: Optional[BaseTokenizer],
    seq_len: int = DEFAULT_SEQ_LEN,
    val_ratio: float = 0.05,
    seed: int = 1701,
    max_docs: int = 25000,
    math_replay_ratio: float = 0.20,
    cache_dir: Optional[Path] = None,
    no_cache: bool = False,
    tokenizer_type: str = "bpe",
    target_vocab_size: int = DEFAULT_BPE_VOCAB_SIZE,
) -> tuple[PackedSequenceDataset, PackedSequenceDataset, BaseTokenizer, dict[str, Any]]:
    resolved = data_path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset path not found: {resolved}")

    supported_ext = {".jsonl", ".ndjson", ".json", ".txt", ".md", ".parquet", ".arrow"}
    ignore_names = {"dataset_info.json", "state.json", "manifest.json", "readme.md"}
    ignore_dirs = {"prepared_tokenizer_corpus", "__pycache__"}
    if resolved.is_file():
        files = [resolved]
    else:
        files = sorted(
            f
            for f in resolved.rglob("*")
            if f.is_file()
            and not any(part.lower() in ignore_dirs for part in f.relative_to(resolved).parts)
            and f.name.lower() not in ignore_names
            and (
                f.suffix.lower() in supported_ext
                or f.name.lower().endswith((".jsonl.gz", ".ndjson.gz"))
            )
        )
    if not files:
        raise FileNotFoundError(f"No supported dataset files found under: {resolved}")

    tok_sig = (
        tokenizer.signature()
        if tokenizer is not None
        else ("byte_v1_260" if tokenizer_type == "byte" else f"bpe_auto_{int(target_vocab_size)}")
    )
    cache_file: Optional[Path] = None
    if cache_dir is not None:
        resolved_cache_dir = cache_dir.expanduser().resolve()
        cache_file = _compute_dataset_cache_path(
            cache_dir=resolved_cache_dir,
            resolved_data_path=resolved,
            files=files,
            seq_len=seq_len,
            val_ratio=val_ratio,
            seed=seed,
            max_docs=max_docs,
            math_replay_ratio=math_replay_ratio,
            tokenizer_sig=tok_sig,
        )
        if not no_cache and cache_file.is_file():
            try:
                try:
                    cached_payload = torch.load(cache_file, map_location="cpu", weights_only=True)
                except TypeError:
                    cached_payload = torch.load(cache_file, map_location="cpu")
                if (
                    isinstance(cached_payload, dict)
                    and cached_payload.get("cache_schema") == DATASET_CACHE_SCHEMA_VERSION
                ):
                    restored_tok = (
                        tokenizer
                        if tokenizer is not None
                        else tokenizer_from_dict(cached_payload.get("tokenizer"))
                    )
                    dummy = torch.empty(0, dtype=torch.int32)
                    train_ds = PackedSequenceDataset(
                        dummy, seq_len=seq_len, prepacked_blocks=cached_payload["train_blocks"]
                    )
                    val_ds = PackedSequenceDataset(
                        dummy, seq_len=seq_len, prepacked_blocks=cached_payload["val_blocks"]
                    )
                    stats = dict(cached_payload["stats"])
                    stats["cache_hit"] = True
                    stats["cache_path"] = str(cache_file)
                    return train_ds, val_ds, restored_tok, stats
            except Exception:
                pass

    rng = random.Random(seed)
    sampled_texts: list[str] = []
    seen_valid = 0
    skipped_lines = 0

    for file_path in files:
        for obj in _iter_records_from_file(file_path):
            text = _extract_record_text(obj)
            if len(text) < 4:
                skipped_lines += 1
                continue
            seen_valid += 1
            if max_docs <= 0 or len(sampled_texts) < max_docs:
                sampled_texts.append(text)
            else:
                slot = rng.randint(0, seen_valid - 1)
                if slot < max_docs:
                    sampled_texts[slot] = text

    if len(sampled_texts) < 2:
        raise ValueError(f"Found only {len(sampled_texts)} valid records in {resolved}")
    rng.shuffle(sampled_texts)
    split_idx = min(max(1, int(len(sampled_texts) * (1.0 - val_ratio))), len(sampled_texts) - 1)
    lang_train_texts = sampled_texts[:split_idx]
    lang_val_texts = sampled_texts[split_idx:]

    replay_train_texts: list[str] = []
    replay_val_texts: list[str] = []
    if math_replay_ratio > 0.0:
        math_tr, math_va = _builtin_stage2_math_splits(seed=seed + 77)
        target_tr = int(len(lang_train_texts) * math_replay_ratio / max(1e-6, 1.0 - math_replay_ratio))
        target_va = max(16, int(len(lang_val_texts) * math_replay_ratio / max(1e-6, 1.0 - math_replay_ratio)))
        replay_train_texts = [rng.choice(math_tr) for _ in range(min(target_tr, len(math_tr) * 2))]
        replay_val_texts = [rng.choice(math_va) for _ in range(min(target_va, len(math_va) * 2))]

    combined_train_texts = lang_train_texts + replay_train_texts
    combined_val_texts = lang_val_texts + replay_val_texts
    rng.shuffle(combined_train_texts)
    rng.shuffle(combined_val_texts)

    active_tokenizer: BaseTokenizer
    if tokenizer is not None:
        active_tokenizer = tokenizer
    elif tokenizer_type == "byte":
        active_tokenizer = ByteLevelTokenizer()
    else:
        active_tokenizer = SubwordBPETokenizer.train(combined_train_texts, vocab_size=target_vocab_size)

    raw_bytes_total = 0
    encoded_tokens_total = 0
    train_docs: list[list[int]] = []
    for t in combined_train_texts:
        ids = active_tokenizer.encode(t, add_bos=True, add_eos=True)
        train_docs.append(ids)
        raw_bytes_total += len(t.encode("utf-8", errors="replace"))
        encoded_tokens_total += max(1, len(ids) - 2)

    val_docs = [active_tokenizer.encode(t, add_bos=True, add_eos=True) for t in combined_val_texts]
    train_ds = _pack_isolated_documents(train_docs, seq_len=seq_len)
    val_ds = _pack_isolated_documents(val_docs, seq_len=seq_len)

    stats: dict[str, Any] = {
        "files_loaded": len(files),
        "total_valid_records_scanned": seen_valid,
        "language_train_documents": len(lang_train_texts),
        "language_val_documents": len(lang_val_texts),
        "math_replay_train_documents": len(replay_train_texts),
        "math_replay_val_documents": len(replay_val_texts),
        "math_replay_ratio": math_replay_ratio,
        "skipped_records": skipped_lines,
        "train_blocks": len(train_ds),
        "val_blocks": len(val_ds),
        "seq_len": seq_len,
        "tokenizer_type": active_tokenizer.to_dict()["type"],
        "vocab_size": active_tokenizer.vocab_size,
        "bytes_per_token": round(raw_bytes_total / max(1, encoded_tokens_total), 2),
        "cache_hit": False,
        "cache_path": str(cache_file) if cache_file is not None else None,
    }

    if cache_file is not None and not no_cache:
        tmp_cache: Optional[Path] = None
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=cache_file.parent, prefix=f".{cache_file.name}.", suffix=".tmp", delete=False
            ) as handle:
                tmp_cache = Path(handle.name)
            torch.save(
                {
                    "cache_schema": DATASET_CACHE_SCHEMA_VERSION,
                    "tokenizer": active_tokenizer.to_dict(),
                    "train_blocks": train_ds.blocks.cpu(),
                    "val_blocks": val_ds.blocks.cpu(),
                    "stats": stats,
                },
                tmp_cache,
            )
            os.replace(tmp_cache, cache_file)
            tmp_cache = None
        except Exception:
            if tmp_cache is not None:
                tmp_cache.unlink(missing_ok=True)

    return train_ds, val_ds, active_tokenizer, stats


# ==========================================================================
# CORE PURE-SSM LAYERS (1D SELECTIVE DIAGONAL SSM + DELTA MEMORY)
# ==========================================================================
def _init_multi_timescale_log_decay(
    d_model: int,
    state_size: int,
    min_rate: float = 0.005,
    max_rate: float = 3.5,
) -> torch.Tensor:
    if state_size == 1:
        rates = torch.tensor([math.sqrt(min_rate * max_rate)], dtype=torch.float32)
    else:
        rates = torch.logspace(
            math.log10(min_rate),
            math.log10(max_rate),
            steps=state_size,
            dtype=torch.float32,
        )
    inv_softplus = torch.log(torch.expm1(rates))
    return inv_softplus.unsqueeze(0).expand(d_model, state_size).clone()


class CausalDepthwiseConv1d(nn.Module):
    """Strictly causal depthwise 1D convolution with exact chunk-state continuation."""

    def __init__(self, d_model: int, kernel_size: int = 3) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be at least 1")
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.pad_len = kernel_size - 1
        self.weight = nn.Parameter(torch.empty(d_model, 1, kernel_size))
        self.bias = nn.Parameter(torch.zeros(d_model))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(
        self,
        inputs: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, width = inputs.shape
        if width != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, received {width}")

        x_t = inputs.transpose(1, 2)
        if self.pad_len > 0:
            expected_state = (batch_size, self.d_model, self.pad_len)
            if conv_state is None:
                prefix = x_t.new_zeros(expected_state)
            else:
                if tuple(conv_state.shape) != expected_state:
                    raise ValueError(
                        f"conv_state must have shape {expected_state}, received {tuple(conv_state.shape)}"
                    )
                prefix = conv_state.to(dtype=x_t.dtype)
            padded = torch.cat((prefix, x_t), dim=-1)
            next_state = padded[:, :, -self.pad_len :]
        else:
            padded = x_t
            next_state = x_t.new_zeros(batch_size, self.d_model, 0)

        out = F.conv1d(
            padded,
            self.weight.to(dtype=x_t.dtype),
            self.bias.to(dtype=x_t.dtype),
            padding=0,
            groups=self.d_model,
        ).transpose(1, 2)

        if return_state:
            return out, next_state
        return out


class SplitLayerNorm(nn.Module):
    """Channel-isolated LayerNorm keeping [0:core_dim] normalization immune to new channels."""

    def __init__(self, d_model: int, core_dim: int = 0, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.core_dim = int(core_dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if 0 < self.core_dim < self.d_model:
            old_part = F.layer_norm(
                x[..., : self.core_dim],
                (self.core_dim,),
                self.weight[: self.core_dim],
                self.bias[: self.core_dim],
                self.eps,
            )
            new_part = F.layer_norm(
                x[..., self.core_dim :],
                (self.d_model - self.core_dim,),
                self.weight[self.core_dim :],
                self.bias[self.core_dim :],
                self.eps,
            )
            return torch.cat((old_part, new_part), dim=-1)
        return F.layer_norm(x, (self.d_model,), self.weight, self.bias, self.eps)


class SwiGLUFFN(nn.Module):
    """Pre-normalized SwiGLU channel-mixing residual block with 16-aligned fused GEMM."""

    def __init__(
        self,
        d_model: int,
        expansion: float = 2.0,
        dropout: float = 0.0,
        core_dim: int = 0,
    ) -> None:
        super().__init__()
        hidden_dim = max(16, int(round((d_model * expansion) / 16.0)) * 16)
        self.norm = SplitLayerNorm(d_model, core_dim=core_dim)
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self._fused_w_cache: Optional[torch.Tensor] = None

    def train(self, mode: bool = True) -> "SwiGLUFFN":
        self._fused_w_cache = None
        return super().train(mode)

    def _get_fused_weight(self, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        if not self.training:
            if self._fused_w_cache is not None and self._fused_w_cache.device == w1.device:
                return self._fused_w_cache
            fused_w = torch.cat((w1, w2), dim=0)
            self._fused_w_cache = fused_w
            return fused_w
        return torch.cat((w1, w2), dim=0)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        normed = self.norm(hidden)
        if type(self.gate_proj) is nn.Linear and type(self.up_proj) is nn.Linear:
            fused_w = self._get_fused_weight(self.gate_proj.weight, self.up_proj.weight)
            gate_out, up_out = F.linear(normed, fused_w).chunk(2, dim=-1)
            gated = F.silu(gate_out) * up_out
        elif type(self.gate_proj) is LoRALinear and type(self.up_proj) is LoRALinear:
            fused_w = self._get_fused_weight(
                self.gate_proj.base_layer.weight, self.up_proj.base_layer.weight
            )
            gate_out, up_out = F.linear(normed, fused_w).chunk(2, dim=-1)
            gate_out = gate_out + self.gate_proj.lora_delta(normed)
            up_out = up_out + self.up_proj.lora_delta(normed)
            gated = F.silu(gate_out) * up_out
        else:
            gated = F.silu(self.gate_proj(normed)) * self.up_proj(normed)
        return hidden + self.dropout(self.down_proj(gated))


class SelectiveDiagonalSSM(nn.Module):
    """L3-cache-resident chunkwise-parallel input-selective diagonal SSM with ZOH."""

    def __init__(
        self, d_model: int, state_size: int, chunk_size: int = 16
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.state_size = state_size
        self.chunk_size = chunk_size
        self.log_decay = nn.Parameter(
            _init_multi_timescale_log_decay(d_model, state_size)
        )
        self.delta_projection = nn.Linear(d_model, d_model)
        self.input_projection = nn.Linear(d_model, state_size)
        self.read_projection = nn.Linear(d_model, state_size)
        self.output_scale = nn.Parameter(torch.ones(d_model))
        self._fused_proj_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def train(self, mode: bool = True) -> "SelectiveDiagonalSSM":
        self._fused_proj_cache = None
        return super().train(mode)

    def _get_fused_proj(
        self, weights: tuple[torch.Tensor, ...], biases: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training:
            if (
                self._fused_proj_cache is not None
                and self._fused_proj_cache[0].device == weights[0].device
            ):
                return self._fused_proj_cache
            fused = (torch.cat(weights, dim=0), torch.cat(biases, dim=0))
            self._fused_proj_cache = fused
            return fused
        return torch.cat(weights, dim=0), torch.cat(biases, dim=0)

    def _scan_chunk(
        self,
        scaled_decay: torch.Tensor,
        driven_inputs: torch.Tensor,
        readouts: torch.Tensor,
        state: torch.Tensor,
        inv_sqrt_state: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_len = scaled_decay.shape[1]
        a_cum = torch.exp(-scaled_decay)
        if chunk_len == 1:
            next_state = a_cum[:, 0] * state + driven_inputs[:, 0]
            out = (
                torch.matmul(next_state, readouts[:, 0].unsqueeze(-1)).transpose(1, 2)
                * inv_sqrt_state
            )
            return out, next_state

        u_cum = driven_inputs
        stride = 1
        while stride < chunk_len:
            u_shifted = a_cum[:, stride:] * u_cum[:, :-stride] + u_cum[:, stride:]
            a_shifted = a_cum[:, stride:] * a_cum[:, :-stride]
            u_cum = torch.cat((u_cum[:, :stride], u_shifted), dim=1)
            a_cum = torch.cat((a_cum[:, :stride], a_shifted), dim=1)
            stride <<= 1

        state_chunk = a_cum * state.unsqueeze(1) + u_cum
        chunk_out = (
            torch.matmul(state_chunk, readouts.unsqueeze(-1)).squeeze(-1)
            * inv_sqrt_state
        )
        return chunk_out, state_chunk[:, -1]

    def forward(
        self,
        inputs: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs.ndim != 3:
            raise ValueError("SSM inputs must have shape [batch, sequence, d_model]")
        batch_size, sequence_length, width = inputs.shape
        if width != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, received {width}")
        if sequence_length < 1:
            raise ValueError("SSM sequence length must be at least 1")

        expected_state_shape = (batch_size, self.d_model, self.state_size)
        if initial_state is None:
            state = inputs.new_zeros(expected_state_shape)
        else:
            if tuple(initial_state.shape) != expected_state_shape:
                raise ValueError(
                    f"initial_state must have shape {expected_state_shape}, received {tuple(initial_state.shape)}"
                )
            state = initial_state.to(dtype=inputs.dtype)

        decay_rates = F.softplus(self.log_decay).to(dtype=inputs.dtype) + 1e-4

        if (
            type(self.delta_projection) is nn.Linear
            and type(self.input_projection) is nn.Linear
            and type(self.read_projection) is nn.Linear
        ):
            fused_w, fused_b = self._get_fused_proj(
                (
                    self.delta_projection.weight,
                    self.input_projection.weight,
                    self.read_projection.weight,
                ),
                (
                    self.delta_projection.bias,
                    self.input_projection.bias,
                    self.read_projection.bias,
                ),
            )
            raw_delta, raw_in, raw_read = F.linear(inputs, fused_w, fused_b).split(
                [self.d_model, self.state_size, self.state_size], dim=-1
            )
        elif (
            type(self.delta_projection) is LoRALinear
            and type(self.input_projection) is LoRALinear
            and type(self.read_projection) is LoRALinear
        ):
            fused_w = torch.cat(
                (
                    self.delta_projection.base_layer.weight,
                    self.input_projection.base_layer.weight,
                    self.read_projection.base_layer.weight,
                ),
                dim=0,
            )
            fused_b = torch.cat(
                (
                    self.delta_projection.base_layer.bias,
                    self.input_projection.base_layer.bias,
                    self.read_projection.base_layer.bias,
                ),
                dim=0,
            )
            raw_delta, raw_in, raw_read = F.linear(inputs, fused_w, fused_b).split(
                [self.d_model, self.state_size, self.state_size], dim=-1
            )
            raw_delta = raw_delta + self.delta_projection.lora_delta(inputs)
            raw_in = raw_in + self.input_projection.lora_delta(inputs)
            raw_read = raw_read + self.read_projection.lora_delta(inputs)
        else:
            raw_delta = self.delta_projection(inputs)
            raw_in = self.input_projection(inputs)
            raw_read = self.read_projection(inputs)

        deltas = F.softplus(raw_delta) + 1e-4
        input_drives = torch.tanh(raw_in)
        readouts = torch.tanh(raw_read)

        decay_view = decay_rates.view(1, 1, self.d_model, self.state_size)
        inv_decay_view = torch.reciprocal(decay_view)
        inv_sqrt_state = 1.0 / math.sqrt(self.state_size)
        chunk_outputs: list[torch.Tensor] = []
        scan_step = min(self.chunk_size, 16)

        for start in range(0, sequence_length, scan_step):
            end = min(start + scan_step, sequence_length)
            c_deltas = deltas[:, start:end]
            c_in_drives = input_drives[:, start:end]
            c_inputs = inputs[:, start:end]
            c_readouts = readouts[:, start:end]

            scaled_decay = c_deltas.unsqueeze(-1) * decay_view
            zoh_drives = (-torch.expm1(-scaled_decay) * inv_decay_view) * c_in_drives.unsqueeze(2)
            driven_inputs = zoh_drives * c_inputs.unsqueeze(-1)

            c_out, state = self._scan_chunk(
                scaled_decay=scaled_decay,
                driven_inputs=driven_inputs,
                readouts=c_readouts,
                state=state,
                inv_sqrt_state=inv_sqrt_state,
            )
            chunk_outputs.append(c_out)

        merged_chunks = chunk_outputs[0] if len(chunk_outputs) == 1 else torch.cat(chunk_outputs, dim=1)
        result = merged_chunks * self.output_scale.to(dtype=inputs.dtype)
        if return_state:
            return result, state
        return result


class SelectiveSSMBlock(nn.Module):
    """Pre-norm Causal Conv1d + Chunkwise Selective SSM + SwiGLU block."""

    def __init__(
        self,
        d_model: int,
        state_size: int,
        conv_kernel_size: int,
        ssm_chunk_size: int,
        ffn_expansion: float,
        dropout: float,
        core_dim: int = 0,
    ) -> None:
        super().__init__()
        self.norm = SplitLayerNorm(d_model, core_dim=core_dim)
        self.conv = CausalDepthwiseConv1d(d_model, kernel_size=conv_kernel_size)
        self.ssm = SelectiveDiagonalSSM(
            d_model, state_size, chunk_size=ssm_chunk_size
        )
        self.dropout = nn.Dropout(dropout)
        self.ffn = SwiGLUFFN(
            d_model, expansion=ffn_expansion, dropout=dropout, core_dim=core_dim
        )

    def forward(
        self,
        hidden: torch.Tensor,
        initial_state: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        ssm_state = initial_state[0] if initial_state is not None else None
        conv_state = initial_state[1] if initial_state is not None else None

        normed = self.norm(hidden)
        conv_out, next_conv_state = self.conv(
            normed, conv_state=conv_state, return_state=True
        )
        ssm_out, next_ssm_state = self.ssm(
            F.silu(conv_out), initial_state=ssm_state, return_state=True
        )
        hidden = hidden + self.dropout(ssm_out)
        hidden = self.ffn(hidden)

        if return_state:
            return hidden, (next_ssm_state, next_conv_state)
        return hidden


def _solve_unit_lower_triangular_exact(
    lower_m: torch.Tensor,
    rhs: torch.Tensor,
    eye: torch.Tensor,
) -> torch.Tensor:
    c_len = lower_m.shape[-1]
    if c_len <= 32:
        term = -lower_m
        inv = eye + term
        if c_len > 2:
            term = torch.matmul(term, term)
            inv = inv + torch.matmul(inv, term)
        if c_len > 4:
            term = torch.matmul(term, term)
            inv = inv + torch.matmul(inv, term)
        if c_len > 8:
            term = torch.matmul(term, term)
            inv = inv + torch.matmul(inv, term)
        if c_len > 16:
            term = torch.matmul(term, term)
            inv = inv + torch.matmul(inv, term)
        return torch.matmul(inv, rhs)
    return torch.linalg.solve_triangular(
        eye + lower_m, rhs, upper=False, unitriangular=True
    )


def _gated_delta_chunkwise_scan(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    log_gamma: torch.Tensor,
    memory_state: torch.Tensor,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact linear-time O(N) chunkwise gated delta-rule state scan (supports 500-token sequences)."""
    batch_size, num_heads, seq_len, head_dim = query.shape
    compute_dtype = (
        torch.float32
        if query.dtype in (torch.float16, torch.bfloat16)
        else query.dtype
    )
    state = memory_state.to(dtype=compute_dtype)
    if seq_len >= chunk_size and (seq_len % chunk_size) == 0:
        num_chunks = seq_len // chunk_size
        strict_tril_bool, _, eye = _get_chunk_scan_buffers(
            chunk_size, query.device, compute_dtype
        )
        q_all = query.to(dtype=compute_dtype).view(batch_size, num_heads, num_chunks, chunk_size, head_dim)
        k_all = key.to(dtype=compute_dtype).view(batch_size, num_heads, num_chunks, chunk_size, head_dim)
        v_all = value.to(dtype=compute_dtype).view(batch_size, num_heads, num_chunks, chunk_size, head_dim)
        beta_all = beta.to(dtype=compute_dtype).view(batch_size, num_heads, num_chunks, chunk_size)
        lg_all = log_gamma.to(dtype=compute_dtype).view(batch_size, num_heads, num_chunks, chunk_size)

        cs_all = torch.cumsum(lg_all, dim=-1)
        gamma_end_all = torch.exp(cs_all[..., -1]).unsqueeze(-1).unsqueeze(-1)
        prev_cs_all = cs_all - lg_all
        gamma_before_all = torch.exp(prev_cs_all).unsqueeze(-1)
        prev_diff_all = prev_cs_all.unsqueeze(-1) - cs_all.unsqueeze(-2)
        prev_decay_beta_all = torch.where(
            strict_tril_bool,
            torch.exp(prev_diff_all.clamp(max=0.0)),
            torch.zeros_like(prev_diff_all),
        ) * beta_all.unsqueeze(-2)
        decay_to_end_all = (torch.exp(cs_all[..., -1:] - cs_all) * beta_all).unsqueeze(-1)

        kk_all = torch.matmul(k_all, k_all.transpose(-1, -2))
        lower_m_all = prev_decay_beta_all * kk_all
        qk_all = torch.matmul(q_all, k_all.transpose(-1, -2))
        read_weights_all = prev_decay_beta_all * qk_all

        reads_chunks = torch.empty_like(v_all)
        for c_idx in range(num_chunks):
            k_c = k_all[:, :, c_idx]
            v_c = v_all[:, :, c_idx]
            q_c = q_all[:, :, c_idx]
            gb_c = gamma_before_all[:, :, c_idx]

            rhs = v_c - gb_c * torch.matmul(k_c, state)
            pseudo_u = _solve_unit_lower_triangular_exact(lower_m_all[:, :, c_idx], rhs, eye)

            q_state_read = gb_c * torch.matmul(q_c, state)
            reads_chunks[:, :, c_idx] = q_state_read + torch.matmul(read_weights_all[:, :, c_idx], pseudo_u)

            weighted_u = decay_to_end_all[:, :, c_idx] * pseudo_u
            state = gamma_end_all[:, :, c_idx] * state + torch.matmul(k_c.transpose(-1, -2), weighted_u)

        reads = reads_chunks.reshape(batch_size, num_heads, seq_len, head_dim).to(dtype=query.dtype)
        return reads, state.to(dtype=memory_state.dtype)

    reads = torch.empty_like(value)
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        c_len = end - start

        q_c = query[:, :, start:end, :].to(dtype=compute_dtype)
        k_c = key[:, :, start:end, :].to(dtype=compute_dtype)
        v_c = value[:, :, start:end, :].to(dtype=compute_dtype)
        beta_c = beta[:, :, start:end].to(dtype=compute_dtype)
        lg_c = log_gamma[:, :, start:end].to(dtype=compute_dtype)

        if c_len == 1:
            q_0 = q_c[:, :, 0, :]
            k_0 = k_c[:, :, 0, :]
            v_0 = v_c[:, :, 0, :]
            beta_0 = beta_c[:, :, 0].unsqueeze(-1).unsqueeze(-1)
            gamma_0 = torch.exp(lg_c[:, :, 0]).unsqueeze(-1).unsqueeze(-1)

            qk_0 = torch.stack((q_0, k_0), dim=-2)
            read_and_pred = torch.matmul(qk_0, state)
            reads[:, :, start:end, :] = read_and_pred[:, :, 0:1, :].to(dtype=query.dtype)
            pred_v = read_and_pred[:, :, 1, :]
            err = v_0 - pred_v
            state = gamma_0 * state + beta_0 * (
                k_0.unsqueeze(-1) * err.unsqueeze(-2)
            )
            continue

        strict_tril_bool, _, eye = _get_chunk_scan_buffers(
            c_len, query.device, compute_dtype
        )

        cs = torch.cumsum(lg_c, dim=-1)
        gamma_from_start = torch.exp(cs)
        prev_cs = cs - lg_c
        gamma_before = torch.exp(prev_cs)

        prev_diff = prev_cs.unsqueeze(-1) - cs.unsqueeze(-2)
        prev_decay = torch.where(
            strict_tril_bool,
            torch.exp(prev_diff.clamp(max=0.0)),
            torch.zeros_like(prev_diff),
        )

        kk = torch.matmul(k_c, k_c.transpose(-1, -2))
        lower_m = prev_decay * beta_c.unsqueeze(-2) * kk

        k_state_pred = gamma_before.unsqueeze(-1) * torch.matmul(k_c, state)
        rhs = v_c - k_state_pred
        pseudo_u = _solve_unit_lower_triangular_exact(lower_m, rhs, eye)

        qk = torch.matmul(q_c, k_c.transpose(-1, -2))
        read_weights = prev_decay * beta_c.unsqueeze(-2) * qk
        q_state_read = gamma_before.unsqueeze(-1) * torch.matmul(q_c, state)
        reads[:, :, start:end, :] = (
            q_state_read + torch.matmul(read_weights, pseudo_u)
        ).to(dtype=query.dtype)

        decay_to_end = torch.exp(cs[..., -1:] - cs) * beta_c
        weighted_u = decay_to_end.unsqueeze(-1) * pseudo_u
        end_decay = gamma_from_start[..., -1].unsqueeze(-1).unsqueeze(-1)
        state = end_decay * state + torch.matmul(k_c.transpose(-1, -2), weighted_u)

    return reads, state.to(dtype=memory_state.dtype)


class DeltaRuleAssociativeMemory(nn.Module):
    """Fixed-size recurrent fast-weight memory (O(1) memory per token, zero KV cache)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        conv_kernel_size: int = 3,
        chunk_size: int = 16,
        core_dim: int = 0,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if core_dim > 0 and core_dim % num_heads != 0:
            raise ValueError("core_dim must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.core_dim = int(core_dim)
        self.core_head_dim = (self.core_dim // num_heads) if 0 < self.core_dim < d_model else 0
        self.chunk_size = chunk_size

        self.phrase_mix = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.phrase_mix.weight)
        self.context_mix = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.context_mix.weight, mean=0.0, std=0.02)

        self.gate_conv = CausalDepthwiseConv1d(d_model, kernel_size=conv_kernel_size)
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.beta_projection = nn.Linear(d_model, num_heads)
        self.gamma_projection = nn.Linear(d_model, num_heads)
        self.output_projection = nn.Linear(d_model, d_model)

        nn.init.constant_(self.beta_projection.bias, 0.0)
        nn.init.constant_(self.gamma_projection.bias, 4.0)
        self._fused_bg_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def train(self, mode: bool = True) -> "DeltaRuleAssociativeMemory":
        self._fused_bg_cache = None
        return super().train(mode)

    def _project_inputs(
        self,
        token_stream: torch.Tensor,
        context_hidden: torch.Tensor,
        prev_token: Optional[torch.Tensor] = None,
        conv_state: Optional[torch.Tensor] = None,
        story_gate: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        batch_size, sequence_length, _ = token_stream.shape
        shape = (batch_size, sequence_length, self.num_heads, self.head_dim)

        if prev_token is None:
            prev_raw = token_stream.new_zeros(batch_size, 1, self.d_model)
            prev_local = token_stream.new_zeros(batch_size, 1, self.d_model)
        else:
            typed_prev = prev_token.to(dtype=token_stream.dtype)
            prev_raw = typed_prev[:, 0:1, :]
            prev_local = typed_prev[:, 1:2, :]

        shifted_tokens = torch.cat((prev_raw, token_stream[:, :-1, :]), dim=1)
        local_tokens = token_stream + self.phrase_mix(shifted_tokens)
        shifted_local = torch.cat((prev_local, local_tokens[:, :-1, :]), dim=1)
        next_prev_token = torch.cat(
            (token_stream[:, -1:, :], local_tokens[:, -1:, :]), dim=1
        )

        gate_input = context_hidden + self.context_mix(context_hidden)
        gate_conv_out, next_conv_state = self.gate_conv(
            gate_input, conv_state=conv_state, return_state=True
        )
        gate_features = F.silu(gate_conv_out)

        query = self.query_projection(local_tokens).view(shape).transpose(1, 2)
        key = self.key_projection(shifted_local).view(shape).transpose(1, 2)
        value = self.value_projection(token_stream).view(shape).transpose(1, 2)

        if 0 < self.core_head_dim < self.head_dim:
            q_old = F.normalize(query[..., : self.core_head_dim], p=2.0, dim=-1, eps=1e-6)
            q_new = F.normalize(query[..., self.core_head_dim :], p=2.0, dim=-1, eps=1e-6)
            k_old = F.normalize(key[..., : self.core_head_dim], p=2.0, dim=-1, eps=1e-6)
            k_new = F.normalize(key[..., self.core_head_dim :], p=2.0, dim=-1, eps=1e-6)
            if story_gate is not None:
                sg_heads = story_gate.to(dtype=query.dtype).unsqueeze(1)
                q_new = q_new * sg_heads
                k_new = k_new * sg_heads
            query = torch.cat((q_old, q_new), dim=-1)
            key = torch.cat((k_old, k_new), dim=-1)
        else:
            query = F.normalize(query, p=2.0, dim=-1, eps=1e-6)
            key = F.normalize(key, p=2.0, dim=-1, eps=1e-6)

        if type(self.beta_projection) is nn.Linear and type(self.gamma_projection) is nn.Linear:
            if (
                not self.training
                and self._fused_bg_cache is not None
                and self._fused_bg_cache[0].device == self.beta_projection.weight.device
            ):
                fused_bg_w, fused_bg_b = self._fused_bg_cache
            else:
                fused_bg_w = torch.cat(
                    (self.beta_projection.weight, self.gamma_projection.weight), dim=0
                )
                fused_bg_b = torch.cat(
                    (self.beta_projection.bias, self.gamma_projection.bias), dim=0
                )
                if not self.training:
                    self._fused_bg_cache = (fused_bg_w, fused_bg_b)
            raw_beta, raw_gamma = F.linear(gate_features, fused_bg_w, fused_bg_b).chunk(
                2, dim=-1
            )
        elif (
            type(self.beta_projection) is LoRALinear
            and type(self.gamma_projection) is LoRALinear
        ):
            fused_bg_w = torch.cat(
                (
                    self.beta_projection.base_layer.weight,
                    self.gamma_projection.base_layer.weight,
                ),
                dim=0,
            )
            fused_bg_b = torch.cat(
                (
                    self.beta_projection.base_layer.bias,
                    self.gamma_projection.base_layer.bias,
                ),
                dim=0,
            )
            raw_beta, raw_gamma = F.linear(gate_features, fused_bg_w, fused_bg_b).chunk(
                2, dim=-1
            )
            raw_beta = raw_beta + self.beta_projection.lora_delta(gate_features)
            raw_gamma = raw_gamma + self.gamma_projection.lora_delta(gate_features)
        else:
            raw_beta = self.beta_projection(gate_features)
            raw_gamma = self.gamma_projection(gate_features)

        beta = torch.sigmoid(raw_beta).transpose(1, 2)
        log_gamma = F.logsigmoid(raw_gamma).transpose(1, 2)
        return query, key, value, beta, log_gamma, next_prev_token, next_conv_state

    def forward(
        self,
        token_stream: torch.Tensor,
        context_hidden: Optional[torch.Tensor] = None,
        initial_state: Optional[
            torch.Tensor
            | tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
        ] = None,
        return_state: bool = False,
        story_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if context_hidden is None:
            context_hidden = token_stream
        batch_size, sequence_length, width = token_stream.shape
        state_shape = (batch_size, self.num_heads, self.head_dim, self.head_dim)
        if initial_state is None:
            memory_state = token_stream.new_zeros(state_shape)
            prev_token = None
            conv_state = None
        elif isinstance(initial_state, tuple):
            raw_mem, prev_token, conv_state = initial_state
            memory_state = raw_mem.to(dtype=token_stream.dtype)
        else:
            memory_state = initial_state.to(dtype=token_stream.dtype)
            prev_token = None
            conv_state = None

        query, key, value, beta, log_gamma, next_prev_token, next_conv_state = (
            self._project_inputs(
                token_stream=token_stream,
                context_hidden=context_hidden,
                prev_token=prev_token,
                conv_state=conv_state,
                story_gate=story_gate,
            )
        )
        read_sequence, memory_state = _gated_delta_chunkwise_scan(
            query=query,
            key=key,
            value=value,
            beta=beta,
            log_gamma=log_gamma,
            memory_state=memory_state,
            chunk_size=self.chunk_size,
        )
        read_sequence = read_sequence.transpose(1, 2).contiguous()
        read_sequence = read_sequence.view(batch_size, sequence_length, self.d_model)
        output = self.output_projection(read_sequence)
        if return_state:
            return output, (memory_state, next_prev_token, next_conv_state)
        return output


class GutenbergSSMLayer(nn.Module):
    """100% Pure-SSM Layer: Causal-Conv Selective SSM + Linear-Recurrent Delta Memory + SwiGLU."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        core_dim = config.lateral_core_dim
        self.ssm_block = SelectiveSSMBlock(
            d_model=config.d_model,
            state_size=config.state_size,
            conv_kernel_size=config.conv_kernel_size,
            ssm_chunk_size=config.ssm_chunk_size,
            ffn_expansion=config.ffn_expansion,
            dropout=config.dropout,
            core_dim=core_dim,
        )
        if config.use_associative_memory:
            self.token_memory_norm: Optional[SplitLayerNorm] = SplitLayerNorm(
                config.d_model, core_dim=core_dim
            )
            self.memory_norm: Optional[SplitLayerNorm] = SplitLayerNorm(
                config.d_model, core_dim=core_dim
            )
            self.memory: Optional[DeltaRuleAssociativeMemory] = (
                DeltaRuleAssociativeMemory(
                    d_model=config.d_model,
                    num_heads=config.memory_heads,
                    conv_kernel_size=config.conv_kernel_size,
                    chunk_size=min(16, config.ssm_chunk_size),
                    core_dim=core_dim,
                )
            )
            self.memory_gate: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.0))
            self.memory_ffn: Optional[SwiGLUFFN] = SwiGLUFFN(
                d_model=config.d_model,
                expansion=config.ffn_expansion,
                dropout=config.dropout,
                core_dim=core_dim,
            )
        else:
            self.token_memory_norm = None
            self.memory_norm = None
            self.memory = None
            self.memory_gate = None
            self.memory_ffn = None

    def forward(
        self,
        hidden: torch.Tensor,
        token_embeds: torch.Tensor,
        layer_state: Optional[tuple[Any, Any]] = None,
        return_state: bool = False,
        story_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[Any, Any]]:
        ssm_init = layer_state[0] if layer_state is not None else None
        mem_init = layer_state[1] if layer_state is not None else None

        if return_state:
            hidden, next_ssm_state = self.ssm_block(
                hidden, initial_state=ssm_init, return_state=True
            )
        else:
            hidden = self.ssm_block(
                hidden, initial_state=ssm_init, return_state=False
            )
            next_ssm_state = None

        next_mem_state = None
        if (
            self.memory is not None
            and self.token_memory_norm is not None
            and self.memory_norm is not None
            and self.memory_gate is not None
            and self.memory_ffn is not None
        ):
            if return_state:
                memory_output, next_mem_state = self.memory(
                    token_stream=self.token_memory_norm(token_embeds),
                    context_hidden=self.memory_norm(hidden),
                    initial_state=mem_init,
                    return_state=True,
                    story_gate=story_gate,
                )
            else:
                memory_output = self.memory(
                    token_stream=self.token_memory_norm(token_embeds),
                    context_hidden=self.memory_norm(hidden),
                    initial_state=mem_init,
                    return_state=False,
                    story_gate=story_gate,
                )
            hidden = (
                hidden
                + torch.sigmoid(self.memory_gate).to(dtype=memory_output.dtype)
                * memory_output
            )
            hidden = self.memory_ffn(hidden)

        if return_state:
            return hidden, (next_ssm_state, next_mem_state)
        return hidden


# ==========================================================================
# PURE-SSM 2D/3D IMAGE & VIDEO U-DiS v1.17 + 1D AUDIO U-DiS ENGINES
# ==========================================================================
EXPECTED_BUCKETS: dict[str, tuple[tuple[int, int, int], int, int, list[int]]] = {
    "narrow_128x416": ((4, 52, 16), 128, 416, [128, 416]),
    "mid_192x384": ((4, 48, 24), 192, 384, [192, 384]),
    "standard_256x384": ((4, 48, 32), 256, 384, [256, 384]),
}
DEFAULT_BUCKET_WEIGHTS = "mid_192x384=1.35,narrow_128x416=1.05,standard_256x384=1.00"
DEFAULT_VAE_ID = "stabilityai/sd-vae-ft-mse"


class CrossScan2D:
    """Four-direction spatial cross-scan with learned row/column boundary tokens."""

    @staticmethod
    def cross_scan_with_boundaries(
        x: torch.Tensor,
        row_boundary: torch.Tensor,
        column_boundary: torch.Tensor,
        chunk_size: int = 4,
    ) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected (B,C,H,W), received {tuple(x.shape)}")
        batch, channels, height, width = x.shape
        row_sep = row_boundary.to(device=x.device, dtype=x.dtype).expand(batch, channels, height, 1)
        col_sep = column_boundary.to(device=x.device, dtype=x.dtype).expand(batch, channels, width, 1)
        row_grid = torch.cat((x, row_sep), dim=-1)
        col_grid = torch.cat((x.transpose(2, 3).contiguous(), col_sep), dim=-1)
        row = row_grid.reshape(batch, channels, height * (width + 1))
        col = col_grid.reshape(batch, channels, width * (height + 1))
        valid_length = max(row.shape[-1], col.shape[-1])
        padded_length = math.ceil(valid_length / chunk_size) * chunk_size

        def pad_tail(sequence: torch.Tensor) -> torch.Tensor:
            return F.pad(sequence, (0, padded_length - sequence.shape[-1]))

        return torch.stack(
            (
                pad_tail(row),
                pad_tail(torch.flip(row, dims=(-1,))),
                pad_tail(col),
                pad_tail(torch.flip(col, dims=(-1,))),
            ),
            dim=1,
        )

    @staticmethod
    def cross_merge_with_boundaries(
        y: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        row_length = height * (width + 1)
        col_length = width * (height + 1)
        batch, _, channels, _ = y.shape
        row_fwd = y[:, 0, :, :row_length].reshape(batch, channels, height, width + 1)[..., :width]
        row_rev = torch.flip(y[:, 1, :, :row_length], dims=(-1,)).reshape(
            batch, channels, height, width + 1
        )[..., :width]
        col_fwd = (
            y[:, 2, :, :col_length]
            .reshape(batch, channels, width, height + 1)[..., :height]
            .transpose(2, 3)
            .contiguous()
        )
        col_rev = (
            torch.flip(y[:, 3, :, :col_length], dims=(-1,))
            .reshape(batch, channels, width, height + 1)[..., :height]
            .transpose(2, 3)
            .contiguous()
        )
        return (row_fwd + row_rev + col_fwd + col_rev) * 0.25


class ChunkedDirectionalSSM2D(nn.Module):
    """Four-direction chunked selective SSM with grouped Conv1d & parallel associative scan."""

    def __init__(
        self,
        d_model: int = 32,
        d_state: int = 8,
        dt_rank: int = 8,
        chunk_size: int = 4,
        dt_init_min: float = 1e-3,
        dt_init_max: float = 1e-1,
        dt_init_mode: str = "log_uniform",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dt_rank = dt_rank
        self.chunk_size = chunk_size
        self.num_directions = 4

        a_init = torch.arange(1, d_state + 1, dtype=torch.float32).view(1, 1, d_state)
        self.A_logs = nn.Parameter(torch.log(a_init.expand(4, d_model, d_state).clone()))
        self.D = nn.Parameter(torch.ones(4, d_model))

        projection_width = dt_rank + 2 * d_state
        self.x_proj_weight = nn.Parameter(torch.empty(4, projection_width, d_model))
        for d in range(4):
            nn.init.kaiming_uniform_(self.x_proj_weight[d], a=math.sqrt(5))

        if dt_init_mode == "legacy_zero_bias":
            self.dt_projs = nn.Parameter(torch.randn(4, dt_rank, d_model) * 0.1)
            self.dt_biases = nn.Parameter(torch.zeros(4, d_model))
        else:
            dt = torch.exp(
                torch.empty(4, d_model, dtype=torch.float32).uniform_(
                    math.log(dt_init_min), math.log(dt_init_max)
                )
            )
            self.dt_biases = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
            dt_scale = (dt_rank ** -0.5) * 0.1
            self.dt_projs = nn.Parameter(torch.empty(4, dt_rank, d_model))
            nn.init.uniform_(self.dt_projs, -dt_scale, dt_scale)

    def forward(self, x_scanned: torch.Tensor) -> torch.Tensor:
        batch, directions, channels, length = x_scanned.shape
        if directions != 4 or channels != self.d_model or length % self.chunk_size != 0:
            raise ValueError(
                f"Invalid x_scanned shape {tuple(x_scanned.shape)} for chunk_size={self.chunk_size}"
            )

        chunk = self.chunk_size
        num_chunks = length // chunk
        projection_width = self.dt_rank + 2 * self.d_state

        proj_w = self.x_proj_weight.reshape(4 * projection_width, channels, 1).to(dtype=x_scanned.dtype)
        directional = F.conv1d(
            x_scanned.reshape(batch, 4 * channels, length), proj_w, groups=4
        ).reshape(batch, 4, projection_width, length)
        dt_raw, b_raw, c_raw = torch.split(
            directional, [self.dt_rank, self.d_state, self.d_state], dim=2
        )

        dt_w = self.dt_projs.transpose(1, 2).reshape(4 * channels, self.dt_rank, 1).to(dtype=x_scanned.dtype)
        delta_pre = F.conv1d(
            dt_raw.reshape(batch, 4 * self.dt_rank, length),
            dt_w,
            bias=self.dt_biases.reshape(4 * channels).to(dtype=x_scanned.dtype),
            groups=4,
        ).reshape(batch, 4, channels, length)
        delta = F.softplus(delta_pre)

        x_chunks = x_scanned.reshape(batch, 4, channels, num_chunks, chunk)
        delta_chunks = delta.reshape(batch, 4, channels, num_chunks, chunk)
        b_chunks = b_raw.permute(0, 1, 3, 2).reshape(batch, 4, num_chunks, chunk, self.d_state)
        c_chunks = c_raw.permute(0, 1, 3, 2).reshape(batch, 4, num_chunks, chunk, self.d_state)

        a = -torch.exp(self.A_logs).to(dtype=x_scanned.dtype)
        a_step = torch.exp(delta_chunks.unsqueeze(-1) * a.view(1, 4, channels, 1, 1, self.d_state))
        u_step = delta_chunks.unsqueeze(-1) * b_chunks.unsqueeze(2) * x_chunks.unsqueeze(-1)

        a_intra = a_step
        u_intra = u_step
        stride = 1
        while stride < chunk:
            u_shifted = a_intra[..., stride:, :] * u_intra[..., :-stride, :] + u_intra[..., stride:, :]
            a_shifted = a_intra[..., stride:, :] * a_intra[..., :-stride, :]
            u_intra = torch.cat((u_intra[..., :stride, :], u_shifted), dim=4)
            a_intra = torch.cat((a_intra[..., :stride, :], a_shifted), dim=4)
            stride <<= 1

        if num_chunks == 1:
            all_states = u_intra
        else:
            chunk_end_a = a_intra[..., -1, :]
            chunk_end_u = u_intra[..., -1, :]
            state = torch.zeros(
                batch, 4, channels, self.d_state,
                device=x_scanned.device,
                dtype=x_scanned.dtype,
            )
            init_states: list[torch.Tensor] = [state]
            for m in range(num_chunks - 1):
                state = chunk_end_a[:, :, :, m] * state + chunk_end_u[:, :, :, m]
                init_states.append(state)
            init_tensor = torch.stack(init_states, dim=3)
            all_states = a_intra * init_tensor.unsqueeze(4) + u_intra

        y = (all_states * c_chunks.unsqueeze(2)).sum(dim=-1)
        y = y + x_chunks * self.D.view(1, 4, channels, 1, 1)
        return y.reshape(batch, 4, channels, length)


class Learned2DPositionEmbedding(nn.Module):
    """Resolution-adaptive 2D positional embedding with bicubic interpolation."""

    def __init__(self, base_grid: tuple[int, int], embed_dim: int) -> None:
        super().__init__()
        self.base_grid = (int(base_grid[0]), int(base_grid[1]))
        self.embed_dim = int(embed_dim)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.embed_dim, self.base_grid[0], self.base_grid[1])
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, tokens: torch.Tensor, grid_size: tuple[int, int]) -> torch.Tensor:
        gh, gw = int(grid_size[0]), int(grid_size[1])
        if (gh, gw) == self.base_grid:
            pos = self.pos_embed
        else:
            pos = F.interpolate(
                self.pos_embed, size=(gh, gw), mode="bicubic", align_corners=False
            )
        pos_tokens = pos.flatten(2).transpose(1, 2).to(dtype=tokens.dtype)
        return tokens + pos_tokens


class VisionSSMResidualBlock(nn.Module):
    """Bidirectional Vision-Mamba selective SSM block with AdaLN conditioning (zero attention)."""

    def __init__(self, d_model: int, d_state: int, condition_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.fwd_ssm = SelectiveDiagonalSSM(d_model=d_model, state_size=d_state, chunk_size=16)
        self.rev_ssm = SelectiveDiagonalSSM(d_model=d_model, state_size=d_state, chunk_size=16)
        self.out_proj = nn.Linear(d_model, d_model)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(condition_dim, d_model * 3))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)
        with torch.no_grad():
            self.adaLN[-1].bias[2 * d_model : 3 * d_model].fill_(0.05)

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaLN(condition).chunk(3, dim=-1)
        normed = self.norm(tokens) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        fwd_out = self.fwd_ssm(normed)
        rev_out = torch.flip(self.rev_ssm(torch.flip(normed, dims=(1,))), dims=(1,))
        mixed = self.out_proj(0.5 * (fwd_out + rev_out))
        return tokens + gate.unsqueeze(1) * mixed


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding followed by a two-layer MLP."""

    def __init__(
        self,
        hidden_dim: int,
        frequency_embedding_size: int = 256,
        timestep_scale: float = 1000.0,
    ) -> None:
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.timestep_scale = float(timestep_scale)
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.frequency_embedding_size // 2
        exponent = math.log(10000.0) / max(1, half_dim - 1)
        frequencies = torch.exp(
            torch.arange(half_dim, device=t.device, dtype=torch.float32) * -exponent
        )
        angles = t.reshape(-1, 1).float() * self.timestep_scale * frequencies.reshape(1, -1)
        emb = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        return self.mlp(emb)


class DiSBlock2D(nn.Module):
    """AdaLN-Zero spatial SSM residual block with 4-way boundary cross-scan."""

    def __init__(
        self,
        d_model: int,
        d_state: int,
        dt_rank: int,
        chunk_size: int = 4,
        dt_init_min: float = 1e-3,
        dt_init_max: float = 1e-1,
        dt_init_mode: str = "log_uniform",
        ssm_gate_init: float = 0.025,
        mlp_gate_init: float = 0.025,
        spatial_ssm_expand: int = 2,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        ssm_width = d_model * max(1, spatial_ssm_expand)
        self.ssm_in_proj = nn.Conv2d(d_model, 2 * ssm_width, kernel_size=1, bias=True)
        self.ssm_local_conv = nn.Conv2d(
            ssm_width, ssm_width, kernel_size=3, padding=1, groups=ssm_width, bias=True
        )
        self.scan_row_boundary = nn.Parameter(torch.zeros(1, ssm_width, 1, 1))
        self.scan_column_boundary = nn.Parameter(torch.zeros(1, ssm_width, 1, 1))
        self.ssm = ChunkedDirectionalSSM2D(
            d_model=ssm_width,
            d_state=d_state,
            dt_rank=dt_rank,
            chunk_size=chunk_size,
            dt_init_min=dt_init_min,
            dt_init_max=dt_init_max,
            dt_init_mode=dt_init_mode,
        )
        self.ssm_out_norm = nn.LayerNorm(ssm_width, eps=1e-6)
        self.ssm_out_proj = nn.Conv2d(ssm_width, d_model, kernel_size=1, bias=True)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model * 6),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        with torch.no_grad():
            bias = self.adaLN_modulation[-1].bias
            bias[2 * d_model : 3 * d_model].fill_(ssm_gate_init)
            bias[5 * d_model : 6 * d_model].fill_(mlp_gate_init)

    def forward_map(self, grid_x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = grid_x.shape
        nhwc = grid_x.permute(0, 2, 3, 1)
        shift_ssm, scale_ssm, gate_ssm, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(condition).chunk(6, dim=-1)
        )
        norm1 = self.norm1(nhwc) * (1.0 + scale_ssm[:, None, None, :]) + shift_ssm[:, None, None, :]
        grid = norm1.permute(0, 3, 1, 2).contiguous()

        content, gate = self.ssm_in_proj(grid).chunk(2, dim=1)
        content = F.silu(self.ssm_local_conv(content))
        scanned = CrossScan2D.cross_scan_with_boundaries(
            content, self.scan_row_boundary, self.scan_column_boundary, self.ssm.chunk_size
        )
        processed = self.ssm(scanned)
        merged = CrossScan2D.cross_merge_with_boundaries(processed, height, width)
        merged = self.ssm_out_norm(merged.permute(0, 2, 3, 1)) * F.silu(gate.permute(0, 2, 3, 1))
        merged = self.ssm_out_proj(merged.permute(0, 3, 1, 2).contiguous())

        grid_x = grid_x + gate_ssm[:, :, None, None] * merged
        norm2 = (
            self.norm2(grid_x.permute(0, 2, 3, 1)) * (1.0 + scale_mlp[:, None, None, :])
            + shift_mlp[:, None, None, :]
        )
        mlp_out = self.mlp(norm2).permute(0, 3, 1, 2).contiguous()
        return grid_x + gate_mlp[:, :, None, None] * mlp_out

    def forward(self, x: torch.Tensor, condition: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, _, channels = x.shape
        grid = x.reshape(batch, height, width, channels).permute(0, 3, 1, 2).contiguous()
        out_grid = self.forward_map(grid, condition)
        return out_grid.permute(0, 2, 3, 1).reshape(batch, height * width, channels)


class UDiSSpatialTemporalEngine(nn.Module):
    """Symmetric U-DiS v1.17 Hierarchical Vision-Mamba Pure-SSM for 2D Images & 3D Videos."""

    def __init__(self, config: UDiSConfig) -> None:
        super().__init__()
        self.config = config
        width = config.d_model
        self.in_channels = config.in_channels
        self.patch_size = config.patch_size
        self.d_model = width

        self.patch_embed = nn.Conv2d(
            config.in_channels, width, kernel_size=config.patch_size, stride=config.patch_size
        )
        self.t_embedder = TimestepEmbedder(
            width,
            config.frequency_embedding_size,
            timestep_scale=config.timestep_scale,
        )

        self.vision_position = Learned2DPositionEmbedding(
            base_grid=(config.vision_mamba_base_grid_height, config.vision_mamba_base_grid_width),
            embed_dim=width,
        )
        self.vision_position_gain = nn.Parameter(torch.tensor(config.vision_mamba_position_gain_init))

        self.vision_mid_dwconv = nn.Conv2d(width, width, kernel_size=3, padding=1, groups=width, bias=True)
        nn.init.zeros_(self.vision_mid_dwconv.weight)
        nn.init.zeros_(self.vision_mid_dwconv.bias)
        self.vision_mid_gate = nn.Parameter(torch.tensor(config.vision_spatial_conv_gate_init))
        self.vision_mid_position = Learned2DPositionEmbedding(
            base_grid=(
                max(1, config.vision_mamba_base_grid_height // config.vision_mamba_mid_context_factor),
                max(1, config.vision_mamba_base_grid_width // config.vision_mamba_mid_context_factor),
            ),
            embed_dim=width,
        )
        self.vision_mid_position_gain = nn.Parameter(torch.tensor(config.vision_mamba_mid_position_gain_init))
        self.vision_mid_bidir_block = VisionSSMResidualBlock(
            d_model=width, d_state=config.d_state, condition_dim=width
        )
        self.vision_mid_bidir_gate = nn.Parameter(torch.tensor(config.vision_mamba_mid_context_gate_init))

        self.vision_global_dwconv = nn.Conv2d(width, width, kernel_size=3, padding=1, groups=width, bias=True)
        nn.init.zeros_(self.vision_global_dwconv.weight)
        nn.init.zeros_(self.vision_global_dwconv.bias)
        self.vision_global_gate = nn.Parameter(torch.tensor(config.vision_spatial_conv_gate_init))
        self.vision_bidir_block = VisionSSMResidualBlock(
            d_model=width, d_state=config.d_state, condition_dim=width
        )
        self.vision_bidir_gate = nn.Parameter(torch.tensor(config.vision_mamba_context_gate_init))

        block_kwargs = dict(
            d_model=width,
            d_state=config.d_state,
            dt_rank=config.dt_rank,
            chunk_size=config.chunk_size,
            dt_init_min=config.dt_init_min,
            dt_init_max=config.dt_init_max,
            dt_init_mode=config.dt_init_mode,
            ssm_gate_init=config.ssm_gate_init,
            mlp_gate_init=config.mlp_gate_init,
            spatial_ssm_expand=config.spatial_ssm_expand,
        )
        self.blocks = nn.ModuleList([DiSBlock2D(**block_kwargs) for _ in range(config.depth)])

        self.down_mid = nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1)
        self.encoder_mid = DiSBlock2D(**block_kwargs)
        self.down_global = nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1)
        self.bottleneck = DiSBlock2D(**block_kwargs)

        self.up_mid = nn.Conv2d(width, width, kernel_size=1)
        self.decoder_mid = DiSBlock2D(**block_kwargs)
        self.up_fine = nn.Conv2d(width, width, kernel_size=1)
        self.decoder_fine = DiSBlock2D(**block_kwargs)
        self.skip_mid_gate = nn.Parameter(torch.tensor(config.udis_skip_gate_init))
        self.skip_fine_gate = nn.Parameter(torch.tensor(config.udis_skip_gate_init))

        self.output_adapter = nn.Conv2d(width, width, kernel_size=1)
        nn.init.normal_(self.output_adapter.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.output_adapter.bias)
        self.output_gate = nn.Parameter(torch.tensor(config.udis_output_gate_init))

        if config.enable_temporal_ssm:
            self.temporal_norm: Optional[nn.LayerNorm] = nn.LayerNorm(width, eps=1e-6)
            self.temporal_ssm: Optional[SelectiveDiagonalSSM] = SelectiveDiagonalSSM(
                d_model=width, state_size=config.d_state, chunk_size=16
            )
            self.temporal_gate: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(config.temporal_gate_init)
            )
        else:
            self.temporal_norm = None
            self.temporal_ssm = None
            self.temporal_gate = None

        self.cond_proj = nn.Linear(width, width)
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)

        self.final_norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.final_linear = nn.Linear(width, config.patch_size * config.patch_size * config.in_channels)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 2))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

    def unpatchify(self, x: torch.Tensor, grid_height: int, grid_width: int) -> torch.Tensor:
        patch = self.patch_size
        channels = self.in_channels
        batch = x.shape[0]
        x = x.reshape(batch, grid_height, grid_width, patch, patch, channels)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(batch, channels, grid_height * patch, grid_width * patch)

    def _apply_vision_context(
        self, feature_map: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        batch, _, height, width = feature_map.shape
        mid_factor = self.config.vision_mamba_mid_context_factor
        if height % mid_factor == 0 and width % mid_factor == 0:
            mid = F.avg_pool2d(feature_map, kernel_size=mid_factor, stride=mid_factor)
            mid = mid + self.vision_mid_gate * self.vision_mid_dwconv(mid)
            mh, mw = mid.shape[-2:]
            tokens = mid.flatten(2).transpose(1, 2)
            positioned = self.vision_mid_position(tokens, (mh, mw))
            tokens = tokens + self.vision_mid_position_gain * (positioned - tokens)
            tokens = self.vision_mid_bidir_block(tokens, condition)
            mid_context = tokens.transpose(1, 2).reshape(batch, self.d_model, mh, mw)
            feature_map = feature_map + self.vision_mid_bidir_gate * F.interpolate(
                mid_context, size=(height, width), mode="bilinear", align_corners=False
            )

        coarse_factor = self.config.vision_mamba_coarse_factor
        if height % coarse_factor == 0 and width % coarse_factor == 0:
            coarse = F.avg_pool2d(feature_map, kernel_size=coarse_factor, stride=coarse_factor)
            coarse = coarse + self.vision_global_gate * self.vision_global_dwconv(coarse)
            ch, cw = coarse.shape[-2:]
            coarse_tokens = coarse.flatten(2).transpose(1, 2)
            coarse_tokens = self.vision_bidir_block(coarse_tokens, condition)
            coarse_map = coarse_tokens.transpose(1, 2).reshape(batch, self.d_model, ch, cw)
            feature_map = feature_map + self.vision_bidir_gate * F.interpolate(
                coarse_map, size=(height, width), mode="bilinear", align_corners=False
            )
        return feature_map

    def forward(
        self,
        x_latents: torch.Tensor,
        t: torch.Tensor,
        cond_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        is_video = x_latents.ndim == 5
        if is_video:
            b_orig, frames, channels, height, width = x_latents.shape
            x_2d = x_latents.reshape(b_orig * frames, channels, height, width)
            t_2d = t.repeat_interleave(frames) if t.shape[0] == b_orig else t
        elif x_latents.ndim == 4:
            b_orig, channels, height, width = x_latents.shape
            frames = 1
            x_2d = x_latents
            t_2d = t
        else:
            raise ValueError("x_latents must have shape (B,C,H,W) or (B,T,C,H,W)")

        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, received {channels}")
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("Spatial dimensions must be divisible by patch_size")

        grid_h = height // self.patch_size
        grid_w = width // self.patch_size
        if grid_h < 4 or grid_w < 4 or (grid_h % 4) != 0 or (grid_w % 4) != 0:
            raise ValueError(f"Patch grid ({grid_h}x{grid_w}) must be >= 4x4 and divisible by 4")

        batch_2d = x_2d.shape[0]
        embedded = self.patch_embed(x_2d)
        condition = self.t_embedder(t_2d)
        if cond_emb is not None:
            cond_2d = (
                cond_emb.repeat_interleave(frames, dim=0)
                if (is_video and cond_emb.shape[0] == b_orig)
                else cond_emb
            )
            condition = condition + self.cond_proj(cond_2d.to(dtype=condition.dtype))

        tokens = embedded.flatten(2).transpose(1, 2)
        positioned = self.vision_position(tokens, (grid_h, grid_w))
        tokens = tokens + self.vision_position_gain * (positioned - tokens)
        feature_map = tokens.transpose(1, 2).reshape(batch_2d, self.d_model, grid_h, grid_w)
        feature_map = self._apply_vision_context(feature_map, condition)

        fine_skip = feature_map
        for block in self.blocks:
            fine_skip = block.forward_map(fine_skip, condition)

        mid = self.encoder_mid.forward_map(self.down_mid(fine_skip), condition)
        mh, mw = mid.shape[-2:]
        low = self.bottleneck.forward_map(self.down_global(mid), condition)

        up_mid = F.interpolate(low, size=(mh, mw), mode="bilinear", align_corners=False)
        up_mid = self.up_mid(up_mid) + self.skip_mid_gate * mid
        dec_mid = self.decoder_mid.forward_map(up_mid, condition)

        up_fine = F.interpolate(dec_mid, size=(grid_h, grid_w), mode="bilinear", align_corners=False)
        up_fine = self.up_fine(up_fine) + self.skip_fine_gate * fine_skip
        dec_fine = self.decoder_fine.forward_map(up_fine, condition)

        refined = fine_skip + self.output_gate * self.output_adapter(dec_fine)

        if is_video and frames > 1 and self.temporal_ssm is not None and self.temporal_norm is not None and self.temporal_gate is not None:
            spatial_tokens = grid_h * grid_w
            seq_view = (
                refined.reshape(b_orig, frames, self.d_model, spatial_tokens)
                .permute(0, 3, 1, 2)
                .reshape(b_orig * spatial_tokens, frames, self.d_model)
            )
            t_out = self.temporal_ssm(self.temporal_norm(seq_view))
            seq_view = seq_view + self.temporal_gate * t_out
            refined = (
                seq_view.reshape(b_orig, spatial_tokens, frames, self.d_model)
                .permute(0, 2, 3, 1)
                .reshape(batch_2d, self.d_model, grid_h, grid_w)
            )

        output_tokens = refined.flatten(2).transpose(1, 2)
        shift, scale = self.final_adaLN(condition).chunk(2, dim=-1)
        output_tokens = self.final_norm(output_tokens) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        output = self.final_linear(output_tokens)
        out_2d = self.unpatchify(output, grid_h, grid_w)
        if is_video:
            return out_2d.reshape(b_orig, frames, channels, height, width)
        return out_2d


class UDiS1DAudioEngine(nn.Module):
    """Symmetric 1D U-DiS Bidirectional Selective SSM for Audio/Mel-Spectrogram Generation."""

    def __init__(self, config: AudioUDiSConfig) -> None:
        super().__init__()
        self.config = config
        width = config.d_model
        self.in_channels = config.in_channels
        self.patch_size = config.patch_size
        self.d_model = width

        self.patch_embed = nn.Conv1d(
            config.in_channels, width, kernel_size=config.patch_size, stride=config.patch_size
        )
        self.t_embedder = TimestepEmbedder(
            width, config.frequency_embedding_size, timestep_scale=config.timestep_scale
        )
        self.cond_proj = nn.Linear(width, width)
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)

        self.local_dwconv = nn.Conv1d(width, width, kernel_size=3, padding=1, groups=width)
        self.blocks = nn.ModuleList(
            [VisionSSMResidualBlock(d_model=width, d_state=config.d_state, condition_dim=width) for _ in range(config.depth)]
        )
        self.down_mid = nn.Conv1d(width, width, kernel_size=3, stride=2, padding=1)
        self.encoder_mid = VisionSSMResidualBlock(d_model=width, d_state=config.d_state, condition_dim=width)
        self.down_global = nn.Conv1d(width, width, kernel_size=3, stride=2, padding=1)
        self.bottleneck = VisionSSMResidualBlock(d_model=width, d_state=config.d_state, condition_dim=width)

        self.up_mid = nn.Conv1d(width, width, kernel_size=1)
        self.decoder_mid = VisionSSMResidualBlock(d_model=width, d_state=config.d_state, condition_dim=width)
        self.up_fine = nn.Conv1d(width, width, kernel_size=1)
        self.decoder_fine = VisionSSMResidualBlock(d_model=width, d_state=config.d_state, condition_dim=width)

        self.skip_mid_gate = nn.Parameter(torch.tensor(config.skip_gate_init))
        self.skip_fine_gate = nn.Parameter(torch.tensor(config.skip_gate_init))
        self.output_adapter = nn.Conv1d(width, width, kernel_size=1)
        nn.init.normal_(self.output_adapter.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.output_adapter.bias)
        self.output_gate = nn.Parameter(torch.tensor(config.output_gate_init))

        self.final_norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.final_linear = nn.Linear(width, config.patch_size * config.in_channels)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 2))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

    def forward(
        self,
        x_audio: torch.Tensor,
        t: torch.Tensor,
        cond_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x_audio.ndim != 3:
            raise ValueError(f"Expected (B, C, L) audio latents, received {tuple(x_audio.shape)}")
        batch, channels, length = x_audio.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, received {channels}")
        if length % self.patch_size != 0 or (length // self.patch_size) < 4 or (length // self.patch_size) % 4 != 0:
            raise ValueError(f"Audio length ({length}) must be divisible by 4 * patch_size")

        condition = self.t_embedder(t)
        if cond_emb is not None:
            condition = condition + self.cond_proj(cond_emb.to(dtype=condition.dtype))

        feat = self.patch_embed(x_audio)
        feat = feat + F.silu(self.local_dwconv(feat))
        tokens = feat.transpose(1, 2)
        for block in self.blocks:
            tokens = block(tokens, condition)
        fine_skip = tokens.transpose(1, 2)

        mid = self.down_mid(fine_skip)
        mid = self.encoder_mid(mid.transpose(1, 2), condition).transpose(1, 2)
        low = self.down_global(mid)
        low = self.bottleneck(low.transpose(1, 2), condition).transpose(1, 2)

        up_mid = F.interpolate(low, size=mid.shape[-1], mode="linear", align_corners=False)
        up_mid = self.up_mid(up_mid) + self.skip_mid_gate * mid
        dec_mid = self.decoder_mid(up_mid.transpose(1, 2), condition).transpose(1, 2)

        up_fine = F.interpolate(dec_mid, size=fine_skip.shape[-1], mode="linear", align_corners=False)
        up_fine = self.up_fine(up_fine) + self.skip_fine_gate * fine_skip
        dec_fine = self.decoder_fine(up_fine.transpose(1, 2), condition).transpose(1, 2)

        refined = fine_skip + self.output_gate * self.output_adapter(dec_fine)
        out_tokens = refined.transpose(1, 2)
        shift, scale = self.final_adaLN(condition).chunk(2, dim=-1)
        out_tokens = self.final_norm(out_tokens) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        out = self.final_linear(out_tokens)
        return (
            out.reshape(batch, length // self.patch_size, self.patch_size, self.in_channels)
            .permute(0, 3, 1, 2)
            .reshape(batch, self.in_channels, length)
        )


def heun_rollout_to_endpoint(
    model: nn.Module,
    x_start: torch.Tensor,
    t_start: torch.Tensor,
    initial_velocity: torch.Tensor,
    rollout_steps: int = 4,
) -> torch.Tensor:
    current_x = x_start
    current_t = t_start
    current_velocity = initial_velocity
    step_size = (1.0 - t_start) / float(rollout_steps)
    expand_dims = (1,) * (x_start.ndim - 1)

    for step_index in range(rollout_steps):
        next_t = (current_t + step_size).clamp(max=1.0)
        step_view = step_size.view(-1, *expand_dims)
        euler_state = current_x + step_view * current_velocity
        euler_velocity = model(euler_state, next_t).float()
        current_x = current_x + 0.5 * step_view * (current_velocity + euler_velocity)
        current_t = next_t
        if step_index + 1 < rollout_steps:
            current_velocity = model(current_x, current_t).float()
    return current_x


@torch.inference_mode()
def sample_heun_rectified_flow(
    model: nn.Module,
    noise: torch.Tensor,
    steps: int = 16,
) -> torch.Tensor:
    x = noise.float().clone()
    batch = x.shape[0]
    dt = 1.0 / float(steps)
    was_training = model.training
    model.eval()
    try:
        for i in range(steps):
            t = torch.full((batch,), i / float(steps), device=x.device, dtype=torch.float32)
            next_t = torch.full((batch,), (i + 1) / float(steps), device=x.device, dtype=torch.float32)
            v1 = model(x, t).float()
            v2 = model(x + dt * v1, next_t).float()
            x = x + 0.5 * dt * (v1 + v2)
    finally:
        model.train(was_training)
    return x


# ==========================================================================
# UNIFIED PURE-SSM BACKBONE (TEXT + MATH + IMAGE + VIDEO + AUDIO)
# ==========================================================================
class GutenbergUnifiedSSM(nn.Module):
    """100% Pure-SSM Multimodal Architecture (No Attention): Text, Math, Image, Video & Audio."""

    def __init__(
        self,
        config: ModelConfig,
        tokenizer: Optional[BaseTokenizer] = None,
        gradient_checkpointing: bool = False,
        udis_config: Optional[UDiSConfig] = None,
        audio_config: Optional[AudioUDiSConfig] = None,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.tokenizer: BaseTokenizer = (
            tokenizer if tokenizer is not None else ByteLevelTokenizer()
        )
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(
            self.token_embedding.weight, mean=0.0, std=1.0 / math.sqrt(config.d_model)
        )
        self.layers = nn.ModuleList(
            [GutenbergSSMLayer(config) for _ in range(config.num_layers)]
        )
        self.final_norm = SplitLayerNorm(
            config.d_model, core_dim=config.lateral_core_dim
        )
        self.language_model_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.language_model_head.weight = self.token_embedding.weight

        # Optional Pure-SSM Multimodal U-DiS Branches
        self.udis_config = udis_config
        self.vision_engine: Optional[UDiSSpatialTemporalEngine] = (
            UDiSSpatialTemporalEngine(udis_config) if udis_config is not None else None
        )
        self.audio_config = audio_config
        self.audio_engine: Optional[UDiS1DAudioEngine] = (
            UDiS1DAudioEngine(audio_config) if audio_config is not None else None
        )

        self._story_prefix_lower = tuple(p.lower() for p in config.story_prefixes if p)
        self._math_prefix_lower = tuple(p.lower() for p in MATH_DOMAIN_PREFIXES)

    def _is_story_doc_tokens(self, doc_tokens: list[int]) -> bool:
        if not doc_tokens:
            return False
        head_text = self.tokenizer.decode(doc_tokens[:16], skip_special=True).lstrip().lower()
        if not head_text:
            return False
        if any(head_text.startswith(mp) for mp in self._math_prefix_lower):
            return False
        if any(head_text.startswith(sp) for sp in self._story_prefix_lower):
            return True
        return True

    def compute_story_gate(self, input_ids: torch.Tensor) -> Optional[torch.Tensor]:
        has_lateral = (0 < self.config.lateral_core_dim < self.config.d_model) or (
            0 < self.config.lateral_core_layers < self.config.num_layers
        )
        if not has_lateral:
            return None
        batch_size, seq_len = input_ids.shape
        gate = torch.zeros((batch_size, seq_len, 1), device=input_ids.device, dtype=torch.float32)
        rows = input_ids.detach().cpu().tolist()
        for b, row in enumerate(rows):
            pos = 0
            while pos < seq_len:
                while pos < seq_len and row[pos] in (PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID):
                    pos += 1
                if pos >= seq_len:
                    break
                doc_start = pos
                while pos < seq_len and row[pos] not in (PAD_TOKEN_ID, EOS_TOKEN_ID):
                    pos += 1
                doc_end = pos
                if self._is_story_doc_tokens(row[doc_start:doc_end]):
                    gate[b, doc_start:doc_end, 0] = 1.0
        return gate

    def encode_text_condition(self, prompt_ids: torch.Tensor, target_dim: int) -> torch.Tensor:
        """Pool final Pure-SSM hidden states into a conditioning vector for Image/Video/Audio U-DiS."""
        token_embeds = self.token_embedding(prompt_ids)
        hidden = token_embeds
        for layer in self.layers:
            hidden = layer(hidden, token_embeds=token_embeds)
        pooled = self.final_norm(hidden).mean(dim=1)
        if pooled.shape[-1] == target_dim:
            return pooled
        if pooled.shape[-1] > target_dim:
            return pooled[:, :target_dim]
        return F.pad(pooled, (0, target_dim - pooled.shape[-1]))

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        state: Optional[list[tuple[Any, Any]]] = None,
        return_state: bool = False,
        validate_inputs: bool = True,
        story_gate: Optional[torch.Tensor] = None,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, list[tuple[Any, Any]]]
    ):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use an integer dtype")
        if input_ids.numel() == 0:
            raise ValueError("input_ids must not be empty")
        if validate_inputs:
            if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
                raise ValueError("input_ids contain token IDs outside the configured vocabulary")
        if state is not None and len(state) != len(self.layers):
            raise ValueError(f"Expected {len(self.layers)} layer states, got {len(state)}")

        active_story_gate = (
            story_gate if story_gate is not None else self.compute_story_gate(input_ids)
        )
        for mod in self.layers.modules():
            if isinstance(mod, LoRALinear):
                mod._story_gate = active_story_gate
        token_embeds = self.token_embedding(input_ids)
        hidden = token_embeds
        next_states: list[tuple[Any, Any]] = []
        use_ckpt = (
            self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and state is None
            and not return_state
        )
        core_layers = self.config.lateral_core_layers

        for idx, layer in enumerate(self.layers):
            is_extension_layer = 0 < core_layers <= idx
            prev_hidden = hidden if is_extension_layer else None
            if use_ckpt:
                hidden = torch_checkpoint(
                    layer,
                    hidden,
                    token_embeds,
                    None,
                    False,
                    active_story_gate,
                    use_reentrant=False,
                )
            elif return_state:
                layer_init = state[idx] if state is not None else None
                hidden, next_layer_state = layer(
                    hidden,
                    token_embeds=token_embeds,
                    layer_state=layer_init,
                    return_state=True,
                    story_gate=active_story_gate,
                )
                next_states.append(next_layer_state)
            else:
                layer_init = state[idx] if state is not None else None
                hidden = layer(
                    hidden,
                    token_embeds=token_embeds,
                    layer_state=layer_init,
                    return_state=False,
                    story_gate=active_story_gate,
                )
            if is_extension_layer and prev_hidden is not None and active_story_gate is not None:
                sg = active_story_gate.to(dtype=hidden.dtype)
                hidden = prev_hidden + sg * (hidden - prev_hidden)

        hidden = self.final_norm(hidden)
        core_dim = self.config.lateral_core_dim
        if 0 < core_dim < self.config.d_model and active_story_gate is not None:
            head_w = self.language_model_head.weight
            old_logits = F.linear(hidden[..., :core_dim], head_w[:, :core_dim])
            new_logits = F.linear(hidden[..., core_dim:], head_w[:, core_dim:])
            sg = active_story_gate.to(dtype=old_logits.dtype)
            logits = old_logits + sg * new_logits
        else:
            logits = self.language_model_head(hidden)

        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same [batch, sequence] shape as input_ids")
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size).float(),
                labels.reshape(-1).long(),
                ignore_index=PAD_TOKEN_ID,
            )
            return logits, loss

        if return_state:
            return logits, next_states
        return logits

    def memory_gate_summary(self) -> list[float]:
        gates: list[float] = []
        for layer in self.layers:
            if layer.memory_gate is not None:
                gates.append(round(float(torch.sigmoid(layer.memory_gate).item()), 4))
        return gates

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_token_id: Optional[int] = EOS_TOKEN_ID,
        repetition_penalty: float = 1.0,
        repetition_window: int = 64,
        no_repeat_ngram_size: int = 0,
    ) -> torch.Tensor:
        """O(1)-per-token stateful Pure-SSM autoregressive generation (500-token window compatible)."""
        if prompt_ids.ndim != 2 or prompt_ids.shape[1] < 1:
            raise ValueError("prompt_ids must have shape [batch, prompt_len >= 1]")
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be >= 1.0")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size must be >= 0")

        was_training = self.training
        self.eval()

        # Keep prompt within configured max_seq_len (default 500 tokens)
        if prompt_ids.shape[1] > self.config.max_seq_len:
            prompt_ids = prompt_ids[:, -self.config.max_seq_len :]

        prompt_story_gate = self.compute_story_gate(prompt_ids)
        step_story_gate = prompt_story_gate[:, -1:, :] if prompt_story_gate is not None else None
        logits, state = self.forward(
            prompt_ids,
            state=None,
            return_state=True,
            validate_inputs=True,
            story_gate=prompt_story_gate,
        )
        history_ids = prompt_ids
        next_logits = logits[:, -1, :].float()
        batch_size_gen = prompt_ids.shape[0]
        hist_lists: list[list[int]] = [prompt_ids[b].tolist() for b in range(batch_size_gen)]
        ngram_maps: list[dict[tuple[int, ...], set[int]]] = []
        if no_repeat_ngram_size >= 2:
            n_g = no_repeat_ngram_size
            for b in range(batch_size_gen):
                nmap: dict[tuple[int, ...], set[int]] = {}
                row = hist_lists[b]
                for i in range(max(0, len(row) - n_g + 1)):
                    tok = row[i + n_g - 1]
                    if tok >= SPECIAL_TOKENS:
                        nmap.setdefault(tuple(row[i : i + n_g - 1]), set()).add(tok)
                ngram_maps.append(nmap)

        allowed_new = min(max_new_tokens, max(1, self.config.max_seq_len - prompt_ids.shape[1]))
        for _ in range(allowed_new):
            if repetition_penalty <= 1.0 and no_repeat_ngram_size < 2:
                guarded_logits = next_logits
            else:
                guarded_logits = next_logits.clone()
                for b in range(batch_size_gen):
                    row = hist_lists[b]
                    if repetition_penalty > 1.0:
                        win = row[-repetition_window:] if repetition_window > 0 else row
                        for tid in set(win):
                            if tid >= SPECIAL_TOKENS:
                                val = guarded_logits[b, tid]
                                guarded_logits[b, tid] = (
                                    val * repetition_penalty if val < 0.0 else val / repetition_penalty
                                )
                    if no_repeat_ngram_size >= 2 and len(row) >= no_repeat_ngram_size - 1:
                        prefix = tuple(row[-(no_repeat_ngram_size - 1) :])
                        for banned_tok in ngram_maps[b].get(prefix, ()):
                            guarded_logits[b, banned_tok] = float("-inf")
                    if torch.isneginf(guarded_logits[b]).all().item():
                        guarded_logits[b] = next_logits[b]
            if temperature <= 0.0:
                next_token = guarded_logits.nan_to_num(nan=-1e9).argmax(dim=-1, keepdim=True)
            else:
                scaled = guarded_logits / temperature
                if 0 < top_k < scaled.shape[-1]:
                    top_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                    cutoff = top_vals[:, -1:].expand_as(scaled)
                    scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                if not torch.isfinite(probs).all().item():
                    next_token = guarded_logits.nan_to_num(nan=-1e9).argmax(dim=-1, keepdim=True)
                else:
                    next_token = torch.multinomial(probs, num_samples=1)

            history_ids = torch.cat((history_ids, next_token), dim=1)
            for b in range(batch_size_gen):
                new_tok = int(next_token[b, 0].item())
                row = hist_lists[b]
                if no_repeat_ngram_size >= 2 and new_tok >= SPECIAL_TOKENS and len(row) >= no_repeat_ngram_size - 1:
                    ngram_maps[b].setdefault(tuple(row[-(no_repeat_ngram_size - 1) :]), set()).add(new_tok)
                row.append(new_tok)
            if (
                eos_token_id is not None
                and prompt_ids.shape[0] == 1
                and int(next_token.item()) == eos_token_id
            ):
                break

            step_logits, state = self.forward(
                next_token,
                state=state,
                return_state=True,
                validate_inputs=False,
                story_gate=step_story_gate,
            )
            next_logits = step_logits[:, -1, :].float()

        if was_training:
            self.train()
        return history_ids


# ==========================================================================
# LoRA & ZERO-FORGETTING PROGRESSIVE LATERAL ISOLATION
# ==========================================================================
class LoRALinear(nn.Module):
    """Drop-in Low-Rank Adaptation wrapper around a frozen nn.Linear layer."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)

        self.base_layer = base_linear
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_features), device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.rank), device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def lora_delta(self, x: torch.Tensor) -> torch.Tensor:
        if not self.lora_A.requires_grad and not self.lora_B.requires_grad:
            delta_w = getattr(self, "_cached_frozen_delta_w", None)
            if delta_w is None or delta_w.device != x.device or delta_w.dtype != x.dtype:
                with torch.no_grad():
                    delta_w = (self.scaling * (self.lora_B @ self.lora_A)).to(device=x.device, dtype=x.dtype)
                    self._cached_frozen_delta_w = delta_w
            delta = F.linear(x, delta_w)
        else:
            delta = self.scaling * F.linear(
                F.linear(self.lora_dropout(x), self.lora_A),
                self.lora_B,
            )
        sg = getattr(self, "_story_gate", None)
        if sg is not None:
            sg_cast = sg.to(dtype=delta.dtype, device=delta.device)
            if delta.ndim == 3 and sg_cast.shape[0] == delta.shape[0] and sg_cast.shape[1] == delta.shape[1]:
                delta = delta * sg_cast
            elif delta.ndim == 2 and delta.shape[0] == sg_cast.shape[0] * sg_cast.shape[1]:
                delta = delta * sg_cast.reshape(-1, 1)
        return delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.lora_delta(x)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.base_layer.bias is not None),
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        delta = (self.lora_B @ self.lora_A) * self.scaling
        merged.weight.copy_(
            self.base_layer.weight + delta.to(dtype=self.base_layer.weight.dtype)
        )
        if self.base_layer.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base_layer.bias)
        return merged


def _resolve_lora_target_filters(target_spec: str) -> Optional[set[str]]:
    cleaned = target_spec.strip().lower()
    if cleaned in ("", "all"):
        return None
    if cleaned == "ffn":
        return {"gate_proj", "up_proj", "down_proj"}
    if cleaned in ("ssm", "memory"):
        return {
            "delta_projection",
            "input_projection",
            "read_projection",
            "phrase_mix",
            "context_mix",
            "query_projection",
            "key_projection",
            "value_projection",
            "beta_projection",
            "gamma_projection",
            "output_projection",
        }
    return {item.strip() for item in target_spec.split(",") if item.strip()}


def inject_lora_adapters(
    model: GutenbergUnifiedSSM,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    target_modules: str = "all",
) -> int:
    for param in model.parameters():
        param.requires_grad_(False)

    target_filters = _resolve_lora_target_filters(target_modules)
    injected_count = 0

    def _replace_recursive(parent: nn.Module, prefix: str = "") -> None:
        nonlocal injected_count
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, LoRALinear):
                child.lora_A.requires_grad_(True)
                child.lora_B.requires_grad_(True)
                injected_count += 1
                continue
            if isinstance(child, nn.Linear):
                if target_filters is None or child_name in target_filters or full_name in target_filters:
                    wrapped = LoRALinear(
                        base_linear=child,
                        rank=rank,
                        alpha=alpha,
                        dropout=dropout,
                    )
                    setattr(parent, child_name, wrapped)
                    injected_count += 1
                continue
            _replace_recursive(child, prefix=full_name)

    _replace_recursive(model.layers, prefix="layers")
    if injected_count == 0:
        raise ValueError(f"No nn.Linear layers matched --lora-targets={target_modules!r}")
    return injected_count


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    adapter_weights: dict[str, torch.Tensor] = {}
    for name, param in model.state_dict().items():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            adapter_weights[name] = param.detach().cpu().clone()
    if not adapter_weights:
        raise ValueError("Model contains no LoRA parameters to extract")
    return adapter_weights


@torch.no_grad()
def _invalidate_fused_caches(root: nn.Module) -> None:
    for mod in root.modules():
        if hasattr(mod, "_fused_w_cache"):
            mod._fused_w_cache = None
        if hasattr(mod, "_fused_proj_cache"):
            mod._fused_proj_cache = None
        if hasattr(mod, "_fused_bg_cache"):
            mod._fused_bg_cache = None


@torch.no_grad()
def merge_lora_weights(model: GutenbergUnifiedSSM) -> int:
    merged_count = 0

    def _merge_recursive(parent: nn.Module) -> None:
        nonlocal merged_count
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.merge_to_linear())
                merged_count += 1
            else:
                _merge_recursive(child)

    _merge_recursive(model.layers)
    model.language_model_head.weight = model.token_embedding.weight
    _invalidate_fused_caches(model)
    return merged_count


def build_optimizer_param_groups(
    model: nn.Module, weight_decay: float
) -> list[dict[str, Any]]:
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if (
            param.ndim < 2
            or name.endswith(".bias")
            or "norm" in name
            or "log_decay" in name
            or "memory_gate" in name
            or "output_scale" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


# ==========================================================================
# STAGE-1 & STAGE-2 MATH CURRICULUM & BENCHMARKS
# ==========================================================================
def _inline_add(a: int, b: int) -> str:
    total = a + b
    a_t, a_o = divmod(a, 10)
    b_t, b_o = divmod(b, 10)
    c1, d_o = divmod(a_o + b_o, 10)
    return f"{a}+{b}[O:{a_o}+{b_o}={d_o}(c{c1}),T:{a_t}+{b_t}+c{c1}={a_t + b_t + c1}]={total}"


def _inline_sub(hi: int, lo: int) -> str:
    diff = hi - lo
    h_t, h_o = divmod(hi, 10)
    l_t, l_o = divmod(lo, 10)
    if h_o < l_o:
        b1 = 1
        d_o = (h_o + 10) - l_o
        o_str = f"O:{h_o}<{l_o}->{h_o + 10}-{l_o}={d_o}(b1)"
    else:
        b1 = 0
        d_o = h_o - l_o
        o_str = f"O:{h_o}>={l_o}->{h_o}-{l_o}={d_o}(b0)"
    d_t = (h_t - b1) - l_t
    return f"{hi}-{lo}[{o_str},T:{h_t - b1}-{l_t}={d_t}]={diff}"


def _inline_div(num: int, den: int) -> str:
    q = num // den
    return f"{num}/{den}[{den}*{q}={num}]={q}"


def _format_carry_addition(a: int, b: int) -> str:
    total = a + b
    a_h, rem_a = divmod(a, 100)
    a_t, a_o = divmod(rem_a, 10)
    b_h, rem_b = divmod(b, 100)
    b_t, b_o = divmod(rem_b, 10)
    c1, d_o = divmod(a_o + b_o, 10)
    c2, d_t = divmod(a_t + b_t + c1, 10)
    d_h = a_h + b_h + c2
    return (
        f"Add: {a} + {b} | A=({a_h},{a_t},{a_o}) B=({b_h},{b_t},{b_o}) -> "
        f"Ones: {a_o}+{b_o}={d_o}(c{c1}), Tens: {a_t}+{b_t}+c{c1}={d_t}(c{c2}), "
        f"Hundreds: {a_h}+{b_h}+c{c2}={d_h} -> Sum: {total}"
    )


def _format_borrow_subtraction(hi: int, lo: int) -> str:
    diff = hi - lo
    h_h, rem_h = divmod(hi, 100)
    h_t, h_o = divmod(rem_h, 10)
    l_h, rem_l = divmod(lo, 100)
    l_t, l_o = divmod(rem_l, 10)
    if h_o < l_o:
        b1 = 1
        d_o = (h_o + 10) - l_o
        ones_trace = f"{h_o}<{l_o}->{h_o + 10}-{l_o}={d_o}(b1)"
    else:
        b1 = 0
        d_o = h_o - l_o
        ones_trace = f"{h_o}>={l_o}->{h_o}-{l_o}={d_o}(b0)"

    if b1 == 1 and h_t == 0:
        adj_t = 9
        pre_b2 = 1
        tens_top_trace = "0-1=9(b1)"
    else:
        adj_t = h_t - b1
        pre_b2 = 0
        tens_top_trace = f"{h_t}-{b1}={adj_t}"

    if adj_t < l_t:
        b2 = 1
        d_t = (adj_t + 10) - l_t
        tens_trace = f"{adj_t}<{l_t}->{adj_t + 10}-{l_t}={d_t}(b1)"
    else:
        b2 = pre_b2
        d_t = adj_t - l_t
        tens_trace = f"{adj_t}>={l_t}->{adj_t}-{l_t}={d_t}(b{b2})"

    d_h = (h_h - b2) - l_h
    return (
        f"Sub: {hi} - {lo} | A=({h_h},{h_t},{h_o}) B=({l_h},{l_t},{l_o}) -> "
        f"Ones: {ones_trace}, TensTop: {tens_top_trace}, "
        f"Tens: {tens_trace}, Hundreds: {h_h}-{l_h}-b{b2}={d_h} -> Diff: {diff}"
    )


def _format_single_digit_mul(a: int, m: int) -> str:
    prod = a * m
    a_t, a_o = divmod(a, 10)
    p_o = a_o * m
    c1, d_o = divmod(p_o, 10)
    p_t = a_t * m
    d_rest = p_t + c1
    return (
        f"Mul: {a} * {m} | A=({a_t},{a_o})*{m} -> "
        f"OnesMul: {a_o}*{m}={p_o} -> {d_o}(c{c1}), "
        f"TensMul: {a_t}*{m}={p_t}, CarryAdd: {p_t}+{c1}={d_rest} -> Prod: {prod}"
    )


def _format_base10_to_base2(n: int) -> str:
    bits = f"{n:08b}"
    hi_nib, lo_nib = divmod(n, 16)
    return (
        f"Base10: {n} -> Div16: {n}={hi_nib}*16+{lo_nib} -> "
        f"Nibbles: {hi_nib:04b}_{lo_nib:04b} -> Base2: {bits}"
    )


def _gen_algebra_record(rng: random.Random) -> str:
    a = rng.randint(2, 12)
    x = rng.randint(1, 15)
    b = rng.randint(1, 35)
    c = a * x + b
    rhs = c - b
    return (
        f"Alg: Solve {a}x + {b} = {c} -> "
        f"Sub {b}: {a}x = {_inline_sub(c, b)} -> Div {a}: x = {_inline_div(rhs, a)} -> Ans: x={x}"
    )


def _builtin_stage2_math_splits(seed: int = 1701) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    records: list[str] = []
    for _ in range(4):
        for n in range(256):
            records.append(_format_base10_to_base2(n))
    for _ in range(1000):
        hi = rng.randint(30, 255)
        lo = rng.randint(5, hi)
        a = rng.randint(0, 255)
        b = rng.randint(0, 255)
        m_a = rng.randint(10, 99)
        m_b = rng.randint(2, 9)
        records.append(_format_borrow_subtraction(hi, lo))
        records.append(_format_carry_addition(a, b))
        records.append(_format_single_digit_mul(m_a, m_b))
        records.append(_gen_algebra_record(rng))
    rng.shuffle(records)
    split_idx = int(len(records) * 0.95)
    return records[:split_idx], records[split_idx:]


def evaluate_math_proficiency(
    model: GutenbergUnifiedSSM,
    device: torch.device,
    seed: int = 9999,
) -> dict[str, Any]:
    tokenizer = model.tokenizer
    rng = random.Random(seed)
    cases: list[tuple[str, str, str]] = []
    for _ in range(10):
        a, b = rng.randint(10, 250), rng.randint(10, 250)
        cases.append(("add", f"Add: {a} + {b} |", f"Sum: {a + b}"))
    for _ in range(10):
        hi, lo = rng.randint(50, 255), rng.randint(10, 200)
        if hi < lo:
            hi, lo = lo, hi
        cases.append(("sub", f"Sub: {hi} - {lo} |", f"Diff: {hi - lo}"))
    for _ in range(10):
        a, m = rng.randint(10, 99), rng.randint(2, 9)
        cases.append(("mul", f"Mul: {a} * {m} |", f"Prod: {a * m}"))
    for _ in range(10):
        n = rng.randint(1, 255)
        cases.append(("base2", f"Base10: {n} ->", f"Base2: {n:08b}"))

    stats: dict[str, dict[str, int]] = {
        cat: {"passed": 0, "total": 0} for cat in ("add", "sub", "mul", "base2")
    }
    for cat, prompt, expected_marker in cases:
        prompt_ids = torch.tensor(
            [tokenizer.encode(prompt, add_bos=True, add_eos=False)],
            dtype=torch.long,
            device=device,
        )
        out_ids = model.generate(
            prompt_ids,
            max_new_tokens=160,
            temperature=0.0,
            top_k=1,
            eos_token_id=EOS_TOKEN_ID,
        )
        text = tokenizer.decode(out_ids[0].tolist(), skip_special=True)
        stats[cat]["total"] += 1
        if expected_marker in text:
            stats[cat]["passed"] += 1

    total_passed = sum(v["passed"] for v in stats.values())
    total_cases = sum(v["total"] for v in stats.values())
    overall_pct = round(100.0 * total_passed / max(1, total_cases), 1)
    return {
        "passed": total_passed,
        "total": total_cases,
        "percentage": overall_pct,
        "overall_score": f"{total_passed}/{total_cases} ({overall_pct}%)",
        "breakdown": {
            cat: f"{v['passed']}/{v['total']}" for cat, v in stats.items()
        },
    }


# ==========================================================================
# CHECKPOINT & COLD-START DIFFUSION WORKSPACE HELPERS
# ==========================================================================
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _next_checkpoint_id(models_dir: Path, reports_dir: Path) -> str:
    max_index = 0
    for directory, suffix in ((models_dir, ".pt"), (reports_dir, ".json")):
        if not directory.is_dir():
            continue
        for entry in directory.iterdir():
            if entry.is_file() and entry.suffix == suffix:
                match = CHECKPOINT_NAME_PATTERN.match(entry.stem)
                if match is not None:
                    max_index = max(max_index, int(match.group(1)))
    return f"Test{max_index + 1:02d}"


def find_latest_checkpoint(output_root: Path) -> Path:
    models_dir = output_root.expanduser().resolve() / "Models"
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models directory not found: {models_dir}")
    pt_files = [e for e in models_dir.iterdir() if e.is_file() and e.suffix == ".pt"]
    if not pt_files:
        raise FileNotFoundError(f"No checkpoint (.pt) files found in: {models_dir}")
    numbered = []
    for entry in pt_files:
        match = CHECKPOINT_NAME_PATTERN.match(entry.stem)
        if match is not None:
            numbered.append((int(match.group(1)), entry.stat().st_mtime, entry))
    if numbered:
        numbered.sort(key=lambda item: (item[0], item[1]))
        return numbered[-1][2]
    pt_files.sort(key=lambda entry: entry.stat().st_mtime)
    return pt_files[-1]


def save_checkpoint_with_report(
    model: GutenbergUnifiedSSM,
    output_root: Path,
    seed: int,
    run_metadata: dict[str, Any],
) -> tuple[Path, Path, str]:
    output_root = output_root.expanduser().resolve()
    models_dir = output_root / "Models"
    reports_dir = output_root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    run_id = _next_checkpoint_id(models_dir, reports_dir)
    saved_at_utc = datetime.now(timezone.utc).isoformat()
    checkpoint_path = models_dir / f"{run_id}.pt"
    report_path = reports_dir / f"{run_id}.json"
    tmp_ckpt: Optional[Path] = None

    tok_dict = model.tokenizer.to_dict()
    checkpoint_payload = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "architecture_name": ARCHITECTURE_NAME,
        "architecture_version": ARCHITECTURE_VERSION,
        "pure_ssm": True,
        "attention_layers": 0,
        "model_config": asdict(model.config),
        "udis_config": asdict(model.udis_config) if model.udis_config is not None else None,
        "audio_config": asdict(model.audio_config) if model.audio_config is not None else None,
        "tokenizer": tok_dict,
        "model_state_dict": model.state_dict(),
        "seed": int(seed),
        "saved_at_utc": saved_at_utc,
        "run_metadata": run_metadata,
    }

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=models_dir, prefix=f".{run_id}.", suffix=".tmp", delete=False
        ) as handle:
            tmp_ckpt = Path(handle.name)
        torch.save(checkpoint_payload, tmp_ckpt)
        os.replace(tmp_ckpt, checkpoint_path)
        tmp_ckpt = None
    except Exception:
        if tmp_ckpt is not None:
            tmp_ckpt.unlink(missing_ok=True)
        raise

    checkpoint_hash = sha256_file(checkpoint_path)
    report_payload = {
        "report_schema_version": 4,
        "run_id": run_id,
        "saved_at_utc": saved_at_utc,
        "architecture_name": ARCHITECTURE_NAME,
        "architecture_version": ARCHITECTURE_VERSION,
        "pure_ssm": True,
        "attention_layers": 0,
        "model_config": asdict(model.config),
        "seed": int(seed),
        "run_metadata": run_metadata,
        "checkpoint": {
            "path": checkpoint_path.relative_to(output_root).as_posix(),
            "sha256": checkpoint_hash,
            "bytes": checkpoint_path.stat().st_size,
        },
    }
    _atomic_write_json(report_path, report_payload)
    return checkpoint_path, report_path, checkpoint_hash


def load_checkpoint(
    checkpoint_path: Path, device: torch.device
) -> GutenbergUnifiedSSM:
    checkpoint_path = checkpoint_path.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location=device)

    config = ModelConfig.from_dict(payload["model_config"])
    udis_cfg = UDiSConfig(**payload["udis_config"]) if payload.get("udis_config") else None
    audio_cfg = AudioUDiSConfig(**payload["audio_config"]) if payload.get("audio_config") else None
    tokenizer = tokenizer_from_dict(payload.get("tokenizer"))
    model = GutenbergUnifiedSSM(
        config, tokenizer=tokenizer, udis_config=udis_cfg, audio_config=audio_cfg
    )
    state_dict = dict(payload["model_state_dict"])
    missing_keys = set(model.state_dict().keys()) - set(state_dict.keys())
    for k in missing_keys:
        if k.endswith(".context_mix.weight"):
            state_dict[k] = torch.zeros_like(model.state_dict()[k])
    model.load_state_dict(state_dict, strict=True)
    model.language_model_head.weight = model.token_embedding.weight
    model.to(device)
    model.eval()
    return model


def bootstrap_latent_dataset(folder: Path, vae_id: str, seed: int, items_per_bucket: int = 4) -> Path:
    """Cold-start mixed-bucket latent bank generator (from Gutenberg Chaos Diffusion v0.01)."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "dataset_manifest.json"
    if manifest_path.is_file():
        return manifest_path

    gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    records: list[dict[str, Any]] = []
    for b_idx, (bucket, (shape, width, height, resolution)) in enumerate(sorted(EXPECTED_BUCKETS.items())):
        c, h, w = shape
        yy = torch.linspace(-1.0, 1.0, h).view(1, h, 1).expand(c, h, w)
        xx = torch.linspace(-1.0, 1.0, w).view(1, 1, w).expand(c, h, w)
        radius = torch.sqrt(xx.square() + yy.square())

        for item_idx in range(items_per_bucket):
            filename = f"bootstrap_{bucket}_{item_idx:03d}.pt"
            phase = float(torch.rand((1,), generator=gen).item()) * 2.0 * math.pi
            freq_x = float(1.5 + item_idx * 0.75 + b_idx * 0.4)
            freq_y = float(1.5 + ((item_idx + 1) % 3) * 0.85)
            ch_weights = torch.randn((c, 1, 1), generator=gen)
            low_freq = torch.sin(freq_x * math.pi * xx + phase) * torch.cos(freq_y * math.pi * yy)
            radial_ring = torch.cos((2.5 + item_idx) * math.pi * radius - phase)
            fine_detail = 0.25 * torch.randn((c, h, w), generator=gen)
            latent = (0.65 * low_freq + 0.45 * radial_ring) * ch_weights + fine_detail
            latent = ((latent - latent.mean()) / latent.std().clamp_min(1e-5)).float().contiguous()

            tmp = folder / f"{filename}.tmp"
            torch.save(
                {
                    "latent": latent,
                    "metadata": {
                        "vae_model_id": vae_id,
                        "bucket": bucket,
                        "latent_shape": list(shape),
                        "canvas_resolution": resolution,
                        "synthetic_bootstrap": True,
                    },
                },
                tmp,
            )
            os.replace(tmp, folder / filename)
            records.append(
                {
                    "file": filename,
                    "bucket": bucket,
                    "latent_shape": list(shape),
                    "canvas_resolution": resolution,
                    "source_relative_path": f"synthetic_bootstrap/{bucket}/{item_idx:03d}",
                    "crop_name": f"bootstrap_{width}x{height}_{item_idx:03d}",
                }
            )

    manifest_path.write_text(
        json.dumps(
            {
                "project": ARCHITECTURE_NAME,
                "version": ARCHITECTURE_VERSION,
                "vae_model_id": vae_id,
                "synthetic_bootstrap": True,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def structure_weights(target: torch.Tensor, strength: float = 1.25) -> torch.Tensor:
    local_mean = F.avg_pool2d(target, kernel_size=5, stride=1, padding=2)
    local_var = F.avg_pool2d((target - local_mean).square().mean(1, keepdim=True), 5, 1, 2)
    magnitude = F.avg_pool2d(target.square().mean(1, keepdim=True), 5, 1, 2)
    score = local_var + 0.1 * magnitude
    flat = score.flatten(1)
    low = torch.quantile(flat, 0.15, dim=1, keepdim=True).view(-1, 1, 1, 1)
    high = torch.quantile(flat, 0.90, dim=1, keepdim=True).view(-1, 1, 1, 1)
    saliency = ((score - low) / (high - low).clamp_min(1e-5)).clamp(0, 1)
    weights = 1.0 + strength * saliency
    return (weights / weights.mean((-2, -1), keepdim=True).clamp_min(1e-6)).detach()


def multiscale_loss(
    pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    def err(p: torch.Tensor, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        e = (p.float() - t.float()).square().mean(1, keepdim=True)
        energy = t.float().square().mean(1, keepdim=True)
        denom = w.sum().clamp_min(1e-6)
        return (e * w).sum() / denom / (((energy * w).sum() / denom).clamp_min(1e-4))

    full = err(pred, target, weights)
    half = err(F.avg_pool2d(pred, 2, 2), F.avg_pool2d(target, 2, 2), F.avg_pool2d(weights, 2, 2))
    quarter = err(F.avg_pool2d(pred, 4, 4), F.avg_pool2d(target, 4, 4), F.avg_pool2d(weights, 4, 4))
    return 0.5 * full + 0.3 * half + 0.2 * quarter, {"full": full, "half": half, "quarter": quarter}


def train_diffusion_pilot(
    output_root: Path,
    steps: int = 32,
    lr: float = 6e-6,
    seed: int = 1001,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Cold-start Pure-SSM U-DiS v1.17 multi-bucket Rectified Flow trainer."""
    output_root = output_root.expanduser().resolve()
    latent_dir = output_root / "datasets" / "latents" / "gutenberg_mixed_bucket_pilot"
    models_dir = output_root / "Models"
    outputs_dir = output_root / "outputs"
    reports_dir = output_root / "reports"
    for folder in (latent_dir, models_dir, outputs_dir, reports_dir):
        folder.mkdir(parents=True, exist_ok=True)

    manifest_path = bootstrap_latent_dataset(latent_dir, DEFAULT_VAE_ID, seed)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for rec in manifest["records"]:
        payload = torch.load(latent_dir / rec["file"], map_location="cpu", weights_only=True)
        items.append({"latent": payload["latent"].float(), "bucket": rec["bucket"]})

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_bucket[it["bucket"]].append(it)
    buckets = sorted(by_bucket)

    udis_cfg = UDiSConfig(in_channels=4, patch_size=1, d_model=64, depth=2, chunk_size=4, d_state=8, dt_rank=8)
    model = UDiSSpatialTemporalEngine(udis_cfg).to(device=device, dtype=torch.float32)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    losses: list[float] = []
    started = time.perf_counter()

    model.train()
    for step in range(steps):
        bucket = buckets[step % len(buckets)]
        pool = by_bucket[bucket]
        idx = int(torch.randint(len(pool), (1,), generator=gen).item())
        clean = pool[idx]["latent"].unsqueeze(0).to(device=device)
        noise = torch.randn(clean.shape, generator=gen).to(device=device)
        t = torch.rand((1,), generator=gen).clamp(0.001, 0.999).to(device=device)
        tv = t.view(1, 1, 1, 1)
        xt = (1.0 - tv) * noise + tv * clean
        target_v = clean - noise
        weights = structure_weights(clean)

        opt.zero_grad(set_to_none=True)
        pred_v = model(xt, t).float()
        vloss, _ = multiscale_loss(pred_v, target_v, weights)
        eloss, _ = multiscale_loss(xt + (1.0 - tv) * pred_v, clean, weights)
        loss = vloss + 0.12 * eloss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()

        eff_decay = min(0.995, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for ep, mp in zip(ema.parameters(), model.parameters()):
                ep.mul_(eff_decay).add_(mp.detach(), alpha=1.0 - eff_decay)
        losses.append(float(loss.item()))

    ckpt_path = models_dir / "gutenberg_chaos_diffusion_ssm_v0_4_0.pt"
    torch.save(
        {
            "architecture": ARCHITECTURE_NAME,
            "version": ARCHITECTURE_VERSION,
            "pure_ssm": True,
            "attention_layers": 0,
            "udis_config": asdict(udis_cfg),
            "model_state_dict": {k: v.cpu() for k, v in ema.state_dict().items()},
        },
        ckpt_path,
    )
    return {
        "status": "completed",
        "pure_ssm": True,
        "attention_layers": 0,
        "steps": steps,
        "initial_loss": round(losses[0], 5),
        "final_loss": round(losses[-1], 5),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "checkpoint": str(ckpt_path),
    }


# ==========================================================================
# TRAINING & EVALUATION LOOP (500-TOKEN SEQUENCE WINDOW, PURE SSM)
# ==========================================================================
@torch.no_grad()
def evaluate_language_model(
    model: GutenbergUnifiedSSM,
    val_ds: PackedSequenceDataset,
    batch_size: int,
    eval_batches: int,
    seed: int,
    device: torch.device,
) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed + 4242)
    total_loss = 0.0
    steps = max(1, eval_batches)
    for _ in range(steps):
        x, y = val_ds.sample_batch(batch_size, gen, device)
        _, loss = model(x, labels=y, validate_inputs=False)
        total_loss += float(loss.item())
    avg_loss = total_loss / steps
    perplexity = math.exp(min(avg_loss, 20.0))
    if was_training:
        model.train()
    return avg_loss, perplexity


def pretrain_language_model(
    config: ModelConfig,
    tokenizer: BaseTokenizer,
    train_ds: PackedSequenceDataset,
    val_ds: PackedSequenceDataset,
    dataset_stats: dict[str, Any],
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    eval_batches: int,
    lr: float,
    warmup_steps: int,
    weight_decay: float,
    prompt_text: str,
    max_new_tokens: int,
    seed: int,
    device: torch.device,
    log_interval: int,
    lora_rank: int = 0,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.05,
    lora_targets: str = "all",
    init_checkpoint: Optional[Path] = None,
) -> tuple[GutenbergUnifiedSSM, dict[str, Any]]:
    torch.manual_seed(seed)
    random.seed(seed)
    if init_checkpoint is not None:
        model = load_checkpoint(init_checkpoint, device)
    else:
        model = GutenbergUnifiedSSM(config, tokenizer=tokenizer).to(device)

    if device.type == "cpu" and (batch_size * train_ds.seq_len * model.config.d_model) >= 2_097_152:
        model.gradient_checkpointing = True

    if lora_rank > 0:
        inject_lora_adapters(
            model, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout, target_modules=lora_targets
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        build_optimizer_param_groups(model, weight_decay=weight_decay),
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    def _lr_multiplier(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx <= warmup_steps:
            return float(step_idx) / float(max(1, warmup_steps))
        progress = min(max(float(step_idx - warmup_steps) / float(max(1, max_steps - warmup_steps)), 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_multiplier)
    train_gen = torch.Generator(device="cpu").manual_seed(seed + 101)

    init_val_loss, init_val_ppl = evaluate_language_model(
        model, val_ds, batch_size, eval_batches, seed, device
    )
    tokens_per_step = batch_size * grad_accum * train_ds.seq_len
    started = time.perf_counter()
    milestones: list[dict[str, Any]] = []

    model.train()
    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            bx, by = train_ds.sample_batch(batch_size, train_gen, device)
            _, loss = model(bx, labels=by, validate_inputs=False)
            (loss / float(grad_accum)).backward()
            accum_loss += float(loss.detach().item()) / float(grad_accum)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % log_interval == 0 or step == max_steps:
            v_loss, v_ppl = evaluate_language_model(
                model, val_ds, batch_size, eval_batches, seed, device
            )
            elapsed = max(time.perf_counter() - started, 1e-6)
            entry = {
                "step": step,
                "train_loss": round(accum_loss, 4),
                "val_loss": round(v_loss, 4),
                "val_perplexity": round(v_ppl, 2),
                "tokens_per_sec": round((step * tokens_per_step) / elapsed, 1),
            }
            milestones.append(entry)
            print(
                f"[step {step:04d}/{max_steps:04d}] train_loss={entry['train_loss']:.4f} | "
                f"val_loss={entry['val_loss']:.4f} | val_ppl={entry['val_perplexity']:.2f} | "
                f"tok/s={entry['tokens_per_sec']:.1f}",
                file=sys.stderr,
            )

    total_elapsed = time.perf_counter() - started
    prompt_ids = torch.tensor(
        [model.tokenizer.encode(prompt_text, add_bos=True, add_eos=False)],
        dtype=torch.long,
        device=device,
    )
    gen_ids = model.generate(prompt_ids, max_new_tokens=max_new_tokens, temperature=0.45, top_k=16)
    generated_text = model.tokenizer.decode(gen_ids[0].tolist(), skip_special=True)

    report = {
        "pure_ssm": True,
        "attention_layers": 0,
        "max_seq_len": model.config.max_seq_len,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameter_count": sum(p.numel() for p in trainable_params),
        "dataset": dataset_stats,
        "max_steps": max_steps,
        "tokens_per_step": tokens_per_step,
        "initial_val_loss": round(init_val_loss, 4),
        "final_val_loss": milestones[-1]["val_loss"],
        "final_val_perplexity": milestones[-1]["val_perplexity"],
        "elapsed_seconds": round(total_elapsed, 4),
        "avg_tokens_per_sec": round((max_steps * tokens_per_step) / max(total_elapsed, 1e-6), 1),
        "progress": milestones,
        "sample_generation": {"prompt": prompt_text, "generated_text": generated_text},
    }
    return model, report


# ==========================================================================
# BUILT-IN SELF-TEST SUITE (VERIFYING PURE-SSM, 500 TOKENS, <= 4 THREADS)
# ==========================================================================
def run_self_tests(device: torch.device, runtime_info: dict[str, Any]) -> dict[str, Any]:
    results: dict[str, Any] = {
        "architecture": ARCHITECTURE_NAME,
        "version": ARCHITECTURE_VERSION,
        "pure_ssm_only": True,
        "attention_modules_present": 0,
        "cpu_runtime": runtime_info,
        "default_context_tokens": DEFAULT_SEQ_LEN,
        "tests": [],
    }

    # 1. Verify thread cap <= 4 in auto mode
    assert runtime_info["active_threads"] <= 4, f"Expected <= 4 threads, got {runtime_info['active_threads']}"
    results["tests"].append({
        "name": "cpu_model_thread_schedule_under_4",
        "status": "PASS",
        "active_threads": runtime_info["active_threads"],
        "cpu_model": runtime_info["cpu_model"],
    })

    # 2. Verify BPE tokenizer + 500-token exact sequence pass & O(1) streaming equivalence
    bpe = SubwordBPETokenizer.train(
        ["Add: 135 + 106 | A=(1,3,5) B=(1,0,6) -> Sum: 241", "Story: Pure SSM scales linearly on CPU."] * 10,
        vocab_size=300,
    )
    cfg = ModelConfig(
        vocab_size=bpe.vocab_size,
        max_seq_len=DEFAULT_SEQ_LEN,
        d_model=32,
        num_layers=2,
        state_size=8,
        memory_heads=4,
        ssm_chunk_size=16,
    )
    udis_cfg = UDiSConfig(in_channels=4, patch_size=1, d_model=24, depth=1, chunk_size=4, d_state=4, dt_rank=4)
    audio_cfg = AudioUDiSConfig(in_channels=16, patch_size=1, d_model=24, depth=1, d_state=4)
    model = GutenbergUnifiedSSM(cfg, tokenizer=bpe, udis_config=udis_cfg, audio_config=audio_cfg).to(device)

    # Confirm zero MultiheadAttention / ScaledDotProductAttention modules anywhere in the tree
    attn_modules = [
        name for name, m in model.named_modules()
        if "attention" in m.__class__.__name__.lower() or isinstance(m, nn.MultiheadAttention)
    ]
    assert len(attn_modules) == 0, f"Found unexpected attention modules: {attn_modules}"

    model.eval()
    seq_500 = torch.randint(SPECIAL_TOKENS, cfg.vocab_size, (1, DEFAULT_SEQ_LEN), device=device)
    with torch.no_grad():
        logits_500 = model(seq_500)
        assert logits_500.shape == (1, DEFAULT_SEQ_LEN, cfg.vocab_size)

        # Verify O(1) streaming vs parallel chunk scan equivalence on 64-token slice
        test_slice = seq_500[:, :64]
        full_out = model(test_slice)
        step_outs = []
        st = None
        for t_idx in range(64):
            s_out, st = model(test_slice[:, t_idx : t_idx + 1], state=st, return_state=True)
            step_outs.append(s_out)
        stream_out = torch.cat(step_outs, dim=1)
        max_err = float((full_out - stream_out).abs().max().item())
        assert max_err < 2e-5, f"Streaming mismatch: {max_err}"

    results["tests"].append({
        "name": "pure_ssm_500_token_forward_and_streaming",
        "status": "PASS",
        "seq_len": DEFAULT_SEQ_LEN,
        "max_streaming_abs_error": max_err,
    })

    # 3. Verify 2D Image, 3D Video & 1D Audio Pure-SSM U-DiS engines + text conditioning
    with torch.no_grad():
        cond = model.encode_text_condition(seq_500[:, :16], target_dim=24)
        assert model.vision_engine is not None and model.audio_engine is not None
        img_out = model.vision_engine(torch.randn(1, 4, 16, 16, device=device), torch.tensor([0.5], device=device), cond_emb=cond)
        vid_out = model.vision_engine(torch.randn(1, 3, 4, 16, 16, device=device), torch.tensor([0.5], device=device), cond_emb=cond)
        aud_out = model.audio_engine(torch.randn(1, 16, 32, device=device), torch.tensor([0.5], device=device), cond_emb=cond)
        assert img_out.shape == (1, 4, 16, 16)
        assert vid_out.shape == (1, 3, 4, 16, 16)
        assert aud_out.shape == (1, 16, 32)

    results["tests"].append({
        "name": "pure_ssm_multimodal_udis_image_video_audio",
        "status": "PASS",
        "image_shape": list(img_out.shape),
        "video_shape": list(vid_out.shape),
        "audio_shape": list(aud_out.shape),
    })

    results["overall_status"] = "PASS"
    return results


# ==========================================================================
# CLI ENTRYPOINT
# ==========================================================================
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"{ARCHITECTURE_NAME} v{ARCHITECTURE_VERSION} (Pure SSM | 500-Token Context | <= 4 Threads)"
    )
    parser.add_argument(
        "--mode",
        default="self-test",
        choices=("self-test", "pretrain", "train", "generate", "eval-math", "train-diffusion"),
    )
    parser.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda"))
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU threads (0 = auto-detect based on CPU model, capped at <= 4; set N > 0 to override)",
    )
    parser.add_argument(
        "--max-auto-threads",
        type=int,
        default=DEFAULT_MAX_AUTO_THREADS,
        help="Maximum threads used when --threads=0 (default: 4)",
    )
    parser.add_argument("--seed", type=int, default=1701)

    parser.add_argument("--data", type=Path, default=None, help="Dataset file or directory")
    parser.add_argument("--output-root", type=Path, default=Path("./runs"))
    parser.add_argument("--cache-dir", type=Path, default=Path("./runs/.cache"))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--tokenizer", default="bpe", choices=("bpe", "byte"))
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_BPE_VOCAB_SIZE)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN, help="Context window tokens (default: 500)")
    parser.add_argument("--max-docs", type=int, default=25000)
    parser.add_argument("--math-replay-ratio", type=float, default=0.20)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--state-size", type=int, default=16)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--ffn-expansion", type=float, default=2.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--lora-rank", type=int, default=0)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-targets", default="all")
    parser.add_argument("--prompt", default="Add: 135 + 106 |")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.12)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=16)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    runtime_info = configure_cpu_runtime(
        requested_threads=args.threads, max_auto_threads=args.max_auto_threads
    )
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")

    if args.mode == "self-test":
        report = run_self_tests(device, runtime_info)
        print(json.dumps(report, indent=2))
        return 0

    if args.mode == "train-diffusion":
        diff_report = train_diffusion_pilot(
            output_root=args.output_root, steps=args.steps, lr=args.lr, seed=args.seed, device=device
        )
        diff_report["cpu_runtime"] = runtime_info
        print(json.dumps(diff_report, indent=2))
        return 0

    if args.mode == "generate":
        ckpt_path = args.checkpoint if args.checkpoint is not None else find_latest_checkpoint(args.output_root)
        model = load_checkpoint(ckpt_path, device)
        prompt_ids = torch.tensor(
            [model.tokenizer.encode(args.prompt, add_bos=True, add_eos=False)],
            dtype=torch.long,
            device=device,
        )
        out_ids = model.generate(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        print(model.tokenizer.decode(out_ids[0].tolist(), skip_special=True))
        return 0

    if args.mode == "eval-math":
        ckpt_path = args.checkpoint if args.checkpoint is not None else find_latest_checkpoint(args.output_root)
        model = load_checkpoint(ckpt_path, device)
        print(json.dumps({"checkpoint": str(ckpt_path), "arithmetic": evaluate_math_proficiency(model, device, seed=args.seed)}, indent=2))
        return 0

    if args.mode in ("pretrain", "train"):
        init_tok: Optional[BaseTokenizer] = None
        if args.init_checkpoint is not None:
            init_tok = load_checkpoint(args.init_checkpoint, device).tokenizer

        if args.data is not None:
            train_ds, val_ds, tok, ds_stats = load_jsonl_datasets(
                data_path=args.data,
                tokenizer=init_tok,
                seq_len=args.seq_len,
                seed=args.seed,
                max_docs=args.max_docs,
                math_replay_ratio=args.math_replay_ratio,
                cache_dir=args.cache_dir,
                no_cache=args.no_cache,
                tokenizer_type=args.tokenizer,
                target_vocab_size=args.vocab_size,
            )
        else:
            tr_texts, va_texts = _builtin_stage2_math_splits(seed=args.seed)
            tok = (
                init_tok
                if init_tok is not None
                else (
                    ByteLevelTokenizer()
                    if args.tokenizer == "byte"
                    else SubwordBPETokenizer.train(tr_texts, vocab_size=args.vocab_size)
                )
            )
            train_ds = _pack_isolated_documents(
                [tok.encode(t, add_bos=True, add_eos=True) for t in tr_texts], seq_len=args.seq_len
            )
            val_ds = _pack_isolated_documents(
                [tok.encode(t, add_bos=True, add_eos=True) for t in va_texts], seq_len=args.seq_len
            )
            ds_stats = {
                "source": "builtin_stage2_math",
                "train_blocks": len(train_ds),
                "val_blocks": len(val_ds),
                "seq_len": args.seq_len,
                "vocab_size": tok.vocab_size,
            }

        cfg = ModelConfig(
            vocab_size=tok.vocab_size,
            max_seq_len=args.seq_len,
            d_model=args.d_model,
            num_layers=args.layers,
            state_size=args.state_size,
            memory_heads=args.heads,
            ssm_chunk_size=args.chunk_size,
            ffn_expansion=args.ffn_expansion,
            dropout=args.dropout,
            use_associative_memory=not args.no_memory,
        )
        model, report = pretrain_language_model(
            config=cfg,
            tokenizer=tok,
            train_ds=train_ds,
            val_ds=val_ds,
            dataset_stats=ds_stats,
            max_steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            eval_batches=args.eval_batches,
            lr=args.lr,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            prompt_text=args.prompt,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            device=device,
            log_interval=args.log_interval,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lora_targets=args.lora_targets,
            init_checkpoint=args.init_checkpoint,
        )
        report["cpu_runtime"] = runtime_info
        out_path_saved, rep_path, _ = save_checkpoint_with_report(
            model=model, output_root=args.output_root, seed=args.seed, run_metadata=report
        )
        print(json.dumps({"saved": str(out_path_saved), "report": str(rep_path), "summary": report}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
