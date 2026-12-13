# Juan Carlo Sagre 2026
# Apache License
import argparse
import inspect
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import gutenberg_unified_ssm_v0_4_0 as v4

try:
    torch.set_flush_denormal(True)
except Exception:
    pass

MODULAR_SCHEMA_VERSION = 4
MODULAR_ARCHITECTURE_VERSION = "0.5.1-modular"

PREFIX_TO_BANK: dict[tuple[str, ...], str] = {
    ("Add:", "Sub:", "Mul:", "Base10:", "Base2:", "Alg:"): "stage1a_arithmetic",
    ("Add3:", "Sub3:"): "stage1b_arithmetic",
    ("Alg2:",): "stage1b_algebra",
    ("Geom:",): "stage1b_geometry",
    ("Calc:",): "stage1b_calculus",
    ("Trig:",): "stage1b_trig",
    ("Word:",): "stage2_word_math",
    ("Story:", "story:"): "stage2_language",
}


def _bank_belongs_to_domain(bank_name: str, domain: str) -> bool:
    return bank_name == domain or bank_name.startswith(f"{domain}_")


def _domain_from_module_name(module_name: str) -> str:
    for _, domain in PREFIX_TO_BANK.items():
        if _bank_belongs_to_domain(module_name, domain):
            return domain
    return module_name


def decode_tokens(tokenizer: Any, token_ids: list[int]) -> str:
    sig = inspect.signature(tokenizer.decode)
    if "skip_special_tokens" in sig.parameters:
        return tokenizer.decode(token_ids, skip_special_tokens=True)
    if "skip_special" in sig.parameters:
        return tokenizer.decode(token_ids, skip_special=True)
    return tokenizer.decode(token_ids)


def _resolve_delimiter_token_ids(tokenizer: Any) -> set[int]:
    delim_ids: set[int] = set()
    for marker in ("|", " |"):
        encoded = tokenizer.encode(marker, add_bos=False, add_eos=False)
        if len(encoded) == 1:
            delim_ids.add(int(encoded[0]))
    return delim_ids


class LoRABank(nn.Module):
    def __init__(
        self,
        name: str,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float = 32.0,
        dropout: float = 0.0,
        frozen: bool = False,
    ) -> None:
        super().__init__()
        self.name = name
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(max(1, rank))
        self.frozen = bool(frozen)
        self.active_gate: float = 1.0
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self._cached_delta: Optional[torch.Tensor] = None
        if self.frozen:
            self.freeze()

    def train(self, mode: bool = True) -> "LoRABank":
        if self.frozen:
            self.lora_A.requires_grad_(False)
            self.lora_B.requires_grad_(False)
            return super().train(False)
        self._cached_delta = None
        return super().train(mode)

    def freeze(self) -> None:
        self.frozen = True
        self.lora_A.requires_grad_(False)
        self.lora_B.requires_grad_(False)
        self._cached_delta = None
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.active_gate == 0.0:
            return torch.zeros(
                (*x.shape[:-1], self.lora_B.shape[0]), device=x.device, dtype=x.dtype
            )
        if self.frozen and not self.lora_A.requires_grad and not self.lora_B.requires_grad:
            if (
                self._cached_delta is None
                or self._cached_delta.device != x.device
                or self._cached_delta.dtype != x.dtype
            ):
                with torch.no_grad():
                    self._cached_delta = (self.scaling * (self.lora_B @ self.lora_A)).to(
                        device=x.device, dtype=x.dtype
                    )
            out = F.linear(x, self._cached_delta)
        else:
            self._cached_delta = None
            out = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling
        return out if self.active_gate == 1.0 else out * self.active_gate


class ModularBankLoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear) -> None:
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.banks = nn.ModuleList()
        self._fused_frozen_w: Optional[torch.Tensor] = None
        self._fused_mask_sig: Optional[tuple[tuple[str, float], ...]] = None

    def train(self, mode: bool = True) -> "ModularBankLoRALinear":
        self._fused_frozen_w = None
        self._fused_mask_sig = None
        res = super().train(mode)
        self.base_layer.eval()
        for bank in self.banks:
            if bank.frozen:
                bank.eval()
        return res

    def add_bank(
        self,
        name: str,
        rank: int,
        alpha: float = 32.0,
        dropout: float = 0.0,
        frozen: bool = False,
    ) -> LoRABank:
        bank = LoRABank(
            name=name,
            in_features=self.base_layer.in_features,
            out_features=self.base_layer.out_features,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            frozen=frozen,
        ).to(device=self.base_layer.weight.device, dtype=self.base_layer.weight.dtype)
        self.banks.append(bank)
        self._fused_frozen_w = None
        self._fused_mask_sig = None
        return bank

    def freeze_bank(self, name: str) -> None:
        for bank in self.banks:
            if bank.name == name:
                bank.freeze()
        self._fused_frozen_w = None
        self._fused_mask_sig = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trainable_banks = [
            b
            for b in self.banks
            if (not b.frozen) and (b.lora_A.requires_grad or b.lora_B.requires_grad)
        ]
        if not trainable_banks:
            mask_sig = tuple((b.name, b.active_gate) for b in self.banks)
            if (
                self._fused_frozen_w is None
                or self._fused_mask_sig != mask_sig
                or self._fused_frozen_w.device != x.device
                or self._fused_frozen_w.dtype != x.dtype
            ):
                with torch.no_grad():
                    w = self.base_layer.weight.detach().clone()
                    for b in self.banks:
                        if b.active_gate != 0.0:
                            w = w + (b.active_gate * b.scaling * (b.lora_B @ b.lora_A)).to(
                                device=w.device, dtype=w.dtype
                            )
                    self._fused_frozen_w = w
                    self._fused_mask_sig = mask_sig
            return F.linear(x, self._fused_frozen_w, self.base_layer.bias)

        if all(isinstance(b.drop, nn.Identity) for b in trainable_banks):
            w = self.base_layer.weight
            for b in self.banks:
                if b.active_gate != 0.0:
                    delta = (b.active_gate * b.scaling) * (b.lora_B @ b.lora_A)
                    if b.frozen:
                        delta = delta.detach()
                    w = w + delta.to(device=w.device, dtype=w.dtype)
            return F.linear(x, w, self.base_layer.bias)

        out = self.base_layer(x)
        for b in self.banks:
            if b.active_gate != 0.0:
                out = out + b(x)
        return out


def set_bank_gates_for_prompt(
    model: v4.GutenbergUnifiedSSM,
    prompt: str,
    default_domain: Optional[str] = None,
) -> Optional[str]:
    stripped = prompt.lstrip()
    target_domain: Optional[str] = None
    best_len = -1
    for prefixes, domain in PREFIX_TO_BANK.items():
        for prefix in prefixes:
            if stripped.startswith(prefix) and len(prefix) > best_len:
                best_len = len(prefix)
                target_domain = domain

    banks = [mod for mod in model.modules() if isinstance(mod, LoRABank)]
    if target_domain is None:
        if default_domain is not None:
            target_domain = default_domain
        elif any(_bank_belongs_to_domain(b.name, "stage2_language") for b in banks):
            target_domain = "stage2_language"

    for bank in banks:
        if target_domain is None:
            bank.active_gate = 0.0
        else:
            bank.active_gate = 1.0 if _bank_belongs_to_domain(bank.name, target_domain) else 0.0
    return target_domain


def set_only_bank_active(model: v4.GutenbergUnifiedSSM, active_module: str) -> None:
    domain = _domain_from_module_name(active_module)
    for mod in model.modules():
        if isinstance(mod, LoRABank):
            mod.active_gate = 1.0 if _bank_belongs_to_domain(mod.name, domain) else 0.0


def set_all_bank_gates(model: v4.GutenbergUnifiedSSM, gate: float = 1.0) -> None:
    for mod in model.modules():
        if isinstance(mod, LoRABank):
            mod.active_gate = gate


def wrap_layers_for_modular_banks(model: v4.GutenbergUnifiedSSM) -> int:
    wrapped = 0
    for name, module in list(model.layers.named_modules()):
        if isinstance(module, nn.Linear):
            if name == "base_layer" or name.endswith(".base_layer"):
                continue
            parts = name.split(".")
            parent: nn.Module = model.layers
            for p in parts[:-1]:
                parent = getattr(parent, p)
            if isinstance(parent, ModularBankLoRALinear):
                continue
            setattr(parent, parts[-1], ModularBankLoRALinear(module))
            wrapped += 1
    return wrapped


def attach_bank_to_all(
    model: v4.GutenbergUnifiedSSM,
    bank_name: str,
    rank: int,
    alpha: float = 32.0,
    dropout: float = 0.0,
    frozen: bool = False,
) -> int:
    added = 0
    for mod in model.modules():
        if isinstance(mod, ModularBankLoRALinear):
            bank = mod.add_bank(
                name=bank_name, rank=rank, alpha=alpha, dropout=dropout, frozen=frozen
            )
            added += sum(p.numel() for p in bank.parameters())
    return added


def freeze_bank_everywhere(model: v4.GutenbergUnifiedSSM, bank_name: str) -> None:
    for mod in model.modules():
        if isinstance(mod, ModularBankLoRALinear):
            mod.freeze_bank(bank_name)


def enforce_frozen_eval_mode(model: v4.GutenbergUnifiedSSM) -> None:
    for mod in model.modules():
        if isinstance(mod, LoRABank) and mod.frozen:
            mod.eval()
        elif isinstance(mod, ModularBankLoRALinear):
            mod.base_layer.eval()


def compute_weighted_lm_loss(
    logits: torch.Tensor,
    bx: torch.Tensor,
    by: torch.Tensor,
    delimiter_token_ids: set[int],
    eos_token_id: int,
    pad_token_id: int = v4.PAD_TOKEN_ID,
    answer_weight: float = 1.0,
) -> torch.Tensor:
    vocab_size = logits.size(-1)
    valid_mask = (by >= 0) & (by != pad_token_id)
    safe_targets = torch.where(valid_mask, by, torch.zeros_like(by))
    per_tok_loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        safe_targets.reshape(-1),
        reduction="none",
    ).view_as(by)
    per_tok_loss = per_tok_loss * valid_mask.to(per_tok_loss.dtype)

    if answer_weight <= 1.0 or not delimiter_token_ids:
        denom = valid_mask.to(per_tok_loss.dtype).sum().clamp_min(1.0)
        return per_tok_loss.sum() / denom

    bsz, seq_len = bx.shape
    weights = torch.ones_like(per_tok_loss)
    bx_list = bx.tolist()
    for b in range(bsz):
        in_answer = False
        for t in range(seq_len):
            tok = bx_list[b][t]
            if tok == pad_token_id:
                in_answer = False
                continue
            if tok in delimiter_token_ids:
                in_answer = True
            if in_answer:
                weights[b, t] = answer_weight
            if tok == eos_token_id:
                in_answer = False

    weights = weights * valid_mask.to(per_tok_loss.dtype)
    return (per_tok_loss * weights).sum() / weights.sum().clamp_min(1.0)


def load_modular_checkpoint(
    checkpoint_path: Path, device: torch.device
) -> tuple[v4.GutenbergUnifiedSSM, list[dict[str, Any]]]:
    checkpoint_path = checkpoint_path.expanduser().resolve()
    try:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location=device)

    config = v4.ModelConfig.from_dict(payload["model_config"])
    udis_cfg = v4.UDiSConfig(**payload["udis_config"]) if payload.get("udis_config") else None
    audio_cfg = v4.AudioUDiSConfig(**payload["audio_config"]) if payload.get("audio_config") else None
    tokenizer = v4.tokenizer_from_dict(payload.get("tokenizer"))

    model = v4.GutenbergUnifiedSSM(
        config, tokenizer=tokenizer, udis_config=udis_cfg, audio_config=audio_cfg
    )
    for p in model.parameters():
        p.requires_grad_(False)

    manifest: list[dict[str, Any]] = payload.get("module_manifest") or [
        {
            "id": "stage1a_arithmetic",
            "type": "base_ssm",
            "params": sum(p.numel() for p in model.parameters()),
            "score": 0.875,
            "frozen": True,
        }
    ]

    has_banks = any(m.get("type") == "adapter_bank" for m in manifest)
    if has_banks:
        wrap_layers_for_modular_banks(model)
        for entry in manifest:
            if entry.get("type") == "adapter_bank":
                attach_bank_to_all(
                    model,
                    bank_name=entry["id"],
                    rank=int(entry["rank"]),
                    alpha=float(entry.get("alpha", 32.0)),
                    dropout=float(entry.get("dropout", 0.0)),
                    frozen=bool(entry.get("frozen", False)),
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
    return model, manifest


def save_modular_checkpoint(
    model: v4.GutenbergUnifiedSSM,
    output_root: Path,
    seed: int,
    module_manifest: list[dict[str, Any]],
    run_metadata: dict[str, Any],
) -> tuple[Path, Path, str]:
    output_root = output_root.expanduser().resolve()
    models_dir = output_root / "Models"
    reports_dir = output_root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    run_id = v4._next_checkpoint_id(models_dir, reports_dir)
    saved_at_utc = datetime.now(timezone.utc).isoformat()
    checkpoint_path = models_dir / f"{run_id}.pt"
    report_path = reports_dir / f"{run_id}.json"

    checkpoint_payload = {
        "checkpoint_schema_version": v4.CHECKPOINT_SCHEMA_VERSION,
        "modular_schema_version": MODULAR_SCHEMA_VERSION,
        "architecture_name": v4.ARCHITECTURE_NAME,
        "architecture_version": MODULAR_ARCHITECTURE_VERSION,
        "pure_ssm": True,
        "attention_layers": 0,
        "model_config": asdict(model.config),
        "udis_config": asdict(model.udis_config) if model.udis_config is not None else None,
        "audio_config": asdict(model.audio_config) if model.audio_config is not None else None,
        "tokenizer": model.tokenizer.to_dict(),
        "module_manifest": module_manifest,
        "model_state_dict": model.state_dict(),
        "seed": int(seed),
        "saved_at_utc": saved_at_utc,
        "run_metadata": run_metadata,
    }

    tmp_ckpt: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=models_dir, prefix=f".{run_id}.", suffix=".tmp", delete=False
        ) as handle:
            tmp_ckpt = Path(handle.name)
        torch.save(checkpoint_payload, tmp_ckpt)
        os.replace(tmp_ckpt, checkpoint_path)
        tmp_ckpt = None
    finally:
        if tmp_ckpt is not None:
            tmp_ckpt.unlink(missing_ok=True)

    checkpoint_hash = v4.sha256_file(checkpoint_path)
    report_payload = {
        "report_schema_version": 5,
        "run_id": run_id,
        "saved_at_utc": saved_at_utc,
        "architecture_name": v4.ARCHITECTURE_NAME,
        "architecture_version": MODULAR_ARCHITECTURE_VERSION,
        "pure_ssm": True,
        "attention_layers": 0,
        "model_config": asdict(model.config),
        "module_manifest": module_manifest,
        "seed": int(seed),
        "run_metadata": run_metadata,
        "checkpoint": {
            "path": checkpoint_path.relative_to(output_root).as_posix(),
            "sha256": checkpoint_hash,
            "bytes": checkpoint_path.stat().st_size,
        },
    }
    v4._atomic_write_json(report_path, report_payload)
    return checkpoint_path, report_path, checkpoint_hash


def _extract_ans(generated_text: str, prompt: str) -> str:
    tail = generated_text[len(prompt) :] if generated_text.startswith(prompt) else generated_text
    first_line = tail.splitlines()[0] if tail.splitlines() else tail
    m = re.search(r"Ans:\s*([^\r\n]+)", first_line)
    if m:
        return m.group(1).strip()
    return first_line.strip()


def _answers_match(pred: str, target: str) -> bool:
    if pred == target:
        return True
    try:
        return abs(float(pred) - float(target)) < 1e-4
    except ValueError:
        return False


@torch.no_grad()
def evaluate_suite(
    model: v4.GutenbergUnifiedSSM,
    suite_path: Path,
    device: torch.device,
    max_new_tokens: int = 180,
) -> dict[str, Any]:
    model.eval()
    items = json.loads(suite_path.read_text(encoding="utf-8"))
    by_branch: dict[str, list[int]] = {}
    branch_sample_counts: dict[str, int] = {}
    samples: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    passed = 0

    for item in items:
        branch = item["branch"]
        prompt = item["prompt"]
        target = str(item["target_answer"]).strip()
        set_bank_gates_for_prompt(model, prompt)
        ids = torch.tensor(
            [model.tokenizer.encode(prompt, add_bos=True, add_eos=False)],
            dtype=torch.long,
            device=device,
        )
        out_ids = model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.0, top_k=1)
        gen_text = decode_tokens(model.tokenizer, out_ids[0].tolist())
        pred = _extract_ans(gen_text, prompt)
        ok = _answers_match(pred, target)
        passed += int(ok)
        by_branch.setdefault(branch, [0, 0])
        by_branch[branch][0] += int(ok)
        by_branch[branch][1] += 1

        record = {
            "branch": branch,
            "prompt": prompt,
            "target": target,
            "predicted": pred,
            "passed": ok,
        }
        if branch_sample_counts.get(branch, 0) < 2 and len(samples) < 12:
            samples.append(record)
            branch_sample_counts[branch] = branch_sample_counts.get(branch, 0) + 1
        if not ok and len(failures) < 20:
            failures.append(record)

    total = max(1, len(items))
    pct = round((100.0 * passed) / total, 2)
    return {
        "suite_path": str(suite_path),
        "passed": passed,
        "total": len(items),
        "percentage": pct,
        "score_ratio": round(passed / total, 4),
        "breakdown": {k: f"{v[0]}/{v[1]}" for k, v in by_branch.items()},
        "sample_predictions": samples,
        "failures": failures,
    }


def evaluate_stage1a_locked(model: v4.GutenbergUnifiedSSM, device: torch.device) -> dict[str, Any]:
    set_bank_gates_for_prompt(model, "Add: 1 + 1 |")
    res = v4.evaluate_math_proficiency(model, device)
    set_all_bank_gates(model, 1.0)
    return res


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gutenberg Modular Auto-Freeze & Residual LoRA Refinement v0.5.1"
    )
    parser.add_argument(
        "--mode",
        choices=["train-module", "eval-suite", "generate", "promote-bank"],
        required=True,
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/cache"))
    parser.add_argument("--module-name", default="stage1b_calculus_refine")
    parser.add_argument("--old-module-name", default="stage1b_foundational_math")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--freeze-threshold", type=float, default=100.0)
    parser.add_argument("--answer-weight", type=float, default=1.0)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--eval-suite", type=Path)
    parser.add_argument("--eval-base-math", action="store_true")
    parser.add_argument("--seq-len", type=int, default=160)
    parser.add_argument("--math-replay-ratio", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--eval-batches", type=int, default=1)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--warmup-steps", type=int, default=15)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--prompt", default="Calc: x0=8, v0=5, a=-2, dt=1 |")
    parser.add_argument("--max-new-tokens", type=int, default=180)
    args = parser.parse_args()

    runtime_info = v4.configure_cpu_runtime(requested_threads=args.threads)
    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    model, manifest = load_modular_checkpoint(args.init_checkpoint, device)
    delimiter_token_ids = _resolve_delimiter_token_ids(model.tokenizer)
    eos_ids = model.tokenizer.encode("", add_bos=False, add_eos=True)
    eos_token_id = getattr(model.tokenizer, "eos_id", eos_ids[0] if eos_ids else v4.EOS_TOKEN_ID)
    pad_token_id = getattr(model.tokenizer, "pad_id", v4.PAD_TOKEN_ID)

    if args.mode == "promote-bank":
        found = False
        for mod in model.modules():
            if isinstance(mod, LoRABank) and mod.name == args.old_module_name:
                mod.name = args.module_name
                mod.freeze()
                found = True
        if not found:
            raise ValueError(f"Bank '{args.old_module_name}' not found in {args.init_checkpoint}")
        for entry in manifest:
            if entry["id"] == args.old_module_name:
                entry["id"] = args.module_name
                entry["frozen"] = True
                if args.eval_suite is None:
                    entry["score"] = 1.0
        suite_result = (
            evaluate_suite(model, args.eval_suite, device, args.max_new_tokens)
            if args.eval_suite is not None
            else None
        )
        if suite_result is not None:
            for entry in manifest:
                if entry["id"] == args.module_name:
                    entry["score"] = suite_result["score_ratio"]
        ckpt_path, report_path, _ = save_modular_checkpoint(
            model=model,
            output_root=args.output_root,
            seed=args.seed,
            module_manifest=manifest,
            run_metadata={"promoted_from": str(args.init_checkpoint), "suite_eval": suite_result},
        )
        print(
            json.dumps(
                {
                    "saved": str(ckpt_path),
                    "report": str(report_path),
                    "module_manifest": manifest,
                    "suite_eval": suite_result,
                },
                indent=2,
            )
        )
        return 0

    if args.mode == "eval-suite":
        res: dict[str, Any] = {
            "checkpoint": str(args.init_checkpoint),
            "module_manifest": manifest,
        }
        if args.eval_suite is not None:
            res["suite_eval"] = evaluate_suite(model, args.eval_suite, device, args.max_new_tokens)
        if args.eval_base_math:
            res["stage1a_base_math"] = evaluate_stage1a_locked(model, device)
        if args.eval_suite is None and not args.eval_base_math:
            raise ValueError("Specify --eval-suite and/or --eval-base-math for --mode eval-suite")
        print(json.dumps(res, indent=2))
        return 0

    if args.mode == "generate":
        set_bank_gates_for_prompt(model, args.prompt)
        ids = torch.tensor(
            [model.tokenizer.encode(args.prompt, add_bos=True, add_eos=False)],
            dtype=torch.long,
            device=device,
        )
        out_ids = model.generate(ids, max_new_tokens=args.max_new_tokens, temperature=0.0, top_k=1)
        print(decode_tokens(model.tokenizer, out_ids[0].tolist()))
        return 0

    if args.data is None:
        raise ValueError("--data is required for --mode train-module")

    for p in model.parameters():
        p.requires_grad_(False)

    has_any_bank = any(m.get("type") == "adapter_bank" for m in manifest)
    if not has_any_bank:
        wrap_layers_for_modular_banks(model)

    existing = next((m for m in manifest if m["id"] == args.module_name), None)
    if existing is not None:
        if existing.get("frozen", False):
            raise RuntimeError(
                f"Module '{args.module_name}' is already sealed & frozen at {existing.get('score', 0)*100:.1f}%. "
                "Specify a new --module-name to grow incremental parameters."
            )
        for mod in model.modules():
            if isinstance(mod, LoRABank) and mod.name == args.module_name:
                mod.lora_A.requires_grad_(True)
                mod.lora_B.requires_grad_(True)
        added_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        added_params = attach_bank_to_all(
            model,
            bank_name=args.module_name,
            rank=args.rank,
            alpha=args.alpha,
            dropout=args.dropout,
            frozen=False,
        )
        manifest.append(
            {
                "id": args.module_name,
                "type": "adapter_bank",
                "rank": args.rank,
                "alpha": args.alpha,
                "dropout": args.dropout,
                "params": added_params,
                "score": 0.0,
                "frozen": False,
            }
        )

    tok_type = model.tokenizer.to_dict().get("type", "byte")
    train_ds, val_ds, _, dataset_stats = v4.load_jsonl_datasets(
        data_path=args.data,
        tokenizer=model.tokenizer,
        seq_len=args.seq_len,
        seed=args.seed,
        math_replay_ratio=args.math_replay_ratio,
        cache_dir=args.cache_dir,
        tokenizer_type=tok_type,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[modular] base+frozen={total_params - added_params:,} | "
        f"active_trainable({args.module_name})={added_params:,} | total={total_params:,} | "
        f"answer_weight={args.answer_weight}",
        file=sys.stderr,
    )

    optimizer = torch.optim.AdamW(
        v4.build_optimizer_param_groups(model, weight_decay=args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    def _lr_mult(step_idx: int) -> float:
        if args.warmup_steps > 0 and step_idx <= args.warmup_steps:
            return float(step_idx) / float(max(1, args.warmup_steps))
        prog = min(
            max(
                float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps)),
                0.0,
            ),
            1.0,
        )
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_mult)
    train_gen = torch.Generator(device="cpu").manual_seed(args.seed + 202)
    set_only_bank_active(model, args.module_name)
    init_val_loss, _ = v4.evaluate_language_model(
        model, val_ds, args.batch_size, args.eval_batches, args.seed, device
    )
    tokens_per_step = args.batch_size * args.grad_accum * train_ds.seq_len
    started = time.perf_counter()
    milestones: list[dict[str, Any]] = []

    model.train()
    enforce_frozen_eval_mode(model)
    set_only_bank_active(model, args.module_name)
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            bx, by = train_ds.sample_batch(args.batch_size, train_gen, device)
            if args.answer_weight > 1.0:
                out = model(bx, labels=None, validate_inputs=False)
                logits = out[0] if isinstance(out, tuple) else out
                loss = compute_weighted_lm_loss(
                    logits=logits,
                    bx=bx,
                    by=by,
                    delimiter_token_ids=delimiter_token_ids,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                    answer_weight=args.answer_weight,
                )
            else:
                _, loss = model(bx, labels=by, validate_inputs=False)
            (loss / float(args.grad_accum)).backward()
            accum_loss += float(loss.detach().item()) / float(args.grad_accum)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            v_loss, v_ppl = v4.evaluate_language_model(
                model, val_ds, args.batch_size, args.eval_batches, args.seed, device
            )
            model.train()
            enforce_frozen_eval_mode(model)
            set_only_bank_active(model, args.module_name)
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
                f"[step {step:04d}/{args.steps:04d}] train_loss={entry['train_loss']:.4f} | "
                f"val_loss={entry['val_loss']:.4f} | val_ppl={entry['val_perplexity']:.2f} | "
                f"tok/s={entry['tokens_per_sec']:.1f}",
                file=sys.stderr,
            )

    total_elapsed = time.perf_counter() - started
    suite_result = None
    auto_frozen = False
    if args.eval_suite is not None:
        suite_result = evaluate_suite(model, args.eval_suite, device, args.max_new_tokens)
        score_pct = suite_result["percentage"]
        for entry in manifest:
            if entry["id"] == args.module_name:
                entry["score"] = suite_result["score_ratio"]
                if score_pct >= args.freeze_threshold:
                    entry["frozen"] = True
                    auto_frozen = True
                    freeze_bank_everywhere(model, args.module_name)

    base_math_result = evaluate_stage1a_locked(model, device) if args.eval_base_math else None
    if (
        base_math_result is not None
        and args.eval_suite is None
        and args.module_name.startswith("stage1a_arithmetic")
    ):
        score_pct = base_math_result["percentage"]
        for entry in manifest:
            if entry["id"] == args.module_name:
                entry["score"] = round(score_pct / 100.0, 4)
                if score_pct >= args.freeze_threshold:
                    entry["frozen"] = True
                    auto_frozen = True
                    freeze_bank_everywhere(model, args.module_name)

    run_metadata = {
        "active_module": args.module_name,
        "auto_frozen_at_threshold": auto_frozen,
        "freeze_threshold_pct": args.freeze_threshold,
        "answer_weight": args.answer_weight,
        "total_parameter_count": total_params,
        "active_trainable_count": added_params,
        "frozen_parameter_count": total_params if auto_frozen else (total_params - added_params),
        "dataset": dataset_stats,
        "max_steps": args.steps,
        "tokens_per_step": tokens_per_step,
        "initial_val_loss": round(init_val_loss, 4),
        "final_val_loss": milestones[-1]["val_loss"],
        "final_val_perplexity": milestones[-1]["val_perplexity"],
        "elapsed_seconds": round(total_elapsed, 4),
        "avg_tokens_per_sec": round((args.steps * tokens_per_step) / max(total_elapsed, 1e-6), 1),
        "progress": milestones,
        "suite_eval": suite_result,
        "stage1a_base_math": base_math_result,
        "cpu_runtime": runtime_info,
    }

    ckpt_path, report_path, _ = save_modular_checkpoint(
        model=model,
        output_root=args.output_root,
        seed=args.seed,
        module_manifest=manifest,
        run_metadata=run_metadata,
    )

    print(
        json.dumps(
            {
                "saved": str(ckpt_path),
                "report": str(report_path),
                "module_manifest": manifest,
                "auto_frozen": auto_frozen,
                "suite_eval": suite_result,
                "stage1a_base_math": base_math_result,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())