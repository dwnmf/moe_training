#!/usr/bin/env python
"""Generic SFT CLI with Unsloth-first loading and assistant-only loss."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant.
For tasks that require reasoning, write your internal reasoning inside <think>...</think> and then give the final answer outside the tags.
Be accurate, explicit about uncertainty, and concise in the final answer."""

GENERIC_FALLBACK_CHAT_TEMPLATE = """{% for message in messages %}
{% if message['role'] == 'system' %}System: {{ message['content'] }}
{% elif message['role'] == 'user' %}User: {{ message['content'] }}
{% elif message['role'] == 'assistant' %}Assistant: {{ message['content'] }}
{% else %}{{ message['role'] | capitalize }}: {{ message['content'] }}
{% endif %}
{% endfor %}{% if add_generation_prompt %}Assistant: {% endif %}"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def configure_environment() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def word_count(value: Any) -> int:
    return len(clean_text(value).split())


def extract_original_text(original: Any) -> str:
    if original is None:
        return ""

    if isinstance(original, dict):
        return clean_text(original.get("text", ""))

    if isinstance(original, str):
        stripped = original.strip()
        if not stripped:
            return ""
        try:
            parsed = json.loads(stripped)
        except Exception:
            return stripped
        if isinstance(parsed, dict):
            return clean_text(parsed.get("text", stripped))
        return stripped

    return clean_text(original)


def build_assistant_content(thinking: str, solution: str) -> str:
    thinking = clean_text(thinking)
    solution = clean_text(solution)

    parts: list[str] = []
    if thinking:
        parts.append(f"<think>\n{thinking}\n</think>")
    if solution:
        parts.append(solution)
    return "\n\n".join(parts).strip()


def build_messages(problem: str, assistant_content: str, system_prompt: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    system_prompt = clean_text(system_prompt)
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": clean_text(problem)})
    messages.append({"role": "assistant", "content": clean_text(assistant_content)})
    return messages


def is_quality_ds1(example: dict[str, Any]) -> bool:
    problem = clean_text(example.get("problem", ""))
    thinking = clean_text(example.get("thinking", ""))
    solution = clean_text(example.get("solution", ""))
    return bool(problem) and word_count(thinking) >= 10 and word_count(solution) >= 3


def is_quality_ds2(example: dict[str, Any]) -> bool:
    problem = extract_original_text(example.get("original_data"))
    thinking = clean_text(example.get("model_thoughts", ""))
    solution = clean_text(example.get("model_response", ""))
    return bool(problem) and word_count(thinking) >= 10 and word_count(solution) >= 3


def normalize_ds1(example: dict[str, Any], system_prompt: str) -> dict[str, Any]:
    assistant_content = build_assistant_content(
        example.get("thinking", ""),
        example.get("solution", ""),
    )
    return {
        "messages": build_messages(example.get("problem", ""), assistant_content, system_prompt),
        "source_dataset": "ds1",
    }


def normalize_ds2(example: dict[str, Any], system_prompt: str) -> dict[str, Any]:
    assistant_content = build_assistant_content(
        example.get("model_thoughts", ""),
        example.get("model_response", ""),
    )
    return {
        "messages": build_messages(
            extract_original_text(example.get("original_data")),
            assistant_content,
            system_prompt,
        ),
        "source_dataset": "ds2",
    }


def to_list(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("Expected a single tokenized sequence, got a batch instead.")
        value = value[0]
    return list(value)


def get_text_tokenizer(tokenizer: Any) -> Any:
    return tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer


def get_chat_template_tokenizer(tokenizer: Any) -> Any:
    text_tokenizer = get_text_tokenizer(tokenizer)
    return tokenizer if hasattr(tokenizer, "apply_chat_template") else text_tokenizer


def set_chat_template(tokenizer: Any, template_text: str) -> Any:
    tokenizer.chat_template = template_text
    text_tokenizer = get_text_tokenizer(tokenizer)
    text_tokenizer.chat_template = template_text
    if hasattr(tokenizer, "tokenizer"):
        tokenizer.tokenizer.chat_template = template_text
    return tokenizer


def sanitize_slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
    return slug.strip("._-") or "run"


def resolve_chat_template(
    tokenizer: Any,
    chat_template_mode: str,
    chat_template_name: str | None,
    chat_template_text: str | None,
    use_fallback_template: bool,
) -> tuple[Any, str]:
    from unsloth.chat_templates import get_chat_template

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    text_tokenizer = get_text_tokenizer(tokenizer)
    native_template = getattr(text_tokenizer, "chat_template", None)

    if chat_template_mode == "inline":
        if not chat_template_text:
            raise ValueError("chat_template_mode=inline requires chat_template_text.")
        return set_chat_template(tokenizer, chat_template_text), "inline chat_template"

    if chat_template_mode == "tokenizer":
        if not native_template:
            raise ValueError("Native chat_template is not set on the tokenizer.")
        return tokenizer, "native tokenizer chat_template"

    if chat_template_mode == "unsloth":
        if not chat_template_name:
            raise ValueError("chat_template_mode=unsloth requires chat_template_name.")
        tokenizer = get_chat_template(tokenizer, chat_template=chat_template_name)
        return tokenizer, f"unsloth:{chat_template_name}"

    if native_template:
        return tokenizer, "native tokenizer chat_template"

    if chat_template_name:
        tokenizer = get_chat_template(tokenizer, chat_template=chat_template_name)
        return tokenizer, f"unsloth:{chat_template_name} (fallback)"

    if use_fallback_template:
        return set_chat_template(tokenizer, GENERIC_FALLBACK_CHAT_TEMPLATE), "generic fallback template"

    raise ValueError(
        "No chat template found on the tokenizer. Provide --chat-template-file, "
        "--chat-template-text, --chat-template-name, or enable --use-fallback-template."
    )


def tokenize_with_offset_mask(
    messages: list[dict[str, str]],
    chat_tokenizer: Any,
    text_tokenizer: Any,
) -> dict[str, Any] | None:
    prompt_messages = messages[:-1]
    prompt_text = chat_tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = chat_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    if not full_text.startswith(prompt_text):
        return None

    encoding = text_tokenizer(
        full_text,
        add_special_tokens=False,
        return_attention_mask=True,
        return_offsets_mapping=True,
    )
    if "offset_mapping" not in encoding:
        return None

    input_ids = to_list(encoding["input_ids"])
    attention_mask = to_list(encoding["attention_mask"])
    offsets = encoding["offset_mapping"]
    assistant_start = len(prompt_text)

    labels: list[int] = []
    supervised_tokens = 0
    for token_id, (start, end) in zip(input_ids, offsets):
        if end <= assistant_start:
            labels.append(-100)
            continue
        labels.append(token_id)
        supervised_tokens += 1

    if supervised_tokens == 0:
        raise ValueError("Assistant mask removed the entire target. Check the chat template.")

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "seq_len": len(input_ids),
        "supervised_tokens": supervised_tokens,
        "mask_source": "offset_mapping",
    }


def tokenize_with_assistant_mask(messages: list[dict[str, str]], chat_tokenizer: Any) -> dict[str, Any] | None:
    tokenized = chat_tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    assistant_mask = tokenized.get("assistant_masks") or tokenized.get("assistant_tokens_mask")
    if assistant_mask is None:
        return None

    input_ids = to_list(tokenized["input_ids"])
    attention_mask = to_list(tokenized.get("attention_mask", [1] * len(input_ids)))
    assistant_mask = to_list(assistant_mask)

    labels = [token_id if mask else -100 for token_id, mask in zip(input_ids, assistant_mask)]
    supervised_tokens = sum(mask == 1 for mask in assistant_mask)
    if supervised_tokens == 0:
        raise ValueError("Assistant mask is empty. Check the chat template.")

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "seq_len": len(input_ids),
        "supervised_tokens": supervised_tokens,
        "mask_source": "assistant_mask",
    }


def tokenize_with_generation_prefix(messages: list[dict[str, str]], chat_tokenizer: Any) -> dict[str, Any]:
    prompt_messages = messages[:-1]
    prompt_batch = chat_tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )
    full_batch = chat_tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
    )

    prompt_ids = to_list(prompt_batch["input_ids"])
    full_ids = to_list(full_batch["input_ids"])
    attention_mask = to_list(full_batch.get("attention_mask", [1] * len(full_ids)))

    if full_ids[: len(prompt_ids)] != prompt_ids:
        common_prefix = 0
        for prompt_id, full_id in zip(prompt_ids, full_ids):
            if prompt_id != full_id:
                break
            common_prefix += 1
        raise ValueError(
            "Could not align the assistant boundary from the chat template. "
            f"prompt_tokens={len(prompt_ids)} full_tokens={len(full_ids)} common_prefix={common_prefix}."
        )

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    supervised_tokens = len(full_ids) - len(prompt_ids)
    if supervised_tokens <= 0:
        raise ValueError("No assistant tokens remained after masking.")

    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "seq_len": len(full_ids),
        "supervised_tokens": supervised_tokens,
        "mask_source": "generation_prefix",
    }


def tokenize_example(example: dict[str, Any], chat_tokenizer: Any, text_tokenizer: Any) -> dict[str, Any]:
    messages = example["messages"]
    errors: list[str] = []

    try:
        offset_masked = tokenize_with_offset_mask(messages, chat_tokenizer, text_tokenizer)
        if offset_masked is not None:
            return offset_masked
        errors.append("offset_mapping returned no usable boundary")
    except Exception as exc:
        errors.append(f"offset_mapping: {exc}")

    try:
        assistant_masked = tokenize_with_assistant_mask(messages, chat_tokenizer)
        if assistant_masked is not None:
            return assistant_masked
        errors.append("assistant_mask returned no usable boundary")
    except Exception as exc:
        errors.append(f"assistant_mask: {exc}")

    try:
        return tokenize_with_generation_prefix(messages, chat_tokenizer)
    except Exception as exc:
        errors.append(f"generation_prefix: {exc}")
        raise ValueError("Failed to build assistant-only labels. " + " | ".join(errors)) from exc


@dataclass
class RunConfig:
    loader_backend: str
    model_name: str
    trust_remote_code: bool
    output_root: str
    run_name: str
    run_slug: str
    base_dir: str
    output_dir: str
    lora_dir: str
    merged_dir: str
    gguf_dir: str
    metrics_dir: str
    logs_dir: str
    state_path: str
    run_config_path: str
    train_metrics_path: str
    eval_metrics_path: str
    system_metrics_path: str
    events_path: str
    console_log_path: str
    dataset1_name: str
    dataset1_split: str
    dataset2_name: str
    dataset2_split: str
    system_prompt: str
    chat_template_mode: str
    chat_template_name: str | None
    chat_template_text: str | None
    use_fallback_template: bool
    use_4bit: bool
    max_seq_len: int
    num_proc: int
    tokenize_num_proc: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    use_rslora: bool
    use_dora: bool
    lora_target_modules: list[str] | None
    epochs: float
    batch_size: int
    grad_accum: int
    learning_rate: float
    warmup_steps: int
    weight_decay: float
    group_by_length: bool
    eval_ratio: float
    eval_steps: int
    eval_max_samples: int
    save_steps: int
    save_total_limit: int
    logging_steps: int
    seed: int
    neftune_noise_alpha: float | None
    preview_index: int
    preview_max_new_tokens: int
    save_merged: bool
    save_gguf: bool
    resume_from_checkpoint: str | None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a conversational SFT LoRA model with assistant-only loss.",
    )

    parser.add_argument("--loader-backend", choices=("auto", "unsloth", "transformers"), default="auto")
    parser.add_argument("--qwen-variant", default="9B")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT", "outputs"))
    parser.add_argument("--chat-template-mode", choices=("auto", "tokenizer", "unsloth", "inline"), default="auto")
    parser.add_argument("--chat-template-name", default=None)
    parser.add_argument("--chat-template-file", default=None)
    parser.add_argument("--chat-template-text", default=None)
    parser.add_argument("--use-fallback-template", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--list-unsloth-chat-templates", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--find-chat-template", default=None)

    parser.add_argument(
        "--use-4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load the base model in 4-bit.",
    )
    parser.add_argument("--max-seq-len", type=int, default=3072)
    parser.add_argument("--num-proc", type=int, default=max(1, min(8, os.cpu_count() or 2)))
    parser.add_argument("--tokenize-num-proc", type=int, default=1)

    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--use-rslora", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-dora", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--lora-target-modules",
        default=None,
        help="Comma-separated target module leaf names. If omitted, the script auto-detects them.",
    )

    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--group-by-length", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-ratio", type=float, default=0.02)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--eval-max-samples", type=int, default=256)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neftune-noise-alpha", type=float, default=5.0)
    parser.add_argument("--resume-from-checkpoint", default=None)

    parser.add_argument("--dataset1-name", default="nohurry/Opus-4.6-Reasoning-3000x-filtered")
    parser.add_argument("--dataset1-split", default="train")
    parser.add_argument("--dataset2-name", default="Roman1111111/gemini-3-pro-10000x-hard-high-reasoning")
    parser.add_argument("--dataset2-split", default="train")

    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--system-prompt-file", default=None)
    parser.add_argument("--disable-system-prompt", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--preview-index", type=int, default=42)
    parser.add_argument("--preview-max-new-tokens", type=int, default=1024)
    parser.add_argument("--save-merged", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-gguf", action=argparse.BooleanOptionalAction, default=False)

    return parser


def build_config(args: argparse.Namespace) -> RunConfig:
    system_prompt = args.system_prompt
    if args.system_prompt_file:
        system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8").strip()
    if args.disable_system_prompt:
        system_prompt = ""

    chat_template_text = args.chat_template_text
    if args.chat_template_file:
        chat_template_text = Path(args.chat_template_file).read_text(encoding="utf-8")

    lora_target_modules = None
    if args.lora_target_modules:
        lora_target_modules = [part.strip() for part in args.lora_target_modules.split(",") if part.strip()]

    model_name = args.model_name or f"Qwen/Qwen3.5-{args.qwen_variant}"
    inferred_resume_base_dir = None
    if args.resume_from_checkpoint:
        checkpoint_path = Path(args.resume_from_checkpoint).resolve()
        if checkpoint_path.name.startswith("checkpoint-") and checkpoint_path.parent.name == "trainer":
            inferred_resume_base_dir = checkpoint_path.parent.parent

    run_name = args.run_name
    if inferred_resume_base_dir is not None and not run_name:
        run_name = inferred_resume_base_dir.name
    if not run_name:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{sanitize_slug(model_name)}_{timestamp}"

    run_slug = sanitize_slug(run_name)
    base_dir = inferred_resume_base_dir or (Path(args.output_root) / run_slug)
    output_dir = base_dir / "trainer"
    lora_dir = base_dir / "lora"
    merged_dir = base_dir / "merged_fp16"
    gguf_dir = base_dir / "gguf"
    metrics_dir = base_dir / "metrics"
    logs_dir = base_dir / "logs"
    state_path = base_dir / "run_state.json"
    run_config_path = base_dir / "run_config.json"
    train_metrics_path = metrics_dir / "train_metrics.jsonl"
    eval_metrics_path = metrics_dir / "eval_metrics.jsonl"
    system_metrics_path = metrics_dir / "system_metrics.jsonl"
    events_path = metrics_dir / "events.jsonl"
    console_log_path = logs_dir / "console.log"

    for directory in (output_dir, lora_dir, merged_dir, gguf_dir, metrics_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return RunConfig(
        loader_backend=args.loader_backend,
        model_name=model_name,
        trust_remote_code=args.trust_remote_code,
        output_root=str(Path(args.output_root)),
        run_name=run_name,
        run_slug=run_slug,
        base_dir=str(base_dir),
        output_dir=str(output_dir),
        lora_dir=str(lora_dir),
        merged_dir=str(merged_dir),
        gguf_dir=str(gguf_dir),
        metrics_dir=str(metrics_dir),
        logs_dir=str(logs_dir),
        state_path=str(state_path),
        run_config_path=str(run_config_path),
        train_metrics_path=str(train_metrics_path),
        eval_metrics_path=str(eval_metrics_path),
        system_metrics_path=str(system_metrics_path),
        events_path=str(events_path),
        console_log_path=str(console_log_path),
        dataset1_name=args.dataset1_name,
        dataset1_split=args.dataset1_split,
        dataset2_name=args.dataset2_name,
        dataset2_split=args.dataset2_split,
        system_prompt=system_prompt,
        chat_template_mode=args.chat_template_mode,
        chat_template_name=args.chat_template_name,
        chat_template_text=chat_template_text,
        use_fallback_template=args.use_fallback_template,
        use_4bit=args.use_4bit,
        max_seq_len=args.max_seq_len,
        num_proc=args.num_proc,
        tokenize_num_proc=max(1, args.tokenize_num_proc),
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_rslora=args.use_rslora,
        use_dora=args.use_dora,
        lora_target_modules=lora_target_modules,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        group_by_length=args.group_by_length,
        eval_ratio=max(0.0, args.eval_ratio),
        eval_steps=args.eval_steps,
        eval_max_samples=max(0, args.eval_max_samples),
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        seed=args.seed,
        neftune_noise_alpha=args.neftune_noise_alpha,
        preview_index=args.preview_index,
        preview_max_new_tokens=args.preview_max_new_tokens,
        save_merged=args.save_merged,
        save_gguf=args.save_gguf,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )


def save_run_config(config: RunConfig, template_source: str) -> None:
    payload = asdict(config)
    payload["resolved_chat_template"] = template_source
    Path(config.run_config_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def clear_jsonl(path: str) -> None:
    Path(path).write_text("", encoding="utf-8")


def append_jsonl(path: str, payload: dict[str, Any]) -> None:
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


class RunStateTracker:
    def __init__(self, config: RunConfig) -> None:
        self.config = config

    @property
    def path(self) -> Path:
        return Path(self.config.state_path)

    def read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def write(self, payload: dict[str, Any]) -> None:
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def update(self, **fields: Any) -> dict[str, Any]:
        payload = self.read()
        payload.update(fields)
        payload["updated_at"] = utc_now_iso()
        self.write(payload)
        return payload

    def initialize(self) -> None:
        self.write(
            {
                "run_slug": self.config.run_slug,
                "model_name": self.config.model_name,
                "status": "starting",
                "pid": os.getpid(),
                "base_dir": self.config.base_dir,
                "output_dir": self.config.output_dir,
                "console_log_path": self.config.console_log_path,
                "run_config_path": self.config.run_config_path,
                "train_metrics_path": self.config.train_metrics_path,
                "eval_metrics_path": self.config.eval_metrics_path,
                "system_metrics_path": self.config.system_metrics_path,
                "events_path": self.config.events_path,
                "started_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
                "command": [sys.executable, *sys.argv],
            }
        )


def call_with_supported_kwargs(fn: Any, **kwargs: Any) -> Any:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**kwargs)

    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_kwargs:
        return fn(**kwargs)

    filtered = {key: value for key, value in kwargs.items() if key in signature.parameters}
    return fn(**filtered)


def list_unsloth_chat_templates(find_substring: str | None = None) -> None:
    from unsloth.chat_templates import CHAT_TEMPLATES

    names = sorted(CHAT_TEMPLATES.keys())
    if find_substring:
        needle = find_substring.lower()
        names = [name for name in names if needle in name.lower()]

    if not names:
        print("No Unsloth chat templates matched the query.")
        return

    print("Available Unsloth chat templates:")
    for name in names:
        print(name)


def build_system_metrics() -> dict[str, Any]:
    payload: dict[str, Any] = {"timestamp": utc_now_iso()}
    try:
        import psutil

        vm = psutil.virtual_memory()
        payload["cpu_percent"] = psutil.cpu_percent(interval=None)
        payload["ram_used_gb"] = round(vm.used / 1024**3, 3)
        payload["ram_percent"] = vm.percent
    except Exception:
        payload["cpu_percent"] = None
        payload["ram_used_gb"] = None
        payload["ram_percent"] = None

    try:
        import torch

        if torch.cuda.is_available():
            payload["gpu_memory_allocated_gb"] = round(torch.cuda.memory_allocated() / 1024**3, 3)
            payload["gpu_memory_reserved_gb"] = round(torch.cuda.memory_reserved() / 1024**3, 3)
            payload["gpu_max_memory_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
        else:
            payload["gpu_memory_allocated_gb"] = 0.0
            payload["gpu_memory_reserved_gb"] = 0.0
            payload["gpu_max_memory_allocated_gb"] = 0.0
    except Exception:
        payload["gpu_memory_allocated_gb"] = None
        payload["gpu_memory_reserved_gb"] = None
        payload["gpu_max_memory_allocated_gb"] = None

    return payload


def preprocess_logits_for_metrics(logits: Any, _: Any) -> Any:
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def compute_assistant_metrics(eval_pred: Any) -> dict[str, float]:
    import numpy as np

    predictions, labels = eval_pred
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    mask = labels != -100

    supervised_tokens = int(mask.sum())
    if supervised_tokens == 0:
        return {
            "assistant_token_accuracy": 0.0,
            "assistant_sequence_exact_match": 0.0,
            "assistant_first_token_accuracy": 0.0,
            "assistant_supervised_tokens": 0.0,
        }

    token_accuracy = float((predictions[mask] == labels[mask]).mean())

    per_sequence_exact: list[float] = []
    per_sequence_first: list[float] = []
    per_sequence_lengths: list[float] = []
    for seq_preds, seq_labels, seq_mask in zip(predictions, labels, mask):
        seq_len = int(seq_mask.sum())
        if seq_len == 0:
            continue
        seq_pred_tokens = seq_preds[seq_mask]
        seq_label_tokens = seq_labels[seq_mask]
        per_sequence_exact.append(float((seq_pred_tokens == seq_label_tokens).all()))
        per_sequence_first.append(float(seq_pred_tokens[0] == seq_label_tokens[0]))
        per_sequence_lengths.append(float(seq_len))

    return {
        "assistant_token_accuracy": token_accuracy,
        "assistant_sequence_exact_match": float(sum(per_sequence_exact) / len(per_sequence_exact)),
        "assistant_first_token_accuracy": float(sum(per_sequence_first) / len(per_sequence_first)),
        "assistant_supervised_tokens": float(sum(per_sequence_lengths) / len(per_sequence_lengths)),
    }


class MetricsWriterCallback:
    def __init__(
        self,
        config: RunConfig,
        tracker: RunStateTracker,
        dataset_stats: dict[str, Any],
    ) -> None:
        self.config = config
        self.tracker = tracker
        self.dataset_stats = dataset_stats

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.tracker.update(
            status="running",
            global_step=int(getattr(state, "global_step", 0)),
            epoch=float(getattr(state, "epoch", 0.0) or 0.0),
            dataset_stats=self.dataset_stats,
        )
        append_jsonl(
            self.config.events_path,
            {
                "timestamp": utc_now_iso(),
                "event": "train_begin",
                "global_step": int(getattr(state, "global_step", 0)),
                "dataset_stats": self.dataset_stats,
            },
        )

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        logs = logs or {}
        record = {
            "timestamp": utc_now_iso(),
            "global_step": int(getattr(state, "global_step", 0)),
            "epoch": float(getattr(state, "epoch", 0.0) or 0.0),
            **logs,
        }
        if "eval_loss" in logs:
            try:
                record["eval_perplexity"] = math.exp(min(float(logs["eval_loss"]), 20.0))
            except Exception:
                record["eval_perplexity"] = None
            append_jsonl(self.config.eval_metrics_path, record)
        else:
            append_jsonl(self.config.train_metrics_path, record)

        append_jsonl(
            self.config.system_metrics_path,
            {
                "global_step": record["global_step"],
                "epoch": record["epoch"],
                **build_system_metrics(),
            },
        )
        self.tracker.update(
            global_step=record["global_step"],
            epoch=record["epoch"],
            last_metrics=record,
        )

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        append_jsonl(
            self.config.events_path,
            {
                "timestamp": utc_now_iso(),
                "event": "checkpoint_saved",
                "global_step": int(state.global_step),
                "checkpoint_dir": checkpoint_dir,
            },
        )
        self.tracker.update(last_checkpoint=checkpoint_dir, global_step=int(state.global_step))

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.tracker.update(
            status="completed",
            global_step=int(getattr(state, "global_step", 0)),
            epoch=float(getattr(state, "epoch", 0.0) or 0.0),
            completed_at=utc_now_iso(),
        )
        append_jsonl(
            self.config.events_path,
            {
                "timestamp": utc_now_iso(),
                "event": "train_end",
                "global_step": int(getattr(state, "global_step", 0)),
            },
        )

def infer_lora_target_modules(model: Any) -> list[str]:
    preferred = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "query_key_value",
        "dense",
        "fc1",
        "fc2",
        "wq",
        "wk",
        "wv",
        "wo",
    ]
    blocked = {"lm_head", "output", "score", "router", "embed_tokens"}
    discovered: set[str] = set()

    for name, module in model.named_modules():
        leaf = name.split(".")[-1]
        class_name = module.__class__.__name__.lower()
        if leaf in blocked:
            continue
        if "linear" in class_name or "conv1d" in class_name:
            discovered.add(leaf)

    matched = [leaf for leaf in preferred if leaf in discovered]
    if matched:
        return matched
    if discovered:
        return sorted(discovered)
    raise ValueError("Could not infer LoRA target modules automatically.")


def load_model_and_tokenizer(config: RunConfig) -> tuple[Any, Any, str]:
    unsloth_error: Exception | None = None

    if config.loader_backend in {"auto", "unsloth"}:
        try:
            from unsloth import FastLanguageModel

            model, tokenizer = call_with_supported_kwargs(
                FastLanguageModel.from_pretrained,
                model_name=config.model_name,
                max_seq_length=config.max_seq_len,
                dtype=None,
                load_in_4bit=config.use_4bit,
                trust_remote_code=config.trust_remote_code,
            )
            return model, tokenizer, "unsloth"
        except Exception as exc:
            unsloth_error = exc
            if config.loader_backend == "unsloth":
                raise

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=config.trust_remote_code,
        use_fast=True,
    )

    quantization_config = None
    if config.use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype="bfloat16",
        )

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        trust_remote_code=config.trust_remote_code,
        quantization_config=quantization_config,
        device_map="auto",
    )

    if unsloth_error is not None:
        print(f"WARNING: Unsloth load failed, falling back to transformers: {unsloth_error!r}")

    return model, tokenizer, "transformers"


def apply_lora(model: Any, config: RunConfig, backend: str) -> tuple[Any, list[str]]:
    target_modules = config.lora_target_modules or infer_lora_target_modules(model)

    if backend == "unsloth":
        from unsloth import FastLanguageModel

        model = call_with_supported_kwargs(
            FastLanguageModel.get_peft_model,
            model=model,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=target_modules,
            use_gradient_checkpointing="unsloth",
            random_state=config.seed,
            use_rslora=config.use_rslora,
            use_dora=config.use_dora,
        )
        return model, target_modules

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if config.use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    peft_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
        use_rslora=config.use_rslora,
        use_dora=config.use_dora,
    )
    model = get_peft_model(model, peft_config)
    return model, target_modules


def save_outputs(model: Any, text_tokenizer: Any, config: RunConfig, backend: str) -> None:
    model.save_pretrained(config.lora_dir)
    text_tokenizer.save_pretrained(config.lora_dir)
    print(f"LoRA saved -> {config.lora_dir}")

    if config.save_merged:
        if hasattr(model, "save_pretrained_merged"):
            model.save_pretrained_merged(config.merged_dir, text_tokenizer, save_method="merged_16bit")
            text_tokenizer.save_pretrained(config.merged_dir)
            print(f"Merged fp16 saved -> {config.merged_dir}")
        elif hasattr(model, "merge_and_unload"):
            merged_model = model.merge_and_unload()
            merged_model.save_pretrained(config.merged_dir)
            text_tokenizer.save_pretrained(config.merged_dir)
            print(f"Merged fp16 saved -> {config.merged_dir}")
        else:
            print("Merged fp16 export skipped because the backend does not support model merging.")
    else:
        print("Merged fp16 export skipped.")

    if config.save_gguf:
        if hasattr(model, "save_pretrained_gguf"):
            model.save_pretrained_gguf(config.gguf_dir, text_tokenizer, quantization_method="q5_k_m")
            print(f"GGUF saved -> {config.gguf_dir}")
        else:
            print("GGUF export skipped because this backend does not support GGUF export.")
    else:
        print("GGUF export skipped.")


def prepare_datasets(
    config: RunConfig,
    chat_tokenizer: Any,
    text_tokenizer: Any,
) -> tuple[Any, Any | None, list[dict[str, str]], dict[str, Any]]:
    from datasets import concatenate_datasets, load_dataset

    print(f"DS1 raw -> {config.dataset1_name}[{config.dataset1_split}]")
    ds1_raw = load_dataset(config.dataset1_name, split=config.dataset1_split)
    ds1_filtered = ds1_raw.filter(is_quality_ds1, num_proc=config.num_proc)
    if len(ds1_filtered) == 0:
        print("WARNING: DS1 quality filter removed everything, falling back to raw DS1.")
        ds1_filtered = ds1_raw
    ds1 = ds1_filtered.map(
        normalize_ds1,
        fn_kwargs={"system_prompt": config.system_prompt},
        num_proc=config.num_proc,
        remove_columns=ds1_filtered.column_names,
    )

    print(f"DS2 raw -> {config.dataset2_name}[{config.dataset2_split}]")
    ds2_raw = load_dataset(config.dataset2_name, split=config.dataset2_split)
    ds2_filtered = ds2_raw.filter(is_quality_ds2, num_proc=config.num_proc)
    if len(ds2_filtered) == 0:
        print("WARNING: DS2 quality filter removed everything, falling back to raw DS2.")
        ds2_filtered = ds2_raw
    ds2 = ds2_filtered.map(
        normalize_ds2,
        fn_kwargs={"system_prompt": config.system_prompt},
        num_proc=config.num_proc,
        remove_columns=ds2_filtered.column_names,
    )

    combined_messages = concatenate_datasets([ds1, ds2]).shuffle(seed=config.seed)
    if len(combined_messages) == 0:
        raise ValueError("Dataset is empty after filtering and normalization.")
    preview_messages = combined_messages[min(max(config.preview_index, 0), len(combined_messages) - 1)]["messages"]

    preview_text = chat_tokenizer.apply_chat_template(
        combined_messages[0]["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    print("\nSample formatted conversation:\n")
    print(preview_text[:2000])
    print()

    map_num_proc = config.tokenize_num_proc if config.tokenize_num_proc > 1 else None
    combined_all = combined_messages.map(
        tokenize_example,
        fn_kwargs={"chat_tokenizer": chat_tokenizer, "text_tokenizer": text_tokenizer},
        num_proc=map_num_proc,
        remove_columns=combined_messages.column_names,
    )
    combined = combined_all.filter(
        lambda row: row["seq_len"] <= config.max_seq_len and row["supervised_tokens"] > 0,
        num_proc=config.num_proc,
    )
    if len(combined) == 0:
        raise ValueError(f"All examples were filtered out by max_seq_len={config.max_seq_len}.")

    lengths = combined["seq_len"]
    supervised = combined["supervised_tokens"]

    print("--- Tokenized dataset stats ---")
    print(f"Rows before length filter: {len(combined_all):,}")
    print(f"Rows after length filter : {len(combined):,}")
    print(f"Dropped too long rows    : {len(combined_all) - len(combined):,}")
    print(f"Avg seq len             : {sum(lengths) / len(lengths):.1f}")
    print(f"Avg supervised tokens   : {sum(supervised) / len(supervised):.1f}")
    print(f"Mask source             : {combined[0]['mask_source']}")
    print()

    sample = combined[0]
    supervised_ids = [token_id for token_id in sample["labels"] if token_id != -100]
    print("Sample decoded full sequence:\n")
    print(text_tokenizer.decode(sample["input_ids"]))
    print("\nSample decoded supervised target:\n")
    print(text_tokenizer.decode(supervised_ids))
    print()

    train_dataset = combined
    eval_dataset = None
    eval_rows = 0

    if config.eval_ratio > 0 and len(combined) > 1:
        eval_ratio = min(config.eval_ratio, 0.5)
        split = combined.train_test_split(test_size=eval_ratio, seed=config.seed, shuffle=True)
        train_dataset = split["train"]
        eval_dataset = split["test"]
        if config.eval_max_samples > 0 and len(eval_dataset) > config.eval_max_samples:
            eval_dataset = eval_dataset.select(range(config.eval_max_samples))
        eval_rows = len(eval_dataset)
        print("--- Eval split ---")
        print(f"Train rows: {len(train_dataset):,}")
        print(f"Eval rows : {len(eval_dataset):,}")
        print()
    else:
        print("Eval split disabled.")
        print()

    dataset_stats = {
        "total_rows": len(combined),
        "train_rows": len(train_dataset),
        "eval_rows": eval_rows,
        "avg_seq_len": round(sum(lengths) / len(lengths), 3),
        "avg_supervised_tokens": round(sum(supervised) / len(supervised), 3),
        "mask_source": combined[0]["mask_source"],
    }

    return train_dataset, eval_dataset, preview_messages, dataset_stats


def build_training_arguments(config: RunConfig, has_eval: bool) -> Any:
    import torch
    from transformers import TrainingArguments

    kwargs: dict[str, Any] = {
        "output_dir": config.output_dir,
        "num_train_epochs": config.epochs,
        "per_device_train_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.grad_accum,
        "learning_rate": config.learning_rate,
        "lr_scheduler_type": "cosine_with_min_lr",
        "warmup_steps": config.warmup_steps,
        "weight_decay": config.weight_decay,
        "optim": "paged_adamw_8bit",
        "fp16": not torch.cuda.is_bf16_supported(),
        "bf16": torch.cuda.is_bf16_supported(),
        "logging_steps": config.logging_steps,
        "save_strategy": "steps",
        "save_steps": config.save_steps,
        "save_total_limit": config.save_total_limit,
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": config.seed,
        "group_by_length": config.group_by_length,
        "logging_dir": config.logs_dir,
    }

    signature = inspect.signature(TrainingArguments.__init__)
    eval_strategy = "steps" if has_eval else "no"
    if "evaluation_strategy" in signature.parameters:
        kwargs["evaluation_strategy"] = eval_strategy
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = eval_strategy
    if has_eval:
        kwargs["eval_steps"] = config.eval_steps
        if config.save_steps % max(1, config.eval_steps) == 0:
            kwargs["load_best_model_at_end"] = True
            kwargs["metric_for_best_model"] = "eval_loss"
            kwargs["greater_is_better"] = False
    if "lr_scheduler_kwargs" in signature.parameters:
        kwargs["lr_scheduler_kwargs"] = {"min_lr": 1e-5}
    if "neftune_noise_alpha" in signature.parameters and config.neftune_noise_alpha is not None:
        kwargs["neftune_noise_alpha"] = config.neftune_noise_alpha

    return TrainingArguments(**kwargs)


def get_model_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except Exception:
        return getattr(model, "device", "cuda")


def run_preview(
    model: Any,
    tokenizer: Any,
    config: RunConfig,
    preview_messages: list[dict[str, str]],
) -> None:
    if config.preview_index < 0:
        return

    import torch

    if hasattr(model, "eval"):
        model.eval()

    messages = [message for message in preview_messages if message["role"] != "assistant"]
    user_prompt = clean_text(messages[-1]["content"]) if messages else ""
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if isinstance(inputs, dict):
        input_ids = inputs["input_ids"]
    else:
        input_ids = inputs
    input_ids = input_ids.to(get_model_device(model))

    with torch.inference_mode():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=config.preview_max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][input_ids.shape[1] :]
    response = get_text_tokenizer(tokenizer).decode(generated, skip_special_tokens=True)
    clean_response = re.sub(r"<think>.*?</think>\s*", "", response, flags=re.DOTALL).strip()

    print("--- Preview problem ---")
    print(user_prompt[:500])
    print("\n--- Preview final answer ---")
    print(clean_response)
    print("\n--- Preview raw assistant output ---")
    print(response)


def main() -> None:
    configure_environment()

    args = build_parser().parse_args()
    if args.list_unsloth_chat_templates or args.find_chat_template:
        list_unsloth_chat_templates(args.find_chat_template)
        return

    config = build_config(args)
    tracker = RunStateTracker(config)
    if not config.resume_from_checkpoint:
        clear_jsonl(config.train_metrics_path)
        clear_jsonl(config.eval_metrics_path)
        clear_jsonl(config.system_metrics_path)
        clear_jsonl(config.events_path)
    tracker.initialize()

    try:
        print(f"Backend: {config.loader_backend} (auto tries unsloth first)")
        print(f"Model: {config.model_name}")
        print(f"Run: {config.run_name}")
        print(f"Output: {config.output_dir}")
        print(f"Effective batch size: {config.batch_size * config.grad_accum}")
        print(f"LR: {config.learning_rate} | Epochs: {config.epochs} | LoRA R: {config.lora_r}")
        print(f"NUM_PROC: {config.num_proc} | MAX_SEQ_LEN: {config.max_seq_len}")

        import torch
        from transformers import DataCollatorForSeq2Seq, Trainer

        tracker.update(status="loading_model")
        model, tokenizer, resolved_backend = load_model_and_tokenizer(config)
        tokenizer, template_source = resolve_chat_template(
            tokenizer,
            chat_template_mode=config.chat_template_mode,
            chat_template_name=config.chat_template_name,
            chat_template_text=config.chat_template_text,
            use_fallback_template=config.use_fallback_template,
        )
        text_tokenizer = get_text_tokenizer(tokenizer)

        print(f"Resolved backend: {resolved_backend}")
        print(f"Resolved chat template: {template_source}")
        print(f"Pad token: {tokenizer.pad_token} | EOS token: {tokenizer.eos_token}")
        save_run_config(config, template_source)
        tracker.update(
            status="preparing_dataset",
            resolved_backend=resolved_backend,
            resolved_chat_template=template_source,
        )

        train_dataset, eval_dataset, preview_messages, dataset_stats = prepare_datasets(
            config,
            get_chat_template_tokenizer(tokenizer),
            text_tokenizer,
        )
        tracker.update(status="applying_lora", dataset_stats=dataset_stats)

        model, target_modules = apply_lora(model, config, resolved_backend)
        print(f"LoRA target modules: {', '.join(target_modules)}")
        model.print_trainable_parameters()

        data_collator = DataCollatorForSeq2Seq(
            tokenizer=text_tokenizer,
            model=model,
            padding=True,
            label_pad_token_id=-100,
            return_tensors="pt",
        )
        training_args = build_training_arguments(config, eval_dataset is not None)
        callbacks = [MetricsWriterCallback(config, tracker, dataset_stats)]

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_metrics=compute_assistant_metrics if eval_dataset is not None else None,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics if eval_dataset is not None else None,
            callbacks=callbacks,
        )
        trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)

        if eval_dataset is not None:
            final_eval = trainer.evaluate(eval_dataset=eval_dataset, metric_key_prefix="eval")
            final_record = {"timestamp": utc_now_iso(), **final_eval}
            if "eval_loss" in final_eval:
                final_record["eval_perplexity"] = math.exp(min(float(final_eval["eval_loss"]), 20.0))
            append_jsonl(config.eval_metrics_path, final_record)
            tracker.update(final_eval=final_record)

        save_outputs(model, text_tokenizer, config, resolved_backend)

        if torch.cuda.is_available():
            run_preview(model, tokenizer, config, preview_messages)
        else:
            print("Preview skipped because CUDA is not available.")

        tracker.update(status="completed", completed_at=utc_now_iso())
    except Exception as exc:
        tracker.update(
            status="failed",
            failed_at=utc_now_iso(),
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        raise


if __name__ == "__main__":
    main()
