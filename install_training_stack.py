#!/usr/bin/env python
"""Install the training stack used by the SFT CLI, including optional FlashAttention 2."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], dry_run: bool) -> None:
    printable = " ".join(cmd)
    print(f"$ {printable}")
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def install_prefix(scope: str) -> list[str]:
    prefix = [sys.executable, "-m", "uv", "pip", "install"]
    if scope == "system":
        prefix.append("--system")
    return prefix


def clear_cache_dir(path: Path, dry_run: bool) -> None:
    if not path.exists():
        return
    print(f"Removing cache -> {path}")
    if dry_run:
        return
    shutil.rmtree(path, ignore_errors=True)


def ensure_uv(dry_run: bool) -> None:
    run([sys.executable, "-m", "pip", "install", "--upgrade", "uv"], dry_run)


def install_official_unsloth_stack(args: argparse.Namespace) -> None:
    prefix = install_prefix(args.install_scope)
    if args.unsloth_source == "git":
        unsloth_packages = [
            "unsloth_zoo[base] @ git+https://github.com/unslothai/unsloth-zoo",
            "unsloth[base] @ git+https://github.com/unslothai/unsloth",
        ]
        run(prefix + unsloth_packages, args.dry_run)
    else:
        run(prefix + ["unsloth", "--torch-backend=auto"], args.dry_run)

    extra_packages = []
    if args.trl_version:
        extra_packages.append(f"trl=={args.trl_version}")
    else:
        extra_packages.append("trl")
    if args.peft_version:
        extra_packages.append(f"peft=={args.peft_version}")
    else:
        extra_packages.append("peft")
    if args.accelerate_version:
        extra_packages.append(f"accelerate=={args.accelerate_version}")
    else:
        extra_packages.append("accelerate")
    if args.datasets_version:
        extra_packages.append(f"datasets=={args.datasets_version}")
    else:
        extra_packages.append("datasets")

    if args.transformers_version:
        extra_packages.insert(0, f"transformers=={args.transformers_version}")
    if args.bitsandbytes_version:
        extra_packages.append(f"bitsandbytes=={args.bitsandbytes_version}")
    if args.xformers_version:
        extra_packages.append(f"xformers=={args.xformers_version}")
    extra_packages += ["gradio", "plotly", "psutil"]

    run(prefix + extra_packages, args.dry_run)


def install_manual_stack(args: argparse.Namespace) -> None:
    prefix = install_prefix(args.install_scope)

    run(prefix + ["networkx<3.4"], args.dry_run)
    run(
        prefix
        + [
            f"torch=={args.torch_version}",
            args.triton_spec,
            "torchvision",
            f"bitsandbytes=={args.bitsandbytes_version}" if args.bitsandbytes_version else "bitsandbytes",
            f"xformers=={args.xformers_version}",
        ],
        args.dry_run,
    )

    if args.unsloth_source == "git":
        unsloth_packages = [
            "unsloth_zoo[base] @ git+https://github.com/unslothai/unsloth-zoo",
            "unsloth[base] @ git+https://github.com/unslothai/unsloth",
        ]
    else:
        unsloth_packages = ["unsloth", "unsloth_zoo"]

    run(prefix + unsloth_packages, args.dry_run)
    run(
        prefix
        + [
            "--upgrade",
            "--no-deps",
            "tokenizers",
            f"trl=={args.trl_version}",
            "unsloth",
            "unsloth_zoo",
        ],
        args.dry_run,
    )

    extra_packages = []
    extra_packages.append(f"peft=={args.peft_version}" if args.peft_version else "peft")
    extra_packages.append(
        f"accelerate=={args.accelerate_version}" if args.accelerate_version else "accelerate"
    )
    extra_packages.append(f"datasets=={args.datasets_version}" if args.datasets_version else "datasets")
    extra_packages += ["gradio", "plotly", "psutil"]
    if args.transformers_version:
        extra_packages.insert(0, f"transformers=={args.transformers_version}")
    else:
        extra_packages.insert(0, "transformers")
    run(prefix + extra_packages, args.dry_run)


def install_base_stack(args: argparse.Namespace) -> None:
    if args.install_profile == "official-unsloth":
        install_official_unsloth_stack(args)
        return
    install_manual_stack(args)


def install_flash_attention(args: argparse.Namespace) -> None:
    if args.flash_attn == "skip":
        print("FlashAttention 2 skipped by configuration.")
        return

    if os.name == "nt" and args.flash_attn == "auto":
        print("FlashAttention 2 skipped on Windows. Use Linux/WSL/Vast for the official install path.")
        return

    if args.flash_attn_reinstall == "fresh":
        run([sys.executable, "-m", "pip", "uninstall", "-y", "flash-attn", "flash_attn"], args.dry_run)
        clear_cache_dir(Path.home() / ".cache" / "pip", args.dry_run)
        clear_cache_dir(Path.home() / ".cache" / "uv", args.dry_run)

    prefix = install_prefix(args.install_scope)
    run(prefix + ["ninja", "packaging", "wheel", "setuptools"], args.dry_run)

    fa2_cmd = prefix + ["--no-build-isolation"]
    if args.fa2_no_cache_dir:
        fa2_cmd.append("--no-cache-dir")
    fa2_cmd.append("flash-attn")
    run(fa2_cmd, args.dry_run)


def verify_stack(dry_run: bool) -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            "import importlib.util, torch; "
            "print('torch:', torch.__version__); "
            "print('cuda:', torch.cuda.is_available()); "
            "print('flash_attn:', importlib.util.find_spec('flash_attn') is not None); "
            "print('xformers:', importlib.util.find_spec('xformers') is not None); "
            "print('unsloth:', importlib.util.find_spec('unsloth') is not None)"
        ),
    ]
    run(cmd, dry_run)


def configure_persistent_dirs(args: argparse.Namespace) -> None:
    if not args.persist_root:
        return

    persist_root = Path(args.persist_root)
    hf_home = persist_root / "hf_cache"
    outputs = persist_root / "outputs"
    for directory in (persist_root, hf_home, outputs):
        directory.mkdir(parents=True, exist_ok=True)

    os.environ["PERSIST_ROOT"] = str(persist_root)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["OUTPUT_ROOT"] = str(outputs)

    print(f"PERSIST_ROOT={persist_root}")
    print(f"HF_HOME={hf_home}")
    print(f"OUTPUT_ROOT={outputs}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Install the Unsloth-first training stack used by train_qwen35_cli.py.",
    )
    parser.add_argument("--install-scope", choices=("current", "system"), default="current")
    parser.add_argument("--install-profile", choices=("official-unsloth", "manual-pins"), default="official-unsloth")
    parser.add_argument("--persist-root", default=os.environ.get("PERSIST_ROOT"))
    parser.add_argument("--torch-version", default="2.11.0")
    parser.add_argument("--triton-spec", default="triton>=3.3.0,<3.5.0")
    parser.add_argument("--xformers-version", default="0.0.35")
    parser.add_argument("--trl-version", default="0.29.1")
    parser.add_argument("--transformers-version", default=None)
    parser.add_argument("--peft-version", default="0.18.1")
    parser.add_argument("--accelerate-version", default="1.13.0")
    parser.add_argument("--datasets-version", default="4.8.4")
    parser.add_argument("--bitsandbytes-version", default="0.49.2")
    parser.add_argument("--unsloth-source", choices=("git", "pypi"), default="pypi")
    parser.add_argument("--flash-attn", choices=("auto", "force", "skip"), default="auto")
    parser.add_argument("--flash-attn-reinstall", choices=("fresh", "reuse"), default="fresh")
    parser.add_argument("--fa2-no-cache-dir", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=False)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    configure_persistent_dirs(args)

    print(f"Install scope: {args.install_scope}")
    print(f"Install profile: {args.install_profile}")
    print(f"FlashAttention mode: {args.flash_attn} / reinstall={args.flash_attn_reinstall}")

    ensure_uv(args.dry_run)
    install_base_stack(args)
    install_flash_attention(args)

    if args.verify:
        verify_stack(args.dry_run)


if __name__ == "__main__":
    main()
