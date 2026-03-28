#!/usr/bin/env python
"""Disk-backed web UI for launching and monitoring training runs."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr
import plotly.graph_objects as go

from train_qwen35_cli import DEFAULT_SYSTEM_PROMPT, sanitize_slug


ROOT_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = ROOT_DIR / "train_qwen35_cli.py"
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", ROOT_DIR / "outputs")).resolve()
REFRESH_SECONDS = float(os.environ.get("APP_REFRESH_SECONDS", "5"))


def ensure_output_root(path: str) -> Path:
    output_root = Path(path).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    return output_root


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def run_dir_from_name(output_root: str, run_name: str | None) -> Path | None:
    if not run_name:
        return None
    candidate = ensure_output_root(output_root) / run_name
    return candidate if candidate.exists() else None


def is_pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        import psutil

        return psutil.pid_exists(int(pid))
    except Exception:
        try:
            os.kill(int(pid), 0)
            return True
        except Exception:
            return False


def derived_status(run_state: dict[str, Any]) -> str:
    status = run_state.get("status", "unknown")
    if status in {"running", "starting", "loading_model", "preparing_dataset", "applying_lora"}:
        if not is_pid_alive(run_state.get("pid")):
            return "stale"
    return status


def discover_runs(output_root: str) -> list[Path]:
    root = ensure_output_root(output_root)
    runs = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        if (child / "run_config.json").exists() or (child / "run_state.json").exists():
            runs.append(child)
    runs.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return runs


def active_run_names(output_root: str) -> list[str]:
    active: list[str] = []
    for run_dir in discover_runs(output_root):
        state = read_json(run_dir / "run_state.json")
        if derived_status(state) in {"running", "starting", "loading_model", "preparing_dataset", "applying_lora"}:
            active.append(run_dir.name)
    return active


def latest_checkpoint(run_dir: Path) -> Path | None:
    trainer_dir = run_dir / "trainer"
    if not trainer_dir.exists():
        return None
    checkpoints = [path for path in trainer_dir.iterdir() if path.is_dir() and path.name.startswith("checkpoint-")]
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda path: int(path.name.split("-")[-1]), reverse=True)
    return checkpoints[0]


def read_log_tail(path: Path, max_chars: int = 24000) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="ignore")
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def make_plot(records: list[dict[str, Any]], title: str, y_keys: list[str], yaxis_title: str) -> go.Figure:
    figure = go.Figure()
    if not records:
        figure.update_layout(
            title=title,
            template="plotly_dark",
            paper_bgcolor="#0b1020",
            plot_bgcolor="#0b1020",
            font={"color": "#e8ecf8"},
            height=280,
        )
        return figure

    x_values = [record.get("global_step", index) for index, record in enumerate(records)]
    for key in y_keys:
        y_values = [record.get(key) for record in records]
        if not any(value is not None for value in y_values):
            continue
        figure.add_trace(go.Scatter(x=x_values, y=y_values, mode="lines+markers", name=key))

    figure.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="#0b1020",
        plot_bgcolor="#0b1020",
        font={"color": "#e8ecf8"},
        legend={"orientation": "h"},
        margin={"l": 48, "r": 24, "t": 56, "b": 40},
        height=300,
        xaxis_title="Global step",
        yaxis_title=yaxis_title,
    )
    return figure


def build_summary(run_dir: Path | None) -> str:
    if run_dir is None:
        return "### No run selected\n\nChoose a run or start a new one."

    state = read_json(run_dir / "run_state.json")
    config = read_json(run_dir / "run_config.json")
    checkpoints = sorted(
        [path.name for path in (run_dir / "trainer").glob("checkpoint-*") if path.is_dir()],
        key=lambda name: int(name.split("-")[-1]),
        reverse=True,
    )
    dataset_stats = state.get("dataset_stats") or {}
    last_metrics = state.get("last_metrics") or {}
    lines = [
        f"### {run_dir.name}",
        f"- Status: `{derived_status(state)}`",
        f"- Model: `{state.get('model_name') or config.get('model_name', 'unknown')}`",
        f"- PID: `{state.get('pid', 'n/a')}`",
        f"- Updated: `{state.get('updated_at', 'n/a')}`",
        f"- Backend: `{state.get('resolved_backend', config.get('loader_backend', 'n/a'))}`",
        f"- Template: `{state.get('resolved_chat_template', config.get('resolved_chat_template', 'n/a'))}`",
        f"- Train / Eval rows: `{dataset_stats.get('train_rows', 'n/a')}` / `{dataset_stats.get('eval_rows', 'n/a')}`",
        f"- Avg seq / supervised: `{dataset_stats.get('avg_seq_len', 'n/a')}` / `{dataset_stats.get('avg_supervised_tokens', 'n/a')}`",
        f"- Global step: `{state.get('global_step', 'n/a')}`",
        f"- Last checkpoint: `{state.get('last_checkpoint', 'n/a')}`",
        f"- Available checkpoints: `{', '.join(checkpoints[:6]) if checkpoints else 'none'}`",
    ]
    if last_metrics:
        metric_bits = []
        for key in ("loss", "learning_rate", "eval_loss", "eval_perplexity", "assistant_token_accuracy"):
            if key in last_metrics:
                metric_bits.append(f"{key}={last_metrics[key]}")
        if metric_bits:
            lines.append(f"- Last metrics: `{', '.join(metric_bits)}`")
    if state.get("error"):
        lines.append(f"- Error: `{state['error']}`")
    return "\n".join(lines)


def refresh_dashboard(output_root: str, selected_run: str | None) -> tuple[Any, ...]:
    runs = discover_runs(output_root)
    choices = [run_dir.name for run_dir in runs]
    if selected_run not in choices:
        selected_run = choices[0] if choices else None

    run_dir = run_dir_from_name(output_root, selected_run)
    if run_dir is None:
        empty_plot = make_plot([], "No data yet", [], "")
        return (
            gr.update(choices=choices, value=selected_run),
            build_summary(None),
            "",
            empty_plot,
            empty_plot,
            empty_plot,
        )

    state = read_json(run_dir / "run_state.json")
    console_path = Path(state.get("console_log_path", run_dir / "logs" / "console.log"))
    train_records = read_jsonl(run_dir / "metrics" / "train_metrics.jsonl")
    eval_records = read_jsonl(run_dir / "metrics" / "eval_metrics.jsonl")
    system_records = read_jsonl(run_dir / "metrics" / "system_metrics.jsonl")

    train_plot = make_plot(train_records, "Training Dynamics", ["loss", "learning_rate"], "Train")
    eval_plot = make_plot(
        eval_records,
        "Validation Quality",
        ["eval_loss", "eval_perplexity", "assistant_token_accuracy", "assistant_sequence_exact_match"],
        "Eval",
    )
    system_plot = make_plot(
        system_records,
        "System Throughput",
        ["gpu_memory_allocated_gb", "gpu_memory_reserved_gb", "ram_used_gb"],
        "Memory (GB)",
    )

    return (
        gr.update(choices=choices, value=selected_run),
        build_summary(run_dir),
        read_log_tail(console_path),
        train_plot,
        eval_plot,
        system_plot,
    )


def append_bool_flag(cmd: list[str], flag: str, enabled: bool) -> None:
    cmd.append(f"--{flag}" if enabled else f"--no-{flag}")


def build_launch_command(
    output_root: str,
    model_name: str,
    run_name: str,
    chat_template_mode: str,
    chat_template_name: str,
    chat_template_text: str,
    use_fallback_template: bool,
    dataset1_name: str,
    dataset2_name: str,
    max_seq_len: int,
    batch_size: int,
    grad_accum: int,
    learning_rate: float,
    epochs: float,
    eval_ratio: float,
    eval_steps: int,
    eval_max_samples: int,
    system_prompt: str,
    use_4bit: bool,
    use_rslora: bool,
    use_dora: bool,
    group_by_length: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--model-name",
        model_name,
        "--run-name",
        run_name,
        "--output-root",
        output_root,
        "--chat-template-mode",
        chat_template_mode,
        "--dataset1-name",
        dataset1_name,
        "--dataset2-name",
        dataset2_name,
        "--max-seq-len",
        str(max_seq_len),
        "--batch-size",
        str(batch_size),
        "--grad-accum",
        str(grad_accum),
        "--learning-rate",
        str(learning_rate),
        "--epochs",
        str(epochs),
        "--eval-ratio",
        str(eval_ratio),
        "--eval-steps",
        str(eval_steps),
        "--eval-max-samples",
        str(eval_max_samples),
    ]
    append_bool_flag(cmd, "use-4bit", use_4bit)
    append_bool_flag(cmd, "use-rslora", use_rslora)
    append_bool_flag(cmd, "use-dora", use_dora)
    append_bool_flag(cmd, "group-by-length", group_by_length)

    if chat_template_name.strip():
        cmd += ["--chat-template-name", chat_template_name.strip()]
    if chat_template_text.strip():
        cmd += ["--chat-template-text", chat_template_text]
    if use_fallback_template:
        cmd.append("--use-fallback-template")
    if system_prompt.strip():
        cmd += ["--system-prompt", system_prompt]
    else:
        cmd.append("--disable-system-prompt")
    return cmd


def write_launch_placeholder(run_dir: Path, cmd: list[str], pid: int, model_name: str) -> None:
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
    payload = {
        "run_slug": run_dir.name,
        "model_name": model_name,
        "status": "starting",
        "pid": pid,
        "base_dir": str(run_dir),
        "output_dir": str(run_dir / "trainer"),
        "console_log_path": str(run_dir / "logs" / "console.log"),
        "run_config_path": str(run_dir / "run_config.json"),
        "train_metrics_path": str(run_dir / "metrics" / "train_metrics.jsonl"),
        "eval_metrics_path": str(run_dir / "metrics" / "eval_metrics.jsonl"),
        "system_metrics_path": str(run_dir / "metrics" / "system_metrics.jsonl"),
        "events_path": str(run_dir / "metrics" / "events.jsonl"),
        "started_at": datetime.utcnow().isoformat(),
        "updated_at": datetime.utcnow().isoformat(),
        "command": cmd,
    }
    (run_dir / "run_state.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def start_run(
    output_root: str,
    model_name: str,
    run_name: str,
    chat_template_mode: str,
    chat_template_name: str,
    chat_template_text: str,
    use_fallback_template: bool,
    dataset1_name: str,
    dataset2_name: str,
    max_seq_len: int,
    batch_size: int,
    grad_accum: int,
    learning_rate: float,
    epochs: float,
    eval_ratio: float,
    eval_steps: int,
    eval_max_samples: int,
    system_prompt: str,
    use_4bit: bool,
    use_rslora: bool,
    use_dora: bool,
    group_by_length: bool,
) -> tuple[Any, ...]:
    output_root = str(ensure_output_root(output_root))
    active = active_run_names(output_root)
    if active:
        raise gr.Error(f"Another run is still active: {active[0]}")

    normalized_run_name = sanitize_slug(run_name.strip() or f"{sanitize_slug(model_name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    run_dir = ensure_output_root(output_root) / normalized_run_name
    if run_dir.exists() and (run_dir / "run_state.json").exists():
        raise gr.Error(f"Run directory already exists: {normalized_run_name}")

    cmd = build_launch_command(
        output_root=output_root,
        model_name=model_name,
        run_name=normalized_run_name,
        chat_template_mode=chat_template_mode,
        chat_template_name=chat_template_name,
        chat_template_text=chat_template_text,
        use_fallback_template=use_fallback_template,
        dataset1_name=dataset1_name,
        dataset2_name=dataset2_name,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        grad_accum=grad_accum,
        learning_rate=learning_rate,
        epochs=epochs,
        eval_ratio=eval_ratio,
        eval_steps=eval_steps,
        eval_max_samples=eval_max_samples,
        system_prompt=system_prompt,
        use_4bit=use_4bit,
        use_rslora=use_rslora,
        use_dora=use_dora,
        group_by_length=group_by_length,
    )

    log_path = run_dir / "logs" / "console.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        process = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            env={**os.environ, "PYTHONUNBUFFERED": "1", "OUTPUT_ROOT": output_root},
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    write_launch_placeholder(run_dir, cmd, process.pid, model_name)
    return refresh_dashboard(output_root, normalized_run_name)


def kill_process_tree(pid: int) -> None:
    try:
        import psutil

        process = psutil.Process(pid)
        children = process.children(recursive=True)
        for child in children:
            child.terminate()
        process.terminate()
    except Exception:
        try:
            os.killpg(pid, signal.SIGTERM)
        except Exception:
            os.kill(pid, signal.SIGTERM)


def stop_run(output_root: str, selected_run: str | None) -> tuple[Any, ...]:
    run_dir = run_dir_from_name(output_root, selected_run)
    if run_dir is None:
        raise gr.Error("No run selected.")

    state_path = run_dir / "run_state.json"
    state = read_json(state_path)
    pid = state.get("pid")
    if not pid or not is_pid_alive(pid):
        raise gr.Error("Selected run is not active.")

    kill_process_tree(int(pid))
    state["status"] = "stopped"
    state["stopped_at"] = datetime.utcnow().isoformat()
    state["updated_at"] = datetime.utcnow().isoformat()
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return refresh_dashboard(output_root, selected_run)


def resume_run(output_root: str, selected_run: str | None) -> tuple[Any, ...]:
    output_root = str(ensure_output_root(output_root))
    active = active_run_names(output_root)
    if active:
        raise gr.Error(f"Another run is still active: {active[0]}")

    run_dir = run_dir_from_name(output_root, selected_run)
    if run_dir is None:
        raise gr.Error("No run selected.")

    checkpoint = latest_checkpoint(run_dir)
    if checkpoint is None:
        raise gr.Error("No checkpoint found for the selected run.")

    state = read_json(run_dir / "run_state.json")
    cmd = list(state.get("command") or [])
    if not cmd:
        raise gr.Error("Original command was not saved; cannot resume automatically.")

    filtered: list[str] = []
    skip_next = False
    for token in cmd:
        if skip_next:
            skip_next = False
            continue
        if token == "--resume-from-checkpoint":
            skip_next = True
            continue
        filtered.append(token)
    filtered[:2] = [sys.executable, str(TRAIN_SCRIPT)]
    filtered += ["--resume-from-checkpoint", str(checkpoint)]

    log_path = run_dir / "logs" / "console.log"
    with log_path.open("a", encoding="utf-8") as handle:
        process = subprocess.Popen(
            filtered,
            cwd=str(ROOT_DIR),
            env={**os.environ, "PYTHONUNBUFFERED": "1", "OUTPUT_ROOT": output_root},
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    state["status"] = "starting"
    state["pid"] = process.pid
    state["updated_at"] = datetime.utcnow().isoformat()
    state["command"] = filtered
    (run_dir / "run_state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return refresh_dashboard(output_root, selected_run)


def build_app() -> gr.Blocks:
    css = """
    :root { --panel:#0f1730; --panel-soft:#121d3d; --ink:#edf2ff; --muted:#97a7cf; --line:#26345f; --accent:#79d8ff; }
    body, .gradio-container { background:
      radial-gradient(circle at top left, rgba(83,169,255,.22), transparent 28%),
      radial-gradient(circle at bottom right, rgba(37,220,151,.18), transparent 24%),
      #070b16 !important;
      color: var(--ink);
    }
    .shell { max-width: 1320px; margin: 0 auto; }
    .panel { background: linear-gradient(180deg, rgba(15,23,48,.92), rgba(8,12,24,.98)); border: 1px solid var(--line); border-radius: 20px; }
    .hero { padding: 28px 30px 20px; }
    .hero h1 { margin: 0; font-size: 34px; letter-spacing: -0.04em; }
    .hero p { margin: 10px 0 0; max-width: 760px; color: var(--muted); }
    .mono { font-family: "IBM Plex Mono", "Fira Code", monospace; }
    """

    with gr.Blocks(css=css, title="MOE Training Console", theme=gr.themes.Base()) as demo:
        gr.HTML(
            """
            <div class="shell panel hero">
              <h1>MOE Training Console</h1>
              <p>Vast.ai-first training surface with persistent runs, assistant-only SFT metrics, live logs, and disk-backed charts that survive browser refreshes.</p>
            </div>
            """
        )

        with gr.Row():
            output_root = gr.Textbox(label="Output Root", value=str(DEFAULT_OUTPUT_ROOT), scale=3)
            selected_run = gr.Dropdown(label="Run", choices=[], value=None, scale=2)
            refresh_btn = gr.Button("Refresh", variant="secondary", scale=1)

        with gr.Row():
            with gr.Column(scale=5):
                with gr.Group(elem_classes=["panel"]):
                    gr.Markdown("### Launch")
                    model_name = gr.Textbox(label="Model Name", value="Qwen/Qwen3.5-4B")
                    run_name = gr.Textbox(label="Run Name", value="")
                    with gr.Row():
                        chat_template_mode = gr.Dropdown(
                            label="Chat Template Mode",
                            choices=["auto", "tokenizer", "unsloth", "inline"],
                            value="auto",
                        )
                        chat_template_name = gr.Textbox(label="Unsloth Template Alias", value="")
                    chat_template_text = gr.Textbox(label="Inline Template", lines=4, value="")
                    system_prompt = gr.Textbox(label="System Prompt", lines=4, value=DEFAULT_SYSTEM_PROMPT)
                    with gr.Row():
                        dataset1_name = gr.Textbox(label="Dataset 1", value="nohurry/Opus-4.6-Reasoning-3000x-filtered")
                        dataset2_name = gr.Textbox(label="Dataset 2", value="Roman1111111/gemini-3-pro-10000x-hard-high-reasoning")
                    with gr.Row():
                        max_seq_len = gr.Number(label="Max Seq Len", value=3072, precision=0)
                        batch_size = gr.Number(label="Batch Size", value=1, precision=0)
                        grad_accum = gr.Number(label="Grad Accum", value=16, precision=0)
                        epochs = gr.Number(label="Epochs", value=2.0)
                        learning_rate = gr.Number(label="LR", value=1e-4)
                    with gr.Row():
                        eval_ratio = gr.Number(label="Eval Ratio", value=0.02)
                        eval_steps = gr.Number(label="Eval Steps", value=100, precision=0)
                        eval_max_samples = gr.Number(label="Eval Max Samples", value=256, precision=0)
                    with gr.Row():
                        use_4bit = gr.Checkbox(label="Use 4-bit", value=True)
                        use_rslora = gr.Checkbox(label="Use RSLoRA", value=True)
                        use_dora = gr.Checkbox(label="Use DoRA", value=True)
                        group_by_length = gr.Checkbox(label="Group By Length", value=True)
                        use_fallback_template = gr.Checkbox(label="Allow Fallback Template", value=False)
                    with gr.Row():
                        start_btn = gr.Button("Start Run", variant="primary")
                        resume_btn = gr.Button("Resume Selected", variant="secondary")
                        stop_btn = gr.Button("Stop Selected", variant="stop")

            with gr.Column(scale=4):
                with gr.Group(elem_classes=["panel"]):
                    summary = gr.Markdown("### No run selected")
                    logs = gr.Textbox(label="Console Log", lines=22, max_lines=30, interactive=False, elem_classes=["mono"])

        with gr.Row():
            train_plot = gr.Plot(label="Training")
            eval_plot = gr.Plot(label="Validation")
        system_plot = gr.Plot(label="System")

        refresh_outputs = [selected_run, summary, logs, train_plot, eval_plot, system_plot]

        refresh_btn.click(refresh_dashboard, inputs=[output_root, selected_run], outputs=refresh_outputs)
        start_btn.click(
            start_run,
            inputs=[
                output_root,
                model_name,
                run_name,
                chat_template_mode,
                chat_template_name,
                chat_template_text,
                use_fallback_template,
                dataset1_name,
                dataset2_name,
                max_seq_len,
                batch_size,
                grad_accum,
                learning_rate,
                epochs,
                eval_ratio,
                eval_steps,
                eval_max_samples,
                system_prompt,
                use_4bit,
                use_rslora,
                use_dora,
                group_by_length,
            ],
            outputs=refresh_outputs,
        )
        stop_btn.click(stop_run, inputs=[output_root, selected_run], outputs=refresh_outputs)
        resume_btn.click(resume_run, inputs=[output_root, selected_run], outputs=refresh_outputs)

        demo.load(refresh_dashboard, inputs=[output_root, selected_run], outputs=refresh_outputs)
        timer = gr.Timer(value=REFRESH_SECONDS)
        timer.tick(refresh_dashboard, inputs=[output_root, selected_run], outputs=refresh_outputs)

    return demo


def main() -> None:
    app = build_app()
    host = os.environ.get("APP_HOST", "0.0.0.0")
    port = int(os.environ.get("APP_PORT", "7860"))
    app.launch(server_name=host, server_port=port, show_error=True)


if __name__ == "__main__":
    main()
