"""Interactive presentation demo for the checkpoint-1400 Verilog model."""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .checkpoint import pull
from .eval_verilogeval import extract_code
from .paths import SPEC2RTL, tool
from .prompts import build_prompt_for_format
from .retrieval import BM25Index, chunk_files, clean_query, join
from .sandbox import run_verilogeval


DEFAULT_BASE_MODEL = "unsloth/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_CHECKPOINT = "runs/sft_cot/checkpoint-1400"

_MODEL = None
_TOKENIZER = None
_MODEL_KEY = None
_LOAD_LOCK = threading.Lock()


def example_ids() -> list[str]:
    if not SPEC2RTL.is_dir():
        return []
    ids = []
    for path in sorted(SPEC2RTL.glob("*_prompt.txt")):
        ids.append(path.name[: -len("_prompt.txt")])
    return ids


def load_example(example_id: str) -> tuple[str, str]:
    if not example_id:
        return "", ""
    prompt = SPEC2RTL / f"{example_id}_prompt.txt"
    test = SPEC2RTL / f"{example_id}_test.sv"
    ref = SPEC2RTL / f"{example_id}_ref.sv"
    spec = prompt.read_text(encoding="utf-8").strip() if prompt.exists() else ""
    available = test.exists() and ref.exists()
    return spec, "VerilogEval testbench available" if available else "No testbench available"


def prepare_checkpoint(
    checkpoint: str,
    project: str,
    entity: str,
) -> str:
    checkpoint_path = Path(checkpoint)
    if (checkpoint_path / "adapter_config.json").is_file():
        return f"Ready: {checkpoint_path}"
    if not project.strip() or not entity.strip():
        return "Set both W&B project and entity before downloading."
    try:
        target = pull(
            run_name="train-sft-cot",
            step=1400,
            dest=str(checkpoint_path.parent),
            project=project.strip(),
            entity=entity.strip(),
            verify=True,
        )
        return f"Downloaded and verified: {target}"
    except BaseException as exc:
        return f"Checkpoint download failed: {type(exc).__name__}: {exc}"


def _device_and_dtype():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


def adapter_base_model(adapter_dir: str) -> str:
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        base = cfg.get("base_model_name_or_path")
        if base:
            return str(base)
    return DEFAULT_BASE_MODEL


def load_model(checkpoint: str, base_model: str) -> str:
    global _MODEL, _TOKENIZER, _MODEL_KEY

    checkpoint_path = Path(checkpoint)
    adapter = checkpoint_path if (checkpoint_path / "adapter_config.json").is_file() else None
    merged = checkpoint_path if not adapter and checkpoint_path.is_dir() else None

    if adapter is None and merged is None:
        return f"Model path not found: {checkpoint_path}"

    resolved_base = base_model.strip() or (
        adapter_base_model(str(adapter)) if adapter is not None else str(merged)
    )
    key = (str(resolved_base), str(adapter or merged))
    if _MODEL_KEY == key:
        return f"Model already loaded: {_MODEL_KEY[1]}"

    with _LOAD_LOCK:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            started = time.time()
            device, dtype = _device_and_dtype()
            tokenizer = AutoTokenizer.from_pretrained(resolved_base)

            model = AutoModelForCausalLM.from_pretrained(
                resolved_base,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            )

            if adapter is not None:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(adapter))

            model.to(device)
            model.eval()

            _MODEL = model
            _TOKENIZER = tokenizer
            _MODEL_KEY = key
            elapsed = time.time() - started
            return (
                f"Loaded in {elapsed:.1f}s on {device.type} "
                f"({'LoRA adapter' if adapter else 'merged model'})."
            )
        except BaseException as exc:
            return f"Model load failed: {type(exc).__name__}: {exc}"


def retrieved_context(spec: str, k: int) -> tuple[str, list[dict]]:
    chunks = chunk_files()
    if not chunks:
        return "Knowledge base is missing.", []
    index = BM25Index(chunks)
    hits = index.search(clean_query(spec), k=k)
    return join(hits), hits


def code_panel_text(completion: str) -> str:
    code = extract_code(completion)
    return code or "Waiting for an extractable <answer> Verilog block..."


def syntax_check(code: str) -> str:
    if not code:
        return "No extractable Verilog module."
    try:
        iverilog = tool("iverilog")
        with tempfile.TemporaryDirectory(prefix="vrag-demo-") as td:
            cand = Path(td) / "cand.sv"
            out = Path(td) / "cand.out"
            cand.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [iverilog, "-g2012", "-tnull", "-o", str(out), str(cand)],
                capture_output=True,
                text=True,
                timeout=20,
            )
        if proc.returncode == 0:
            return "PASS: syntax check"
        return "COMPILE_ERROR:\n" + (proc.stderr or proc.stdout).strip()
    except BaseException as exc:
        return f"SIM_ERROR: {type(exc).__name__}: {exc}"


def generate(
    spec: str,
    example_id: str,
    use_rag: bool,
    k: int,
    max_tokens: int,
    temperature: float,
) -> tuple[str, str, str, str, str]:
    if not spec.strip():
        yield "", "", "Enter a specification.", "", "No model run."
        return
    if _MODEL is None or _TOKENIZER is None:
        yield "", "", "Load the model first.", "", "No model run."
        return

    yield (
        "Preparing the prompt and retrieved evidence...",
        "",
        "",
        "Waiting for model generation...",
        "Starting generation...",
    )

    context = ""
    hits = []
    if use_rag:
        context, hits = retrieved_context(spec, k)

    context_label = ""
    if hits:
        context_label = "\n\n".join(
            f"[{i + 1}] {h.get('title') or h.get('id')}\n"
            f"Source: {h.get('source_url') or h.get('source', 'unknown')}\n"
            f"{h['text']}"
            for i, h in enumerate(hits)
        )
    elif use_rag:
        context_label = context

    messages = build_prompt_for_format(
        spec,
        "cot",
        context=context if use_rag else None,
    )
    text = _TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = _TOKENIZER(text, return_tensors="pt")
    device = next(_MODEL.parameters()).device
    inputs = inputs.to(device)

    started = time.time()
    do_sample = temperature > 0
    generation_kwargs = {
        **inputs,
        "max_new_tokens": int(max_tokens),
        "do_sample": do_sample,
        "top_p": 0.95 if do_sample else 1.0,
        "pad_token_id": _TOKENIZER.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = max(float(temperature), 1e-5)

    try:
        from transformers import TextIteratorStreamer
        import torch

        streamer = TextIteratorStreamer(
            _TOKENIZER,
            skip_prompt=True,
            skip_special_tokens=False,
        )
        generation_kwargs["streamer"] = streamer

        def _run_generation():
            with _LOAD_LOCK:
                with torch.no_grad():
                    _MODEL.generate(**generation_kwargs)

        thread = threading.Thread(target=_run_generation, daemon=True)
        thread.start()

        completion_parts = []
        yield (
            context_label or "No retrieved context.",
            "",
            "",
            "Generating...",
            "Streaming model output...",
        )
        for part in streamer:
            completion_parts.append(part)
            completion = "".join(completion_parts)
            yield (
                context_label or "No retrieved context.",
                completion,
                code_panel_text(completion),
                "Generating...",
                f"Streaming model output | {len(completion)} characters",
            )
        thread.join()
        completion = "".join(completion_parts)
    except BaseException as exc:
        yield (
            context_label or "No retrieved context.",
            "",
            "",
            f"STREAM_ERROR: {type(exc).__name__}: {exc}",
            "Generation stopped by an error.",
        )
        return

    elapsed = time.time() - started

    code = extract_code(completion)
    code_text = code or "No extractable Verilog module in the completion."
    validation = syntax_check(code)

    if example_id:
        test = SPEC2RTL / f"{example_id}_test.sv"
        ref = SPEC2RTL / f"{example_id}_ref.sv"
        if code and test.exists() and ref.exists():
            try:
                result = run_verilogeval(
                    {
                        "test.sv": test.read_text(encoding="utf-8"),
                        "ref.sv": ref.read_text(encoding="utf-8"),
                        "cand.sv": code,
                    },
                    timeout=20,
                )
                validation = f"{result.status.upper()}\n{result.log.strip()}"
            except BaseException as exc:
                validation = f"SIM_ERROR: {type(exc).__name__}: {exc}"

    status = (
        f"Generated in {elapsed:.1f}s | "
        f"{len(completion)} completion characters | "
        f"prompt format: CoT | RAG: {'on' if use_rag else 'off'}"
    )
    yield context_label or "No retrieved context.", completion, code_text, validation, status


def main(
    host: str = "127.0.0.1",
    port: int = 7860,
    checkpoint: str = DEFAULT_CHECKPOINT,
    model: str = DEFAULT_BASE_MODEL,
    project: str = "COMP4901B-project",
    entity: str = "lyeaon-team",
) -> int:
    try:
        import gradio as gr
    except ImportError:
        raise SystemExit("Gradio is required. Install demo dependencies: pip install 'gradio>=5,<7'")

    ids = example_ids()

    with gr.Blocks(title="Retrieval Meets Fine-Tuning Demo") as app:
        gr.Markdown(
            "# Verilog Retrieval + Fine-Tuning Demo\n"
            "Load the checkpoint-1400 SFT model, enter or select a specification, "
            "and optionally retrieve evidence from the 101-chunk Verilog knowledge base."
        )

        with gr.Row():
            checkpoint_box = gr.Textbox(label="Checkpoint / adapter path", value=checkpoint)
            base_model_box = gr.Textbox(label="Base model", value=model)
        with gr.Row():
            project_box = gr.Textbox(label="W&B project", value=project)
            entity_box = gr.Textbox(label="W&B entity", value=entity)
        with gr.Row():
            prepare_button = gr.Button("1. Download checkpoint-1400")
            load_button = gr.Button("2. Load model")
        setup_status = gr.Textbox(label="Setup status", interactive=False)
        prepare_button.click(
            prepare_checkpoint,
            inputs=[checkpoint_box, project_box, entity_box],
            outputs=setup_status,
            show_progress="hidden",
        )
        load_button.click(
            load_model,
            inputs=[checkpoint_box, base_model_box],
            outputs=setup_status,
            show_progress="hidden",
        )

        with gr.Row():
            example = gr.Dropdown(
                choices=ids,
                value=ids[0] if ids else None,
                label="VerilogEval example",
                allow_custom_value=True,
            )
            use_rag = gr.Checkbox(value=True, label="Use BM25 RAG")
            k = gr.Slider(1, 5, value=3, step=1, label="Retrieved chunks")

        spec = gr.Textbox(
            label="Verilog specification",
            lines=10,
            value=(
                load_example(ids[0])[0]
                if ids
                else "Implement a 2-input AND gate named and2."
            ),
        )
        test_status = gr.Markdown(
            load_example(ids[0])[1] if ids else "Custom specification: syntax check only"
        )
        example.change(
            load_example,
            inputs=example,
            outputs=[spec, test_status],
        )

        with gr.Row():
            max_tokens = gr.Slider(256, 12288, value=4096, step=256, label="Max new tokens")
            temperature = gr.Slider(0.0, 1.2, value=0.0, step=0.1, label="Temperature")

        generate_button = gr.Button("Generate and validate")
        status = gr.Markdown()

        with gr.Accordion("Retrieved evidence", open=False):
            retrieved = gr.Textbox(lines=12, interactive=False)
        full_output = gr.Textbox(
            label="Full streamed model output (reasoning + answer)",
            lines=16,
            max_lines=40,
            interactive=False,
        )
        code = gr.Textbox(
            label="Generated Verilog",
            lines=18,
            max_lines=30,
            interactive=False,
        )
        validation = gr.Textbox(label="Compilation / simulation result", lines=8)

        generate_button.click(
            generate,
            inputs=[spec, example, use_rag, k, max_tokens, temperature],
            outputs=[retrieved, full_output, code, validation, status],
            show_progress="hidden",
        )

    app.launch(
        server_name=host,
        server_port=port,
        share=False,
        inbrowser=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
