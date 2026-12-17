from __future__ import annotations

import argparse
import gc
from pathlib import Path
import shutil
import time
from typing import Any

import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *a, **kw: fn  # type: ignore[attr-defined]

from peft import PeftModel
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from benchmarks.path_c_train_compact_v2 import build_compact_real_examples, render_compact_prompt
from benchmarks.path_c_train_prod import build_real_trajectory_examples, render_engine_prompt
from pineapple.backend import build_computer_use_tool, build_system_prompt


def build_qwen38_mixed_nvfp4_fp8_cfg() -> dict[str, Any]:
    """Exact modelopt 0.49.0 list-schema config matching NVIDIA's Qwen3.8-27B nvfp4_w4a4_mlp_fp8_attn_max.yaml."""
    nvfp4 = {
        "num_bits": (2, 1),
        "effective_bits": 4.5,
        "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
    }
    fp8 = {"num_bits": (4, 3), "axis": None}
    return {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*language_model.layers.*.mlp.*.weight_quantizer", "cfg": nvfp4},
            {"quantizer_name": "*language_model.layers.*.mlp.*.input_quantizer", "cfg": nvfp4},
            {"quantizer_name": "*language_model.layers.*.self_attn.*_proj.weight_quantizer", "cfg": fp8},
            {"quantizer_name": "*language_model.layers.*.self_attn.*_proj.input_quantizer", "cfg": fp8},
            {"quantizer_name": "*language_model.layers.*.linear_attn.*_proj*.weight_quantizer", "cfg": fp8},
            {"quantizer_name": "*language_model.layers.*.linear_attn.*_proj*.input_quantizer", "cfg": fp8},
            {"quantizer_name": "*lm_head.weight_quantizer", "cfg": nvfp4},
            {"quantizer_name": "*lm_head.input_quantizer", "cfg": nvfp4},
            {"quantizer_name": "*linear_attn.in_proj_a*", "enable": False},
            {"quantizer_name": "*linear_attn.in_proj_b*", "enable": False},
            {"quantizer_name": "*linear_attn.conv1d*", "enable": False},
            {"quantizer_name": "*visual*", "enable": False},
        ],
        "algorithm": "max",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--trajs-dir", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--calib-samples", type=int, default=96)
    parser.add_argument("--compact-calib", action="store_true")
    args = parser.parse_args()

    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.base_model)
    print(f"LOADING base={args.base_model} + adapter={args.adapter_dir}", flush=True)
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.eval()
    del peft_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"MERGED_IN_MEMORY s={time.perf_counter()-t0:.1f} gb={torch.cuda.memory_allocated()/(1024**3):.2f}", flush=True)

    if args.compact_calib:
        sys_prompt = build_system_prompt("compact", "browser", pframe_mode="multiregion")
        real_examples, _ = build_compact_real_examples(args.trajs_dir, sys_prompt, max_window_steps=4)
        tools = None
    else:
        sys_prompt = build_system_prompt("tool", "browser", pframe_mode="multiregion")
        tools = [build_computer_use_tool("browser")]
        real_examples, _ = build_real_trajectory_examples(args.trajs_dir, sys_prompt, max_window_steps=4)
    calib_items = real_examples[: args.calib_samples]
    print(f"CALIB_READY multimodal_samples={len(calib_items)} compact={args.compact_calib}", flush=True)

    device = next(merged.parameters()).device

    @torch.inference_mode()
    def calib_forward_loop(model: Any) -> None:
        t_c = time.perf_counter()
        ran = 0
        for i, item in enumerate(calib_items):
            if args.compact_calib:
                p_str = render_compact_prompt(processor, item["messages"], use_thinking=item["use_thinking"])
            else:
                p_str = render_engine_prompt(processor, item["messages"], tools, use_xml_jump=item["use_xml_jump"])
            proc = processor(text=[p_str], images=item["images"], return_tensors="pt")
            if int(proc["input_ids"].shape[1]) > 4096:
                continue
            proc = {k: v.to(device) for k, v in proc.items()}
            model(**proc, use_cache=False)
            ran += 1
            if ran % 24 == 0:
                print(f"CALIB_PROGRESS {ran}/{len(calib_items)} ({time.perf_counter()-t_c:.1f}s)", flush=True)
        print(f"CALIB_FINISHED ran={ran} ({time.perf_counter()-t_c:.1f}s)", flush=True)

    quant_cfg = build_qwen38_mixed_nvfp4_fp8_cfg()
    t_q = time.perf_counter()
    mtq.quantize(merged, quant_cfg, forward_loop=calib_forward_loop)
    print(f"QUANTIZED_OK s={time.perf_counter()-t_q:.1f}", flush=True)

    if args.export_dir.exists():
        shutil.rmtree(args.export_dir)
    args.export_dir.mkdir(parents=True, exist_ok=True)
    t_e = time.perf_counter()
    with torch.inference_mode():
        export_hf_checkpoint(merged, export_dir=args.export_dir)
    processor.save_pretrained(args.export_dir)
    # Copy chat_template.jinja if present in base cache so vLLM uses identical Qwen3.8 template
    for cand in Path("/root/.cache/huggingface/hub").glob("models--Qwen--Qwen3.8-27B/snapshots/*/chat_template.jinja"):
        shutil.copy2(cand, args.export_dir / "chat_template.jinja")
        break
    print(f"EXPORTED_OK dir={args.export_dir} export_s={time.perf_counter()-t_e:.1f} total_s={time.perf_counter()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
