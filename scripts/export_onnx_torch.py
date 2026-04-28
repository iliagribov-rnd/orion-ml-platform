"""Export bge-m3 to ONNX manually via torch.onnx.export.

Compared to the optimum-based export this approach gives full control:
- explicit dynamic axes per input tensor
- choice of opset version
- ability to inspect/modify the graph before saving

Usage:
    uv run python scripts/export_onnx_torch.py
    uv run python scripts/export_onnx_torch.py --model BAAI/bge-m3 --output data/models --opset 17
    uv run python scripts/export_onnx_torch.py --quantize  # also produce int8 version
"""

import argparse
from pathlib import Path

import torch


def quantize(onnx_file: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_file = onnx_file.with_name("model_int8.onnx")
    print(f"Quantizing → {out_file} ...")
    quantize_dynamic(str(onnx_file), str(out_file), weight_type=QuantType.QInt8)
    size_mb = out_file.stat().st_size / 1024 / 1024
    print(f"Done. {out_file} ({size_mb:.1f} MB)")
    return out_file


def export(model_name: str, output_dir: Path, opset: int = 17, do_quantize: bool = False) -> Path:
    from transformers import AutoModel, AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    model_slug = model_name.replace("/", "__")
    save_path = output_dir / f"{model_slug}_torch"
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)  # type: ignore[no-untyped-call]
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    # Dummy input to trace the graph.
    dummy = tokenizer("hello world", return_tensors="pt")
    input_ids = dummy["input_ids"]
    attention_mask = dummy["attention_mask"]
    token_type_ids = dummy.get("token_type_ids", torch.zeros_like(input_ids))

    onnx_file = save_path / "model.onnx"
    print(f"Exporting → {onnx_file} (opset {opset}) ...")

    torch.onnx.export(
        model,
        (input_ids, attention_mask, token_type_ids),
        str(onnx_file),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["last_hidden_state", "pooler_output"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "token_type_ids": {0: "batch_size", 1: "sequence_length"},
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )

    tokenizer.save_pretrained(save_path)

    size_mb = onnx_file.stat().st_size / 1024 / 1024
    print(f"Done. {onnx_file} ({size_mb:.1f} MB)")

    if do_quantize:
        quantize(onnx_file)

    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--output", default="data/models")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--quantize", action="store_true")
    args = parser.parse_args()

    export(args.model, Path(args.output), args.opset, args.quantize)
