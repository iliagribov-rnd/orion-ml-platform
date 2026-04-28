"""Export bge-m3 (or any sentence-transformers model) to ONNX.

Usage:
    uv run python scripts/export_onnx_optimum.py
    uv run python scripts/export_onnx_optimum.py --model BAAI/bge-m3 --output data/models
    uv run python scripts/export_onnx_optimum.py --quantize  # also produce int8 version
"""

import argparse
from pathlib import Path


def quantize(onnx_file: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_file = onnx_file.with_name("model_int8.onnx")
    print(f"Quantizing → {out_file} ...")
    quantize_dynamic(str(onnx_file), str(out_file), weight_type=QuantType.QInt8)
    size_mb = out_file.stat().st_size / 1024 / 1024
    print(f"Done. {out_file} ({size_mb:.1f} MB)")
    return out_file


def export(model_name: str, output_dir: Path, do_quantize: bool = False) -> Path:
    from optimum.onnxruntime import ORTModelForFeatureExtraction
    from transformers import AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    model_slug = model_name.replace("/", "__")
    save_path = output_dir / model_slug

    print(f"Exporting {model_name} → {save_path} ...")
    model = ORTModelForFeatureExtraction.from_pretrained(model_name, export=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)  # type: ignore[no-untyped-call]

    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    onnx_file = save_path / "model.onnx"
    size_mb = onnx_file.stat().st_size / 1024 / 1024
    print(f"Done. {onnx_file} ({size_mb:.1f} MB)")

    if do_quantize:
        quantize(onnx_file)

    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--output", default="data/models")
    parser.add_argument("--quantize", action="store_true")
    args = parser.parse_args()

    export(args.model, Path(args.output), args.quantize)
