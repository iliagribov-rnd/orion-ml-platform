"""Benchmark embedding backends: SentenceTransformer vs ONNX CPU vs ONNX CoreML.

Usage:
    uv run python scripts/run_benchmarks.py
    uv run python scripts/run_benchmarks.py --model-path data/models/BAAI__bge-m3 --runs 20
"""

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlflow

SAMPLE_TEXTS = [
    "Машинное обучение — это подраздел искусственного интеллекта.",
    "The quick brown fox jumps over the lazy dog.",
    "Трансформеры произвели революцию в обработке естественного языка.",
    "ONNX Runtime provides cross-platform inference acceleration.",
    "Векторные базы данных используются для семантического поиска.",
    "FastAPI is a modern web framework for building APIs with Python.",
    "Квантизация моделей снижает размер и ускоряет инференс.",
    "Batch processing improves GPU utilization significantly.",
]

BATCH_SIZES = [1, 8, 32]
WARMUP_RUNS = 2


@dataclass
class BenchResult:
    backend: str
    batch_size: int
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def mean_ms(self) -> float:
        return statistics.mean(self.latencies_ms)

    @property
    def p50_ms(self) -> float:
        return statistics.median(self.latencies_ms)

    @property
    def p95_ms(self) -> float:
        sorted_lat = sorted(self.latencies_ms)
        idx = int(len(sorted_lat) * 0.95)
        return sorted_lat[idx]

    @property
    def throughput(self) -> float:
        return self.batch_size / (self.mean_ms / 1000)


def make_batch(batch_size: int) -> list[str]:
    texts = SAMPLE_TEXTS * (batch_size // len(SAMPLE_TEXTS) + 1)
    return texts[:batch_size]


def bench_backend(name: str, backend: object, batch_size: int, runs: int) -> BenchResult:
    from inference.embeddings import EmbeddingBackend

    assert isinstance(backend, EmbeddingBackend)

    texts = make_batch(batch_size)
    result = BenchResult(backend=name, batch_size=batch_size)

    # Warmup.
    for _ in range(WARMUP_RUNS):
        backend.encode(texts)

    for _ in range(runs):
        t0 = time.perf_counter()
        backend.encode(texts)
        result.latencies_ms.append((time.perf_counter() - t0) * 1000)

    return result


def print_table(results: list[BenchResult]) -> None:
    cols = (
        f"{'backend':<28} {'batch':>6}"
        f" {'mean ms':>10} {'p50 ms':>10} {'p95 ms':>10} {'texts/s':>10}"
    )
    print(f"\n{cols}")
    print("-" * 78)
    for r in results:
        row = (
            f"{r.backend:<28} {r.batch_size:>6}"
            f" {r.mean_ms:>10.1f} {r.p50_ms:>10.1f}"
            f" {r.p95_ms:>10.1f} {r.throughput:>10.1f}"
        )
        print(row)


def save_results(results: list[BenchResult], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    out_file = output_dir / f"bench_{ts}.json"
    data = [
        {
            "backend": r.backend,
            "batch_size": r.batch_size,
            "mean_ms": r.mean_ms,
            "p50_ms": r.p50_ms,
            "p95_ms": r.p95_ms,
            "throughput_texts_per_sec": r.throughput,
        }
        for r in results
    ]
    out_file.write_text(json.dumps(data, indent=2))
    print(f"\nResults saved → {out_file}")


def log_mlflow(results: list[BenchResult]) -> None:
    mlflow.set_experiment("orion-bench")
    with mlflow.start_run(run_name=f"bench_{int(time.time())}"):
        for r in results:
            prefix = f"{r.backend}_batch{r.batch_size}"
            mlflow.log_metrics({
                f"{prefix}_mean_ms": r.mean_ms,
                f"{prefix}_p50_ms": r.p50_ms,
                f"{prefix}_p95_ms": r.p95_ms,
                f"{prefix}_throughput": r.throughput,
            })
    print("Results logged to MLflow.")


def try_add_onnx(
    backends: list[tuple[str, object]],
    name: str,
    model_path: str,
    use_coreml: bool,
) -> None:
    from inference.embeddings import ONNXBackend

    path = Path(model_path)
    if not (path / "model.onnx").exists():
        print(f"  Skipping {name}: {path}/model.onnx not found.")
        return
    try:
        backends.append((name, ONNXBackend(model_path=model_path, use_coreml=use_coreml)))
    except Exception as e:
        print(f"  Skipping {name}: {e}")


def main(
    model_path: str, torch_model_path: str, runs: int, output_dir: Path, skip_coreml: bool
) -> None:
    from inference.embeddings import SentenceTransformerBackend

    backends: list[tuple[str, object]] = []

    print("Loading SentenceTransformer (MPS)...")
    backends.append(("sentence-transformer-mps", SentenceTransformerBackend()))

    print("Loading ONNX backends...")
    try_add_onnx(backends, "onnx-optimum-cpu", model_path, use_coreml=False)
    try_add_onnx(backends, "onnx-torch-cpu", torch_model_path, use_coreml=False)
    if not skip_coreml:
        try_add_onnx(backends, "onnx-optimum-coreml", model_path, use_coreml=True)
        try_add_onnx(backends, "onnx-torch-coreml", torch_model_path, use_coreml=True)

    results: list[BenchResult] = []
    for batch_size in BATCH_SIZES:
        for name, backend in backends:
            print(f"  Benchmarking {name} batch={batch_size}...")
            results.append(bench_backend(name, backend, batch_size, runs))

    print_table(results)
    save_results(results, output_dir)
    log_mlflow(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/models/BAAI__bge-m3")
    parser.add_argument("--torch-model-path", default="data/models/BAAI__bge-m3_torch")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--output", default="data/artifacts")
    parser.add_argument("--skip-coreml", action="store_true")
    args = parser.parse_args()

    main(
        args.model_path,
        args.torch_model_path,
        args.runs,
        Path(args.output),
        args.skip_coreml
    )
