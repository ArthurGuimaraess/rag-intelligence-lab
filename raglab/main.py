from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from raglab.core import get_settings
from raglab.generation import SearchMode

app = typer.Typer(
    name="raglab",
    help="RAG Intelligence Lab - Retrieval-Augmented Generation Experimentation Laboratory",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


def version_callback(value: bool) -> None:
    if value:
        from raglab import __version__

        console.print(f"raglab version {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-v",
            callback=version_callback,
            is_eager=True,
            help="Show version and exit",
        ),
    ] = False,
) -> None:
    pass


@app.command()
def ingest(
    path: Annotated[Path, typer.Argument(help="Path to directory containing documents")],
    recursive: Annotated[
        bool, typer.Option("--recursive", "-r", help="Recursively ingest subdirectories")
    ] = True,
    force: Annotated[
        bool, typer.Option("--force", "-f", help="Force re-ingestion of unchanged files")
    ] = False,
) -> None:
    from raglab import RAGPipeline

    pipeline = RAGPipeline()
    pipeline.initialize()

    results = pipeline.ingest(path, force=force)
    if isinstance(results, list):
        doc_count = sum(1 for r in results if not r.skipped)
        total_chunks = sum(len(r.chunks) for r in results if not r.skipped)
        skipped = sum(1 for r in results if r.skipped)
    else:
        doc_count = 0 if results.skipped else 1
        total_chunks = len(results.chunks) if not results.skipped else 0
        skipped = 1 if results.skipped else 0

    pipeline.index_documents(results if isinstance(results, list) else [results])
    pipeline.close()

    table = Table(title="Ingestion Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Documents", str(doc_count))
    table.add_row("Chunks", str(total_chunks))
    table.add_row("Skipped", str(skipped))
    console.print(table)


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search query")],
    method: Annotated[
        str,
        typer.Option("--method", "-m", help="Retrieval method: lexical, semantic, hybrid"),
    ] = "hybrid",
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Number of results to return")] = 10,
) -> None:
    from raglab import RAGPipeline
    from raglab.generation import SearchMode

    pipeline = RAGPipeline()
    pipeline.initialize()

    mode_map = {
        "semantic": SearchMode.SEMANTIC,
        "lexical": SearchMode.LEXICAL,
        "hybrid": SearchMode.HYBRID,
    }
    mode = mode_map.get(method.lower(), SearchMode.HYBRID)

    results = pipeline.retrieve(query, top_k=top_k, mode=mode)

    table = Table(title=f"Search Results ({method})")
    table.add_column("Rank", style="cyan")
    table.add_column("Chunk ID", style="green")
    table.add_column("Score", style="yellow")
    table.add_column("Text", style="white")

    for r in results:
        text_preview = r.text[:100] + "..." if len(r.text) > 100 else r.text
        table.add_row(str(r.rank), r.chunk_id[:16], f"{r.score:.4f}", text_preview)

    console.print(table)
    pipeline.close()


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question to answer")],
    method: Annotated[
        str,
        typer.Option("--method", "-m", help="Retrieval method: lexical, semantic, hybrid"),
    ] = "hybrid",
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Number of chunks to retrieve")] = 10,
    show_citations: Annotated[
        bool, typer.Option("--citations/--no-citations", help="Show citations in answer")
    ] = True,
) -> None:
    from raglab import RAGPipeline
    from raglab.generation import SearchMode

    pipeline = RAGPipeline()
    pipeline.initialize()

    mode_map = {
        "semantic": SearchMode.SEMANTIC,
        "lexical": SearchMode.LEXICAL,
        "hybrid": SearchMode.HYBRID,
    }
    mode = mode_map.get(method.lower(), SearchMode.HYBRID)

    result = pipeline.query(question, top_k=top_k, mode=mode)

    table = Table(title="Answer")
    table.add_column("Detail", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Question", question)
    table.add_row("Method", result["method"])
    table.add_row("Answer", result["answer"])

    if show_citations and result["retrieved_chunks"]:
        table.add_row("Sources", f"{len(result['retrieved_chunks'])} chunks retrieved")
        for chunk in result["retrieved_chunks"][:3]:
            table.add_row(f"  Chunk {chunk['rank']}", chunk["chunk_id"][:16])
    else:
        table.add_row("Citations", "--disabled--" if not show_citations else "none")

    console.print(table)
    pipeline.close()


@app.command()
def benchmark(
    suite: Annotated[
        str,
        typer.Option(
            "--suite", "-s", help="Benchmark suite: retrieval, generation, performance, all"
        ),
    ] = "all",
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Output file for results")
    ] = None,
) -> None:
    from raglab import RAGPipeline
    from raglab.core import AdversarialType, EvaluationSample
    from raglab.evaluation import EVALUATION_CORPUS, run_benchmark_suite

    pipeline = RAGPipeline()
    pipeline.initialize()

    # Create eval samples from corpus
    eval_samples: list[EvaluationSample] = [
        EvaluationSample(
            question=s["question"],
            answerable=s.get("answerable", True),
            relevant_chunk_ids=tuple(s.get("relevant_chunk_ids", [])),
            adversarial_type=AdversarialType(s["adversarial_type"])
            if s.get("adversarial_type")
            else None,
            expected_answer=s.get("expected_answer"),
        )
        for s in EVALUATION_CORPUS
    ]

    if suite in {"all", "retrieval"}:
        methods = [SearchMode.SEMANTIC, SearchMode.LEXICAL, SearchMode.HYBRID]
    elif suite == "generation":
        methods = [SearchMode.HYBRID]
    elif suite == "performance":
        methods = [SearchMode.SEMANTIC]
    else:
        methods = [SearchMode.HYBRID]

    console.print(f"[bold blue]Running benchmark suite:[/bold blue] {suite}")
    console.print(f"[bold blue]Methods:[/bold blue] {', '.join(m.value for m in methods)}")
    console.print(f"[bold blue]Queries:[/bold blue] {len(eval_samples)}")

    suites_dict = run_benchmark_suite(pipeline, eval_samples, methods=methods)

    summary_table = Table(title="Benchmark Summary")
    summary_table.add_column("Method", style="cyan")
    summary_table.add_column("Recall@K", style="green")
    summary_table.add_column("Precision@K", style="yellow")
    summary_table.add_column("MRR", style="white")
    summary_table.add_column("nDCG", style="magenta")
    summary_table.add_column("Latency (ms)", style="white")

    for name, suite_obj in suites_dict.items():
        summary_table.add_row(
            name,
            f"{suite_obj.avg_metrics.recall_at_k:.4f}",
            f"{suite_obj.avg_metrics.precision_at_k:.4f}",
            f"{suite_obj.avg_metrics.mrr:.4f}",
            f"{suite_obj.avg_metrics.ndcg:.4f}",
            f"{suite_obj.avg_metrics.avg_latency_ms:.2f}",
        )

    console.print(summary_table)

    if output is not None:
        from raglab.evaluation.benchmark import save_benchmark_suites

        save_benchmark_suites(suites_dict, output)
        console.print(f"Benchmark results saved to: {output}")

    pipeline.close()


@app.command()
def compare(
    query: Annotated[str, typer.Argument(help="Query to compare retrieval methods")],
    methods: Annotated[
        list[str] | None,
        typer.Option("--method", "-m", help="Methods to compare (can specify multiple)"),
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Number of results per method")] = 10,
) -> None:
    from raglab import RAGPipeline
    from raglab.generation import SearchMode

    if methods is None:
        methods = ["lexical", "semantic", "hybrid"]

    pipeline = RAGPipeline()
    pipeline.initialize()

    mode_map = {
        "semantic": SearchMode.SEMANTIC,
        "lexical": SearchMode.LEXICAL,
        "hybrid": SearchMode.HYBRID,
    }

    table = Table(title=f"Comparison for: {query}")
    table.add_column("Method", style="cyan")
    table.add_column("Rank", style="green")
    table.add_column("Chunk ID", style="white")
    table.add_column("Score", style="yellow")
    table.add_column("Text", style="white")

    for method in methods:
        mode = mode_map.get(method.lower(), SearchMode.HYBRID)
        results = pipeline.retrieve(query, top_k=top_k, mode=mode)
        for r in results:
            text_preview = r.text[:80] + "..." if len(r.text) > 80 else r.text
            table.add_row(method, str(r.rank), r.chunk_id[:16], f"{r.score:.4f}", text_preview)

    console.print(table)
    pipeline.close()


@app.command()
def inspect(
    target: Annotated[str, typer.Argument(help="What to inspect: chunks, index, stats")],
    limit: Annotated[int, typer.Option("--limit", "-l", help="Limit number of items to show")] = 20,
) -> None:
    console.print(f"[bold blue]Inspecting:[/bold blue] {target}")
    console.print("[yellow]Not yet implemented - Phase 5[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def config() -> None:
    settings = get_settings()
    table = Table(title="RAGLab Configuration")
    table.add_column("Section", style="cyan")
    table.add_column("Key", style="green")
    table.add_column("Value", style="white")

    def add_config(prefix: str, obj: object) -> None:
        for key, value in obj.__dict__.items():
            if not key.startswith("_"):
                if hasattr(value, "__dict__"):
                    add_config(f"{prefix}.{key}", value)
                else:
                    table.add_row(prefix, key, str(value))

    add_config("ingestion", settings.ingestion)
    add_config("index", settings.index)
    add_config("retrieval", settings.retrieval)
    add_config("generation", settings.generation)
    add_config("evaluation", settings.evaluation)
    add_config("storage", settings.storage)

    console.print(table)


@app.command()
def doctor() -> None:
    console.print("[bold blue]RAGLab Health Check[/bold blue]")
    console.print()

    checks = [
        (
            "Python version",
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        ),
        ("Platform", sys.platform),
    ]

    try:
        import sentence_transformers

        checks.append(("sentence-transformers", sentence_transformers.__version__))
    except ImportError:
        checks.append(("sentence-transformers", "[red]NOT INSTALLED[/red]"))

    try:
        import faiss

        checks.append(("faiss-cpu", faiss.__version__))
    except ImportError:
        checks.append(("faiss-cpu", "[red]NOT INSTALLED[/red]"))

    try:
        import rank_bm25

        checks.append(("rank-bm25", getattr(rank_bm25, "__version__", "unknown")))
    except ImportError:
        checks.append(("rank-bm25", "[red]NOT INSTALLED[/red]"))

    try:
        import pydantic

        checks.append(("pydantic", pydantic.VERSION))
    except ImportError:
        checks.append(("pydantic", "[red]NOT INSTALLED[/red]"))

    table = Table(title="Environment Check")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="white")
    for name, status in checks:
        table.add_row(name, str(status))
    console.print(table)

    settings = get_settings()
    paths = [
        ("Database", settings.database_path),
        ("Vector Index", settings.vector_index_path),
        ("Lexical Index", settings.lexical_index_path),
        ("Eval Corpus", settings.eval_corpus_path),
    ]
    table2 = Table(title="Storage Paths")
    table2.add_column("Component", style="cyan")
    table2.add_column("Path", style="white")
    table2.add_column("Exists", style="green")
    for name, path in paths:
        exists = "[green]✓[/green]" if path.exists() else "[red]✗[/red]"
        table2.add_row(name, str(path), exists)
    console.print(table2)


if __name__ == "__main__":
    app()
