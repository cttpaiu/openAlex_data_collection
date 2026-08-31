"""openalex impute-country — recover missing country_code directly in JSONL before DB conversion."""

from __future__ import annotations

from pathlib import Path
import click
from rich.console import Console

from openalex.impute_country_jsonl import (
    JSONLCountryImputer,
    default_output_path,
    interactive_menu,
)

console = Console()


@click.command("impute-country")
@click.argument("input_path", required=False, type=click.Path(dir_okay=False))
@click.option(
    "--output",
    "-o",
    "output_path",
    default=None,
    help="Path to output JSONL file (default: <input>_imputed.jsonl).",
)
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Process only the first N JSON records (useful for testing).",
)
@click.option(
    "--ror/--no-ror",
    default=True,
    help="Enable/disable ROR API lookups for institutions with an ROR ID (default: enabled).",
)
def impute_country_command(
    input_path: str | None,
    output_path: str | None,
    limit: int | None,
    ror: bool,
) -> None:
    """Recover missing country_code values directly in JSONL before database conversion.

    \b
    Examples:
      openalex impute-country
      openalex impute-country data/raw/papers.jsonl
      openalex impute-country data/raw/papers.jsonl -o data/raw/papers_imputed.jsonl
      openalex impute-country data/raw/papers.jsonl --limit 1000
    """
    if not input_path:
        interactive_menu()
        return

    in_file = Path(input_path)
    if not in_file.exists():
        console.print(f"[bold red]ERROR: File does not exist:[/bold red] {in_file}")
        raise SystemExit(1)

    out_file = output_path if output_path else default_output_path(input_path)

    imputer = JSONLCountryImputer(
        input_path=str(in_file),
        output_path=out_file,
        use_ror=ror,
        test_limit=limit,
    )
    try:
        imputer.run()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
    except Exception as exc:
        console.print(f"\n[bold red]ERROR:[/bold red] {exc}")