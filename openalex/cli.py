"""OpenAlex CLI — entry point. All commands registered here."""

import click

from openalex.config import init_command
from openalex.commands.search import search_command, search_filtered_command
from openalex.commands.check_anchor import check_anchor_command
from openalex.commands.topics import get_topics_command
from openalex.commands.sample import sample_command
from openalex.commands.download import download_command
from openalex.commands.database import convert_to_db_command
from openalex.commands.check_db import check_db_command
from openalex.commands.impute_country import impute_country_command
from openalex.commands.enrich_crossref import enrich_crossref_command
from openalex.commands.impute_affiliation import impute_affiliation_command
from openalex.commands.impute_pdf import impute_pdf_command
from openalex.commands.enrich_openalex import enrich_openalex_command
from openalex.commands.enrich_semanticscholar import enrich_semanticscholar_command
from openalex.commands.impute_all import impute_all_command
from openalex.commands.import_wos import import_wos_command
from openalex.commands.import_wos_csv import import_wos_csv_command
from openalex.commands.export import export_format_command
from openalex.commands.extract_keywords import extract_keywords_command
from openalex.commands.build_categorized_query import build_categorized_query_command
from openalex.commands.validate import validate_command
from openalex.commands.compare_dois import compare_dois_command
from openalex.commands.wos_import_impute import wos_import_impute_command
from openalex.commands.topic_search import topic_search_command


@click.group()
@click.version_option(version="0.1.0", prog_name="openalex")
def cli() -> None:
    """OpenAlex quantum computing data collection pipeline.

    \b
    Workflow:
      0. openalex extract-keywords FILE        TF-IDF over title+abstract → ranked keywords file
         openalex build-categorized-query JSON  (optional) Bucketed JSON → bounded boolean query
         openalex extract-keywords --use-keybert --keybert-model allenai-specter <FILE>           (fetch better keywords using SPECTER embeddings)
      1. openalex init                  Create config template files
      2. openalex validate              Check keywords.txt and topics.txt
      3. openalex search                Keyword count + anchor check
      4. openalex get-topics            What topics appear in results?
      5. openalex get-topics --details --csv  Topic counts → CSV
      6. openalex search-filtered       Keyword + topic count + anchor check
      7. openalex check-anchor          Explicit anchor coverage check
      8. openalex topic-search          Analyze missing topics
      9. openalex sample --size 385     Random validation sample
      10. openalex download              Download all papers → JSONL
      11. openalex impute-country        Recover missing country_code values
      12. openalex convert-to-db         JSONL → DuckDB
      13. openalex check-db              Paper-centric coverage health report
      14. openalex import-wos            Import per-country Web of Science Excel exports
      15. openalex wos-import-impute     One-shot: CSV → DOI dedupe → OpenAlex fetch → impute
      16. openalex impute <source>       Imputation pipeline — see `openalex impute --help`
  

    \b
    Imputation sources (pick one):
      openalex impute country           Recover missing country_code values
      openalex impute all               Run full pipeline: OpenAlex → CrossRef → SemScholar → LLM
      openalex impute openalex          Re-query OpenAlex for existing DB stubs
      openalex impute crossref          Restore raw_affiliation_string from CrossRef
      openalex impute semanticscholar   Restore raw_affiliation_string from Semantic Scholar
      openalex impute llm               LLM-extract institution + country from raw affiliations
      openalex impute pdf               Resolve PDF URL, download, extract text, and use LLM to find affiliations
    """


@click.group("impute")
def impute_group() -> None:
    """Imputation pipeline — pick a source for the missing institution/country data.

    \b
    Sources:
      all        Run the full enrichment + imputation pipeline (optimal path).
      openalex   Re-query OpenAlex for papers marked as stubs (Web of Science).
      crossref   Pull raw_affiliation_string from CrossRef by DOI (fast, low yield).
      semanticscholar Pull raw_affiliation_string from Semantic Scholar by DOI.
      llm        Three-stage LLM pipeline over raw_affiliation_string.
      pdf        Fetch the paper's PDF (Unpaywall/arXiv), extract page-1 text, and use LLM to extract missing affiliations.
    """


cli.add_command(init_command)
cli.add_command(validate_command)
cli.add_command(search_command)
cli.add_command(search_filtered_command)
cli.add_command(check_anchor_command)
cli.add_command(get_topics_command)
cli.add_command(sample_command)
cli.add_command(download_command)
cli.add_command(convert_to_db_command)
cli.add_command(check_db_command)
cli.add_command(impute_country_command)
cli.add_command(import_wos_command)
cli.add_command(import_wos_csv_command)
cli.add_command(export_format_command)
cli.add_command(extract_keywords_command)
cli.add_command(build_categorized_query_command)
cli.add_command(compare_dois_command)
cli.add_command(wos_import_impute_command)
cli.add_command(topic_search_command)

# Unified imputation subgroup. Names come from each command's own decorator
# (@click.command("crossref") / @click.command("llm")) so help/usage output
# consistently shows "openalex impute crossref" / "openalex impute llm".
impute_group.add_command(impute_all_command)
impute_group.add_command(enrich_openalex_command)
impute_group.add_command(enrich_crossref_command)
impute_group.add_command(enrich_semanticscholar_command)
impute_group.add_command(impute_affiliation_command)
impute_group.add_command(impute_pdf_command)
cli.add_command(impute_group)

# Deprecation aliases — keep the old top-level names working for one release.
# Explicit name= override since the underlying commands now identify as
# "crossref" / "llm".
cli.add_command(enrich_crossref_command, name="enrich-crossref")
cli.add_command(impute_affiliation_command, name="impute-affiliation")
