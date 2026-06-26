"""
classify.py - Evidence stance classifier using Google Gemini API.

Takes a thesis finding, retrieves the top-k grouped paper excerpts via search.py,
then asks Gemini to classify each paper's stance as "supports", "contradicts", or
"unclear" - using only the provided excerpts, never inventing details.

Usage:
    python src/classify.py "Your thesis finding here" [--top-papers N] [--top-sentences N] [--sections ...] [--rebuild]

Requirements:
    Set GEMINI_API_KEY or GOOGLE_API_KEY in your .env file or environment.
"""

import os
import sys
import io
import json
import time
import argparse
import textwrap
from typing import Literal

# Force UTF-8 on stdout so text works on Windows without encoding issues.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Load .env from the project root (one level up from src/).
# Falls back to UTF-16 if the file was saved in that encoding (common in VS Code on Windows).
def _load_env_file():
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if not os.path.exists(env_path):
        return
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            with open(env_path, encoding=encoding) as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value
            return  # success
        except (UnicodeDecodeError, UnicodeError):
            continue

_load_env_file()

import google.genai as genai
from google.genai import types
import pydantic

# Add src/ to path so we can import search.py as a module
sys.path.insert(0, os.path.dirname(__file__))
from search import search_papers, ALL_SECTIONS, DEFAULT_SECTIONS

# -- Configuration --------------------------------------------------------------
DEFAULT_MODEL = "gemini-2.5-flash"
REQUEST_DELAY_SECONDS = 2          # polite delay between free-tier requests
OUTPUT_DIR = os.path.join("data")
OUTPUT_JSON = os.path.join(OUTPUT_DIR, "classification_results.json")

# Retry settings for transient API errors (503, timeout, etc.)
RETRY_MAX_ATTEMPTS = 3             # total attempts (1 original + 2 retries)
RETRY_BACKOFF_BASE = 2             # seconds - doubles each retry: 2s, 4s, 8s

STANCE_COLORS = {
    "supports":    "\033[92m",   # bright green
    "contradicts": "\033[91m",   # bright red
    "unclear":     "\033[93m",   # bright yellow
    "error":       "\033[95m",   # bright magenta
}
RESET = "\033[0m"
BOLD  = "\033[1m"
DIM   = "\033[2m"


# -- Pydantic schema for structured response -------------------------------------
class PaperClassification(pydantic.BaseModel):
    stance: Literal["supports", "contradicts", "unclear"]
    source_of_finding: str = pydantic.Field(
        description="Who actually produced the finding used as evidence: either "
                    "'this paper' (the authors measured/found it themselves), or "
                    "the name of a different author if the excerpt is citing someone "
                    "else's result secondhand (e.g. 'Weiser and Kaspari 2006', not "
                    "the paper currently being classified). If unsure, say 'this paper'."
    )
    justification: str = pydantic.Field(
        description="One or two sentences explaining why this stance was chosen, "
                    "based strictly on the provided excerpts. If the evidence comes "
                    "from a secondhand citation inside the excerpt, the justification "
                    "must name the original author explicitly, e.g. 'Weiser and "
                    "Kaspari (2006), as cited in this paper, found that...' rather "
                    "than attributing the finding to the paper being classified."
    )
    exact_excerpt: str = pydantic.Field(
        description="The single most relevant sentence from the provided excerpts "
                    "that best supports the stated stance. Must be copied verbatim."
    )


# -- Gemini helper ----------------------------------------------------------------
def build_prompt(finding: str, excerpts: list[dict]) -> str:
    """Build the classification prompt sent to Gemini."""
    excerpts_block = "\n".join(
        f"[{i+1}] ({exc['section'].upper()}, score={exc['weighted_score']:.3f})\n"
        f"    \"{exc['text']}\""
        for i, exc in enumerate(excerpts)
    )

    return textwrap.dedent(f"""
        You are an expert scientific literature analyst helping evaluate evidence
        for a biology thesis.

        ## Thesis finding
        \"{finding}\"

        ## Excerpts from the paper
        (These are the ONLY pieces of evidence you may use. Do NOT invent or add
        any information that is not present in the excerpts below.)

        {excerpts_block}

        ## Critical rule - source attribution
        Some excerpts report a finding that the paper's authors made themselves.
        Other excerpts merely CITE another author's finding, often using phrasing
        like "consistent with X's (Year) finding that..." or "as shown by Y et al.
        (Year)...". When an excerpt cites someone else's result, that result
        belongs to the cited author - NOT to the paper you are currently
        classifying. You must identify and report which case applies; do not
        collapse a secondhand citation into a direct finding of this paper.

        ## Task
        Based SOLELY on the excerpts provided above, classify the paper's stance
        toward the thesis finding as one of:
          - "supports"     - the excerpts provide evidence consistent with the finding
          - "contradicts"  - the excerpts provide evidence that challenges the finding
          - "unclear"      - the excerpts are ambiguous, off-topic, or insufficient

        Return a JSON object with:
          - stance             : one of "supports" | "contradicts" | "unclear"
          - source_of_finding  : "this paper" if the authors measured/found it
                                  themselves, or the cited author's name (e.g.
                                  "Weiser and Kaspari 2006") if the excerpt is
                                  citing someone else's result secondhand
          - justification      : a brief explanation citing the reasoning (1-2
                                  sentences). If source_of_finding is not "this
                                  paper", the justification must explicitly name
                                  the original author, e.g. "Weiser and Kaspari
                                  (2006), as cited in this paper, found that..."
          - exact_excerpt      : the single most relevant sentence copied verbatim
                                  from one of the excerpts above (do not paraphrase
                                  or invent)
    """).strip()


def classify_paper(
    client: genai.Client,
    finding: str,
    paper: dict,
    model: str = DEFAULT_MODEL,
) -> dict:
    """
    Send one paper's excerpts to Gemini and return the classification result.
    Retries up to RETRY_MAX_ATTEMPTS times with exponential backoff on transient
    errors (e.g. 503 Service Unavailable). Raises the last exception if all
    attempts fail so the caller can mark the paper as ERROR.
    """
    prompt = build_prompt(finding, paper["excerpts"])
    last_exc: Exception | None = None

    for attempt in range(1, RETRY_MAX_ATTEMPTS + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=PaperClassification,
                    temperature=0.0,   # deterministic for classification tasks
                ),
            )
            # Parse the structured JSON response
            classification = PaperClassification.model_validate_json(response.text)
            return {
                "title":             paper["title"],
                "filename":          paper.get("filename", ""),
                "best_score":        paper["best_score"],
                "excerpts_used":     paper["excerpts"],
                "stance":            classification.stance,
                "source_of_finding": classification.source_of_finding,
                "justification":     classification.justification,
                "exact_excerpt":     classification.exact_excerpt,
            }
        except Exception as exc:
            last_exc = exc
            if attempt < RETRY_MAX_ATTEMPTS:
                wait = RETRY_BACKOFF_BASE ** attempt  # 2s, 4s, 8s
                print(f"          [retry {attempt}/{RETRY_MAX_ATTEMPTS - 1}] "
                      f"Error: {exc} - retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"          [!] All {RETRY_MAX_ATTEMPTS} attempts failed.")

    raise last_exc


# -- Human-readable console output -------------------------------------------------
def print_summary(finding: str, results: list[dict], sections: list[str] | None = None) -> None:
    """Print a colour-coded, grouped summary to the console."""
    width = 80
    print()
    print("=" * width)
    print(f"{BOLD}EVIDENCE CLASSIFICATION SUMMARY{RESET}")
    print(f"{DIM}Finding: \"{finding}\"{RESET}")
    effective_sections = sections if sections else DEFAULT_SECTIONS
    print(f"{DIM}Searched sections: {effective_sections}{RESET}")
    print("=" * width)

    groups = {
        "supports":    [r for r in results if r["stance"] == "supports"],
        "contradicts": [r for r in results if r["stance"] == "contradicts"],
        "unclear":     [r for r in results if r["stance"] == "unclear"],
        "error":       [r for r in results if r["stance"] == "error"],
    }

    stance_labels = {
        "supports":    "[+] SUPPORTS",
        "contradicts": "[-] CONTRADICTS",
        "unclear":     "[?] UNCLEAR",
        "error":       "[X] ERROR  (API failure - not classified)",
    }

    # Print the three real stances first, errors last
    for stance in ("supports", "contradicts", "unclear", "error"):
        papers = groups[stance]
        color = STANCE_COLORS[stance]
        label = stance_labels[stance]
        print(f"\n{color}{BOLD}{label}  ({len(papers)} paper(s)){RESET}")
        print(f"{color}{'-' * (width - 4)}{RESET}")

        if not papers:
            print(f"  {DIM}(none){RESET}")
            continue

        for paper in papers:
            print(f"\n  {BOLD}{paper['title']}{RESET}")
            print(f"  {DIM}Relevance score: {paper['best_score']:.4f}{RESET}")
            if stance == "error":
                # Show the error message instead of justification+excerpt
                err_msg = textwrap.fill(
                    paper.get("error", paper.get("justification", "Unknown error")),
                    width=width - 4,
                    initial_indent="  [!] ", subsequent_indent="      "
                )
                print(f"{color}{err_msg}{RESET}")
            else:
                source = paper.get("source_of_finding", "this paper")
                if source and source.lower() != "this paper":
                    print(f"  {DIM}Original source of finding: {source} (cited within this paper){RESET}")
                justification = textwrap.fill(
                    paper["justification"], width=width - 4,
                    initial_indent="  >> ", subsequent_indent="     "
                )
                print(justification)
                excerpt = textwrap.fill(
                    f"\"{paper['exact_excerpt']}\"", width=width - 4,
                    initial_indent=f"  {color}   ", subsequent_indent=f"     {RESET}{color}"
                )
                print(excerpt + RESET)

    print()
    print("=" * width)
    count_total = len(results)
    count_ok  = len(groups["supports"])
    count_no  = len(groups["contradicts"])
    count_unk = len(groups["unclear"])
    count_err = len(groups["error"])
    summary = (
        f"{BOLD}Total: {count_total} paper(s) - "
        f"{STANCE_COLORS['supports']}{count_ok} supporting{RESET}{BOLD}, "
        f"{STANCE_COLORS['contradicts']}{count_no} contradicting{RESET}{BOLD}, "
        f"{STANCE_COLORS['unclear']}{count_unk} unclear{RESET}"
    )
    if count_err:
        summary += (
            f"{BOLD}, "
            f"{STANCE_COLORS['error']}{count_err} ERROR{RESET}"
        )
    print(summary)
    print("=" * width)
    print()


# -- Entry point --------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Classify paper stances toward a thesis finding using Gemini."
    )
    parser.add_argument(
        "finding", type=str, nargs="?",
        default=(
            "Ant species inhabiting the tree canopy have larger body sizes and "
            "bigger eyes to resist desiccation and navigate visually."
        ),
        help="Thesis finding to evaluate (default: built-in test query)"
    )
    parser.add_argument(
        "--top-papers", type=int, default=5,
        help="Number of top papers to retrieve from search (default: 5)"
    )
    parser.add_argument(
        "--top-sentences", type=int, default=3,
        help="Number of top sentences per paper to pass to Gemini (default: 3)"
    )
    parser.add_argument(
        "--sections", nargs="+", choices=ALL_SECTIONS, default=None,
        help=(
            "Which paper sections to search before classifying. Choices: "
            f"{ALL_SECTIONS}. Default (if not given): {DEFAULT_SECTIONS} -- "
            "'methods' is NOT searched by default and must be requested "
            "explicitly, e.g. --sections methods results"
        )
    )
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Force rebuild of sentence embeddings cache"
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"Gemini model to use (default: {DEFAULT_MODEL})"
    )
    args = parser.parse_args()

    # -- API key ------------------------------------------------------------------
    # Accept both GEMINI_API_KEY and GOOGLE_API_KEY (the latter is the older
    # canonical name used by AI Studio and stored in this project's .env).
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print(
            "Error: No API key found.\n"
            "Set GEMINI_API_KEY or GOOGLE_API_KEY in your .env file or environment.",
            file=sys.stderr
        )
        sys.exit(1)

    # -- Search ---------------------------------------------------------------------
    finding = args.finding
    print(f"\nSearching for papers relevant to:\n  \"{finding}\"\n")

    try:
        papers = search_papers(
            finding,
            k=args.top_papers,
            top_sentences=args.top_sentences,
            sections=args.sections,
            force_rebuild=args.rebuild,
        )
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if not papers:
        print("No papers found. Ensure data/parsed/ contains JSON files.")
        sys.exit(1)

    print(f"Found {len(papers)} paper(s). Classifying with {args.model}...\n")

    # -- Gemini client ----------------------------------------------------------------
    client = genai.Client(api_key=api_key)

    # -- Classify each paper -------------------------------------------------------------
    classification_results = []
    for i, paper in enumerate(papers, 1):
        print(f"[{i}/{len(papers)}] Classifying: {paper['title'][:70]}...")
        try:
            result = classify_paper(client, finding, paper, model=args.model)
            classification_results.append(result)
            color = STANCE_COLORS.get(result["stance"], "")
            print(f"          -> {color}{result['stance'].upper()}{RESET}")
        except Exception as e:
            # All retries exhausted - record as ERROR, never as a real stance.
            classification_results.append({
                "title":             paper["title"],
                "filename":          paper.get("filename", ""),
                "best_score":        paper["best_score"],
                "excerpts_used":     paper["excerpts"],
                "stance":            "error",
                "error":             str(e),
                "source_of_finding": "",
                "justification":     "",
                "exact_excerpt":     "",
            })

        if i < len(papers):
            time.sleep(REQUEST_DELAY_SECONDS)

    # -- Save JSON ----------------------------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    effective_sections = args.sections if args.sections else DEFAULT_SECTIONS
    output_payload = {
        "finding": finding,
        "model":   args.model,
        "sections": effective_sections,
        "results": classification_results,
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {OUTPUT_JSON}")

    # -- Human-readable summary ----------------------------------------------------------
    print_summary(finding, classification_results, sections=args.sections)


if __name__ == "__main__":
    main()