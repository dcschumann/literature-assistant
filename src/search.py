import os
import json
import re
import pickle
import argparse
from sentence_transformers import SentenceTransformer, util

# Configuration
PARSED_DIR = os.path.join("data", "parsed")
CACHE_FILE = os.path.join("data", "embeddings_cache.pkl")
MODEL_NAME = "all-MiniLM-L6-v2"

# All sections that *could* be searched. "methods" is intentionally excluded
# from the default search set below -- it must be requested explicitly via
# --sections, since methods text rarely contains findings relevant to a
# thesis discussion and would mostly add noise to search results.
ALL_SECTIONS = ["abstract", "methods", "results", "discussion"]
DEFAULT_SECTIONS = ["abstract", "results", "discussion"]

DEFAULT_WEIGHTS = {
    "results": 1.0,
    "discussion": 1.0,
    "abstract": 0.8,
    "methods": 0.6,
}
TOP_SENTENCES_PER_PAPER = 3


def clean_text(text):
    if not text:
        return ""
    # Standardize whitespace and remove double spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def split_into_sentences(text):
    """
    Split text into clean sentences, avoiding splits on common abbreviations.
    """
    if not text:
        return []

    text = clean_text(text)

    # Sentence boundary regex that avoids splitting on common abbreviations like et al., e.g., i.e., Fig., vs.
    # and single uppercase letters (like initials) followed by a period.
    sentence_end = re.compile(
        r'(?<!\bet\s)(?<!\bal\s)(?<!\bFig\s)(?<!\bFigs\s)(?<!\bvs\s)(?<!\bca\s)(?<!\b[A-Z]\.)'
        r'(?<!\b[a-zA-Z]\.[a-zA-Z]\.)'
        r'(?<=\.|\?|\!)\s+'
    )

    raw_sentences = sentence_end.split(text)

    sentences = []
    for s in raw_sentences:
        s = s.strip()
        # Keep sentences that have a reasonable length and contain at least some alphabetic characters
        if len(s) > 15 and any(c.isalpha() for c in s):
            sentences.append(s)

    return sentences


def load_and_preprocess_papers(target_sections=None):
    """
    Loads all JSON files from the parsed directory and extracts sentences
    from the given target sections (defaults to DEFAULT_SECTIONS if not
    specified).
    """
    if target_sections is None:
        target_sections = DEFAULT_SECTIONS

    papers = []
    if not os.path.exists(PARSED_DIR):
        print(f"Warning: Directory '{PARSED_DIR}' not found. Please run ingest.py first.")
        return papers

    for filename in os.listdir(PARSED_DIR):
        if filename.endswith(".json"):
            filepath = os.path.join(PARSED_DIR, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    title = data.get("title", filename[:-5])
                    sections = data.get("sections", {})

                    paper_data = {
                        "title": title,
                        "filename": filename,
                        "sentences": []
                    }

                    for section_name in target_sections:
                        section_text = sections.get(section_name, "")
                        sentences = split_into_sentences(section_text)
                        for s in sentences:
                            paper_data["sentences"].append({
                                "section": section_name,
                                "text": s
                            })

                    papers.append(paper_data)
            except Exception as e:
                print(f"Error loading {filename}: {e}")

    return papers


def get_sentence_embeddings(papers, cache_key=None, force_rebuild=False):
    """
    Generates or loads embeddings for all sentences in the papers.
    Caches the results to disk for performance.

    cache_key is used to build a section-specific cache filename, so that
    searching different section combinations doesn't silently reuse a stale
    cache built from a different set of sections.
    """
    cache_file = CACHE_FILE
    if cache_key:
        base, ext = os.path.splitext(CACHE_FILE)
        cache_file = f"{base}_{cache_key}{ext}"

    # Create data dir if not exists
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)

    if not force_rebuild and os.path.exists(cache_file):
        print(f"Loading embeddings from cache: {cache_file}")
        try:
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Error reading cache, rebuilding: {e}")

    print(f"Initializing SentenceTransformer model '{MODEL_NAME}'...")
    model = SentenceTransformer(MODEL_NAME)

    # Flatten sentences to embed them in a batch
    flat_sentences = []
    sentence_metadata = []

    for paper in papers:
        for sent_info in paper["sentences"]:
            flat_sentences.append(sent_info["text"])
            sentence_metadata.append({
                "title": paper["title"],
                "filename": paper["filename"],
                "section": sent_info["section"],
                "text": sent_info["text"]
            })

    if not flat_sentences:
        print("No sentences found to embed.")
        return [], []

    print(f"Encoding {len(flat_sentences)} sentences (this may take a moment)...")
    embeddings = model.encode(flat_sentences, show_progress_bar=True, convert_to_tensor=True)

    cache_data = (sentence_metadata, embeddings)

    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(cache_data, f)
        print(f"Saved embeddings to cache: {cache_file}")
    except Exception as e:
        print(f"Failed to cache embeddings: {e}")

    return sentence_metadata, embeddings


def _normalize_sections(sections):
    """
    Validate and normalize a requested sections list. Returns DEFAULT_SECTIONS
    if sections is None. Raises ValueError on unknown section names.
    """
    if sections is None:
        return list(DEFAULT_SECTIONS)

    normalized = [s.strip().lower() for s in sections]
    unknown = [s for s in normalized if s not in ALL_SECTIONS]
    if unknown:
        raise ValueError(
            f"Unknown section(s): {unknown}. Valid choices are: {ALL_SECTIONS}"
        )
    return normalized


def search_papers(query, k=5, top_sentences=TOP_SENTENCES_PER_PAPER, weights=None,
                   sections=None, force_rebuild=False):
    """
    Search across paper sections using semantic similarity, applying section-specific
    weights. Results are grouped by paper, with the top `top_sentences` sentences per
    paper returned. Papers are ranked by their best-matching sentence score.

    sections: optional list restricting which sections are searched (choices:
        "abstract", "methods", "results", "discussion"). Defaults to
        DEFAULT_SECTIONS (abstract, results, discussion) if not given --
        "methods" is excluded by default and must be requested explicitly.

    Returns a list of dicts (up to k papers), each containing:
        - title: str
        - filename: str
        - best_score: float  (highest weighted score in this paper)
        - excerpts: list of dicts with keys: section, text, raw_score, weighted_score
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    target_sections = _normalize_sections(sections)
    cache_key = "_".join(sorted(target_sections))

    papers = load_and_preprocess_papers(target_sections=target_sections)
    if not papers:
        print("No papers loaded. Make sure JSON files are in data/parsed/.")
        return []

    metadata, embeddings = get_sentence_embeddings(
        papers, cache_key=cache_key, force_rebuild=force_rebuild
    )
    if not metadata or len(embeddings) == 0:
        print("No sentence database available.")
        return []

    # Load model to encode the query
    model = SentenceTransformer(MODEL_NAME)
    query_embedding = model.encode(query, convert_to_tensor=True)

    # Compute cosine similarities
    cos_scores = util.cos_sim(query_embedding, embeddings)[0]

    # Group scored sentences by paper title
    paper_sentences: dict[str, dict] = {}
    for idx, score in enumerate(cos_scores):
        meta = metadata[idx]
        title = meta["title"]
        section = meta["section"]
        weight = weights.get(section, 1.0)
        raw_score = float(score)
        weighted_score = raw_score * weight

        if title not in paper_sentences:
            paper_sentences[title] = {
                "title": title,
                "filename": meta.get("filename", ""),
                "sentences": []
            }

        paper_sentences[title]["sentences"].append({
            "section": section,
            "text": meta["text"],
            "raw_score": raw_score,
            "weighted_score": weighted_score
        })

    # For each paper, keep the top `top_sentences` and compute best_score
    grouped_results = []
    for paper_data in paper_sentences.values():
        sorted_sents = sorted(paper_data["sentences"], key=lambda x: x["weighted_score"], reverse=True)
        top = sorted_sents[:top_sentences]
        grouped_results.append({
            "title": paper_data["title"],
            "filename": paper_data["filename"],
            "best_score": top[0]["weighted_score"] if top else 0.0,
            "excerpts": top
        })

    # Sort papers by best-matching sentence score
    grouped_results.sort(key=lambda x: x["best_score"], reverse=True)

    return grouped_results[:k]


def generate_html_output(query, results, sections=None):
    """
    Generates a beautifully styled HTML representation of the grouped search results.
    Each paper is rendered as a card with its top-3 excerpts listed inside.
    """
    sec_colors = {
        "discussion": {"bg": "#1e3a8a", "text": "#93c5fd", "border": "#2563eb"},
        "results":    {"bg": "#064e3b", "text": "#6ee7b7", "border": "#059669"},
        "abstract":   {"bg": "#374151", "text": "#d1d5db", "border": "#4b5563"},
        "methods":    {"bg": "#5b21b6", "text": "#d8b4fe", "border": "#7c3aed"},
    }

    sections_label = ", ".join(sections) if sections else ", ".join(DEFAULT_SECTIONS)

    html = []
    html.append("<div style='font-family: \"Segoe UI\", Roboto, Helvetica, Arial, sans-serif; "
                "max-width: 960px; margin: 20px auto; padding: 25px; background: #121214; "
                "color: #e4e4e7; border-radius: 16px; box-shadow: 0 10px 30px rgba(0,0,0,0.5); "
                "border: 1px solid #27272a;'>")
    html.append("  <h2 style='margin-top: 0; font-size: 24px; font-weight: 700; color: #f4f4f5; "
                "border-bottom: 2px solid #3f3f46; padding-bottom: 12px;'>Semantic Search Results — Grouped by Paper</h2>")
    html.append(f"  <div style='margin-bottom: 8px; font-size: 14px; color: #a1a1aa;'>")
    html.append(f"    <span style='font-weight: 600; color: #3b82f6;'>Query:</span> "
                f"<span style='font-style: italic;'>\"{query}\"</span>")
    html.append(f"  </div>")
    html.append(f"  <div style='margin-bottom: 20px; font-size: 12px; color: #71717a;'>"
                f"Searched sections: {sections_label}</div>")

    if not results:
        html.append("  <p style='color: #ef4444;'>No matching papers found.</p>")
        html.append("</div>")
        return "\n".join(html)

    html.append("  <div style='display: flex; flex-direction: column; gap: 28px;'>")

    for i, paper in enumerate(results, 1):
        html.append(f"    <div style='background: #18181b; border: 1px solid #27272a; "
                    f"border-radius: 12px; padding: 20px; box-shadow: 0 4px 12px rgba(0,0,0,0.2);'>")

        # Paper header
        html.append(f"      <div style='display: flex; justify-content: space-between; "
                    f"align-items: flex-start; margin-bottom: 14px; gap: 15px;'>")
        html.append(f"        <h3 style='margin: 0; font-size: 16px; font-weight: 700; "
                    f"color: #f4f4f5; line-height: 1.4;'>{i}. {paper['title']}</h3>")
        html.append(f"        <span style='background: #27272a; color: #fbbf24; font-size: 12px; "
                    f"font-weight: 700; padding: 4px 10px; border-radius: 6px; border: 1px solid #3f3f46; "
                    f"white-space: nowrap; flex-shrink: 0;'>Best: {paper['best_score']:.4f}</span>")
        html.append(f"      </div>")

        # Excerpts
        html.append(f"      <div style='display: flex; flex-direction: column; gap: 10px;'>")
        for j, exc in enumerate(paper["excerpts"], 1):
            style = sec_colors.get(exc["section"], {"bg": "#1f2937", "text": "#f3f4f6", "border": "#374151"})
            html.append(f"        <div style='border-left: 4px solid {style['border']}; "
                        f"padding: 10px 14px; background: #202024; border-radius: 6px;'>")
            html.append(f"          <div style='display: flex; gap: 8px; margin-bottom: 6px; align-items: center;'>")
            html.append(f"            <span style='background: {style['bg']}; color: {style['text']}; "
                        f"font-size: 10px; font-weight: 700; text-transform: uppercase; padding: 2px 7px; "
                        f"border-radius: 4px; border: 1px solid {style['border']};'>{exc['section']}</span>")
            html.append(f"            <span style='color: #71717a; font-size: 11px;'>score: "
                        f"{exc['weighted_score']:.4f}</span>")
            html.append(f"          </div>")
            html.append(f"          <p style='margin: 0; font-size: 14px; line-height: 1.6; "
                        f"color: #d4d4d8; font-style: italic;'>")
            html.append(f"            \"{exc['text']}\"")
            html.append(f"          </p>")
            html.append(f"        </div>")
        html.append(f"      </div>")

        html.append(f"    </div>")

    html.append("  </div>")
    html.append("</div>")

    return "\n".join(html)


def main():
    parser = argparse.ArgumentParser(
        description="Semantically search academic paper sections, grouped by paper."
    )
    parser.add_argument("query", type=str, nargs="?",
                        help="Thesis finding or query string to search for")
    parser.add_argument("-k", type=int, default=5,
                        help="Number of top papers to return")
    parser.add_argument("--top-sentences", type=int, default=TOP_SENTENCES_PER_PAPER,
                        help="Number of top sentences to return per paper")
    parser.add_argument("--sections", nargs="+", choices=ALL_SECTIONS, default=None,
                        help=(
                            "Which paper sections to search. Choices: "
                            f"{ALL_SECTIONS}. Default (if not given): "
                            f"{DEFAULT_SECTIONS} -- 'methods' is NOT searched "
                            "by default and must be requested explicitly, "
                            "e.g. --sections methods results"
                        ))
    parser.add_argument("--rebuild", action="store_true",
                        help="Force rebuild of sentence embeddings cache")
    parser.add_argument("--json", action="store_true",
                        help="Output grouped results as JSON to stdout (useful for piping to classify.py)")
    args = parser.parse_args()

    if not args.query:
        query = "Ant species inhabiting the tree canopy have larger body sizes and bigger eyes to resist desiccation and navigate visually."
        print(f"No query provided. Running default test query: '{query}'")
    else:
        query = args.query

    try:
        results = search_papers(query, k=args.k, top_sentences=args.top_sentences,
                                sections=args.sections, force_rebuild=args.rebuild)
    except ValueError as e:
        print(f"Error: {e}")
        return

    effective_sections = args.sections if args.sections else DEFAULT_SECTIONS

    if args.json:
        output = {"query": query, "sections": effective_sections, "results": results}
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return

    # Generate and save HTML report
    html_output = generate_html_output(query, results, sections=effective_sections)
    output_path = os.path.join("data", "search_results.html")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_output)
    print(f"\nHTML report saved to: {output_path}")

    # Console summary
    print(f"\nSearched sections: {effective_sections}")
    print(f"Top {len(results)} papers for query:\n  \"{query}\"\n")
    for i, paper in enumerate(results, 1):
        print(f"{i}. {paper['title']}")
        print(f"   Best score: {paper['best_score']:.4f}")
        for j, exc in enumerate(paper["excerpts"], 1):
            print(f"   [{exc['section'].upper()}] ({exc['weighted_score']:.4f}) "
                  f"{exc['text'][:110]}...")
        print()


if __name__ == "__main__":
    main()