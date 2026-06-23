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
TARGET_SECTIONS = ["abstract", "results", "discussion"]
DEFAULT_WEIGHTS = {
    "results": 1.0,
    "discussion": 1.0,
    "abstract": 0.8
}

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

def load_and_preprocess_papers():
    """
    Loads all JSON files from the parsed directory and extracts sentences
    from the target sections.
    """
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
                    
                    for section_name in TARGET_SECTIONS:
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

def get_sentence_embeddings(papers, force_rebuild=False):
    """
    Generates or loads embeddings for all sentences in the papers.
    Caches the results to disk for performance.
    """
    # Create data dir if not exists
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    
    if not force_rebuild and os.path.exists(CACHE_FILE):
        print(f"Loading embeddings from cache: {CACHE_FILE}")
        try:
            with open(CACHE_FILE, 'rb') as f:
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
        with open(CACHE_FILE, 'wb') as f:
            pickle.dump(cache_data, f)
        print(f"Saved embeddings to cache: {CACHE_FILE}")
    except Exception as e:
        print(f"Failed to cache embeddings: {e}")
        
    return sentence_metadata, embeddings

def search_papers(query, k=5, weights=None, force_rebuild=False):
    """
    Search across paper sections using semantic similarity, applying section-specific weights.
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS
        
    papers = load_and_preprocess_papers()
    if not papers:
        print("No papers loaded. Make sure JSON files are in data/parsed/.")
        return []
        
    metadata, embeddings = get_sentence_embeddings(papers, force_rebuild=force_rebuild)
    if not metadata or len(embeddings) == 0:
        print("No sentence database available.")
        return []
        
    # Load model to encode the query
    model = SentenceTransformer(MODEL_NAME)
    query_embedding = model.encode(query, convert_to_tensor=True)
    
    # Compute cosine similarities
    cos_scores = util.cos_sim(query_embedding, embeddings)[0]
    
    # Apply weights and compile results
    results = []
    for idx, score in enumerate(cos_scores):
        meta = metadata[idx]
        section = meta["section"]
        weight = weights.get(section, 1.0)
        
        raw_score = float(score)
        weighted_score = raw_score * weight
        
        results.append({
            "title": meta["title"],
            "section": section,
            "text": meta["text"],
            "raw_score": raw_score,
            "weighted_score": weighted_score
        })
        
    # Sort by weighted score descending
    results.sort(key=lambda x: x["weighted_score"], reverse=True)
    return results[:k]

def generate_html_output(query, results):
    """
    Generates a beautifully styled HTML representation of the search results.
    """
    html = []
    html.append("<div style='font-family: \"Segoe UI\", Roboto, Helvetica, Arial, sans-serif; max-width: 900px; margin: 20px auto; padding: 25px; background: #121214; color: #e4e4e7; border-radius: 16px; box-shadow: 0 10px 30px rgba(0,0,0,0.5); border: 1px solid #27272a;'>")
    html.append(f"  <h2 style='margin-top: 0; font-size: 24px; font-weight: 700; color: #f4f4f5; border-bottom: 2px solid #3f3f46; padding-bottom: 12px;'>Semantic Search Results</h2>")
    html.append(f"  <div style='margin-bottom: 20px; font-size: 14px; color: #a1a1aa;'>")
    html.append(f"    <span style='font-weight: 600; color: #3b82f6;'>Query:</span> <span style='font-style: italic;'>\"{query}\"</span>")
    html.append(f"  </div>")
    
    if not results:
        html.append("  <p style='color: #ef4444;'>No matching sections found.</p>")
        html.append("</div>")
        return "\n".join(html)
        
    html.append("  <div style='display: flex; flex-direction: column; gap: 20px;'>")
    
    for i, res in enumerate(results, 1):
        # Section colors / styles
        sec_colors = {
            "discussion": {"bg": "#1e3a8a", "text": "#93c5fd", "border": "#2563eb"},
            "results": {"bg": "#064e3b", "text": "#6ee7b7", "border": "#059669"},
            "abstract": {"bg": "#374151", "text": "#d1d5db", "border": "#4b5563"}
        }
        
        style = sec_colors.get(res["section"], {"bg": "#1f2937", "text": "#f3f4f6", "border": "#374151"})
        
        html.append(f"    <div style='background: #18181b; border: 1px solid #27272a; border-left: 5px solid {style['border']}; border-radius: 8px; padding: 18px; transition: transform 0.2s; box-shadow: 0 4px 6px rgba(0,0,0,0.15);'>")
        
        # Header line with Rank and Paper Title
        html.append(f"      <div style='display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 10px; gap: 15px;'>")
        html.append(f"        <h3 style='margin: 0; font-size: 16px; font-weight: 600; color: #f4f4f5; line-height: 1.4;'>{i}. {res['title']}</h3>")
        
        # Badges (Score & Section)
        html.append(f"        <div style='display: flex; gap: 8px; flex-shrink: 0; align-items: center;'>")
        html.append(f"          <span style='background: {style['bg']}; color: {style['text']}; font-size: 11px; font-weight: 600; text-transform: uppercase; padding: 3px 8px; border-radius: 4px; border: 1px solid {style['border']};'>{res['section']}</span>")
        html.append(f"          <span style='background: #27272a; color: #fbbf24; font-size: 12px; font-weight: 700; padding: 3px 8px; border-radius: 4px; border: 1px solid #3f3f46;' title='Raw: {res['raw_score']:.4f}'>Score: {res['weighted_score']:.4f}</span>")
        html.append(f"        </div>")
        html.append(f"      </div>")
        
        # Excerpt
        html.append(f"      <p style='margin: 12px 0 0 0; font-size: 14.5px; line-height: 1.6; color: #d4d4d8; font-style: italic; background: #202024; padding: 12px; border-radius: 6px; border: 1px solid #2a2a2e;'>")
        html.append(f"        \"{res['text']}\"")
        html.append(f"      </p>")
        
        html.append(f"    </div>")
        
    html.append("  </div>")
    html.append("</div>")
    
    return "\n".join(html)

def main():
    parser = argparse.ArgumentParser(description="Semantically search academic paper sections.")
    parser.add_argument("query", type=str, nargs="?", help="Thesis finding or query string to search for")
    parser.add_argument("-k", type=int, default=5, help="Number of results to return")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of sentence embeddings cache")
    args = parser.parse_args()
    
    if not args.query:
        # Default interactive test if no CLI argument is given
        query = "Ant species inhabiting the tree canopy have larger body sizes and bigger eyes to resist desiccation and navigate visually."
        print(f"No query provided. Running default test query: '{query}'")
    else:
        query = args.query
        
    results = search_papers(query, k=args.k, force_rebuild=args.rebuild)
    
    # Generate and print HTML Output
    html_output = generate_html_output(query, results)

    # Save to file
    output_path = os.path.join("data", "search_results.html")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_output)
    print(f"\nHTML report saved to: {output_path}")
    
    # Print a console-friendly summary too
    print("Top Matches:")
    for idx, r in enumerate(results, 1):
        print(f"{idx}. [{r['section'].upper()}] (Score: {r['weighted_score']:.4f}) - {r['title']}")
        print(f"   Excerpt: {r['text'][:120]}...\n")

if __name__ == "__main__":
    main()
