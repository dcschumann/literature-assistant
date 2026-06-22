import os
import sys
import json
import re
import argparse
from pypdf import PdfReader

# Define section keys in target order
SECTION_KEYS = ['abstract', 'introduction', 'methods', 'results', 'discussion']

def clean_text(text):
    # Standardize newlines and normalize spacing
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    return text

def detect_sections(text):
    lines = text.split('\n')
    cleaned_lines = [l.strip() for l in lines]
    
    # Define regexes for headings.
    # We look for lines that consist almost entirely of the heading, or start with it (e.g. "1. Introduction").
    # We allow trailing line numbers (e.g., "Introduction 25") which are common in manuscript PDFs.
    heading_patterns = {
        'abstract': [
            re.compile(r'^\s*abstract\b', re.IGNORECASE),
            re.compile(r'^\s*summary\b', re.IGNORECASE),
        ],
        'introduction': [
            re.compile(r'^(?:\d+(?:\.\d+)*\.?\s+)?introduction(?:\s+\d+)?$', re.IGNORECASE),
            re.compile(r'^(?:[ivx]+\.?\s+)?introduction(?:\s+\d+)?$', re.IGNORECASE),
        ],
        'methods': [
            re.compile(r'^(?:\d+(?:\.\d+)*\.?\s+)?(?:materials?\s+and\s+)?methods(?:\s+\d+)?$', re.IGNORECASE),
            re.compile(r'^(?:[ivx]+\.?\s+)?(?:materials?\s+and\s+)?methods(?:\s+\d+)?$', re.IGNORECASE),
            re.compile(r'^(?:\d+(?:\.\d+)*\.?\s+)?methodology(?:\s+\d+)?$', re.IGNORECASE),
            re.compile(r'^(?:\d+(?:\.\d+)*\.?\s+)?experimental\s+procedures?(?:\s+\d+)?$', re.IGNORECASE),
        ],
        'results': [
            re.compile(r'^(?:\d+(?:\.\d+)*\.?\s+)?results(?:\s+\d+)?$', re.IGNORECASE),
            re.compile(r'^(?:[ivx]+\.?\s+)?results(?:\s+\d+)?$', re.IGNORECASE),
            re.compile(r'^(?:\d+(?:\.\d+)*\.?\s+)?results\s+and\s+discussion(?:\s+\d+)?$', re.IGNORECASE),
        ],
        'discussion': [
            re.compile(r'^(?:\d+(?:\.\d+)*\.?\s+)?discussion(?:\s+\d+)?$', re.IGNORECASE),
            re.compile(r'^(?:[ivx]+\.?\s+)?discussion(?:\s+\d+)?$', re.IGNORECASE),
        ]
    }
    
    # Find matching line indices for each section.
    matches = {key: [] for key in SECTION_KEYS}
    for idx, line in enumerate(cleaned_lines):
        if not line:
            continue
            
        for key, regexes in heading_patterns.items():
            # For non-abstract keys, we limit heading line length to avoid matching long sentences
            if key != 'abstract' and len(line) > 50:
                continue
            for regex in regexes:
                if regex.match(line):
                    matches[key].append(idx)
                    break
    
    # Select the best line index for each section, enforcing the expected relative order.
    # Expected order: abstract -> introduction -> methods -> results -> discussion.
    selected_indices = {}
    current_min_idx = 0
    
    for key in SECTION_KEYS:
        candidates = [idx for idx in matches[key] if idx >= current_min_idx]
        if candidates:
            # Pick the first candidate that satisfies the order constraint
            selected_idx = candidates[0]
            selected_indices[key] = selected_idx
            current_min_idx = selected_idx + 1
        else:
            selected_indices[key] = None

    # Fallback heuristic: If introduction heading was not found, but abstract and methods were found,
    # the introduction content is likely between abstract and methods. We don't mark a heading index,
    # but we can handle it when slicing.
    
    # Extract section text based on the found indices.
    sorted_markers = sorted([(idx, key) for key, idx in selected_indices.items() if idx is not None])
    
    sections = {key: "" for key in SECTION_KEYS}
    
    for i, (idx, key) in enumerate(sorted_markers):
        start_line_idx = idx + 1 # text starts after heading
        # If this is Abstract and we matched inline like "Abstract The role of...", we should keep the rest of the line
        if key == 'abstract':
            # Check if the matched line has other text (e.g. starts with "Abstract" but has more characters)
            orig_line = lines[idx]
            # Strip "Abstract" or "Summary" and punctuation/spaces
            cleaned_start = re.sub(r'^\s*(?:abstract|summary)\b[:\.\s]*-*', '', orig_line, flags=re.IGNORECASE).strip()
            if cleaned_start:
                start_line_idx = idx # include this line (with heading prefix stripped)
                
        if i + 1 < len(sorted_markers):
            end_line_idx = sorted_markers[i + 1][0]
        else:
            end_line_idx = len(lines)
            
        sections[key] = "\n".join(lines[start_line_idx:end_line_idx]).strip()
        if key == 'abstract' and sections['abstract'].lower().startswith(('abstract', 'summary')):
            # Strip "Abstract" or "Summary" prefix from the extracted abstract content
            sections['abstract'] = re.sub(r'^\s*(?:abstract|summary)\b[:\.\s]*-*', '', sections['abstract'], flags=re.IGNORECASE).strip()

    # Special handling: if introduction is empty because its heading was missing, but abstract and methods (or results) exist
    if not sections['introduction'] and selected_indices['methods'] is not None:
        # The introduction is likely between the end of the abstract and the methods heading
        abstract_idx = selected_indices['abstract']
        methods_idx = selected_indices['methods']
        start_idx = (abstract_idx + 1) if abstract_idx is not None else 0
        sections['introduction'] = "\n".join(lines[start_idx:methods_idx]).strip()
        
    # Split abstract and introduction if keywords block is found in abstract
    if sections['abstract']:
        # Look for keywords line
        kw_match = re.search(r'^(.*(?:key\s*words|keywords)[:\s].*)$', sections['abstract'], re.IGNORECASE | re.MULTILINE)
        if kw_match:
            kw_line = kw_match.group(1)
            parts = sections['abstract'].split(kw_line, 1)
            new_abstract = (parts[0] + "\n" + kw_line).strip()
            rest = parts[1].strip() if len(parts) > 1 else ""
            
            sections['abstract'] = new_abstract
            if rest:
                # If introduction is empty or was populated by fallback (which would contain the abstract)
                # we replace/update it
                if not sections['introduction'] or sections['introduction'].startswith(parts[0].strip()):
                    sections['introduction'] = rest
        
    return sections

def parse_pdf(pdf_path):
    print(f"Processing: {os.path.basename(pdf_path)}")
    try:
        reader = PdfReader(pdf_path)
        
        # Try to get title from metadata, fallback to filename
        title = None
        if reader.metadata and reader.metadata.title:
            title = reader.metadata.title.strip()
        if not title:
            title = os.path.splitext(os.path.basename(pdf_path))[0]
            
        # Extract full text
        full_text_parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                full_text_parts.append(text)
        
        full_text = "\n".join(full_text_parts)
        full_text = clean_text(full_text)
        
        sections = detect_sections(full_text)
        
        # Print warnings for missing sections
        missing_sections = [key for key in SECTION_KEYS if not sections[key]]
        if missing_sections:
            print(f"Warning: In '{os.path.basename(pdf_path)}', could not find sections: {', '.join(missing_sections)}", file=sys.stderr)
            
        return {
            "title": title,
            "sections": sections
        }
    except Exception as e:
        print(f"Error parsing {pdf_path}: {e}", file=sys.stderr)
        return None

def main():
    parser = argparse.ArgumentParser(description="Ingest PDFs and split them into sections.")
    parser.add_argument("--input-dir", default="pdfs", help="Directory containing PDF files")
    parser.add_argument("--output-dir", default="data/parsed", help="Directory to save parsed JSON files")
    args = parser.parse_args()
    
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist.", file=sys.stderr)
        sys.exit(1)
        
    os.makedirs(args.output_dir, exist_ok=True)
    
    pdf_files = [os.path.join(args.input_dir, f) for f in os.listdir(args.input_dir) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print(f"No PDF files found in '{args.input_dir}'.")
        sys.exit(0)
        
    print(f"Found {len(pdf_files)} PDF(s) to process.")
    
    for pdf_path in pdf_files:
        parsed_data = parse_pdf(pdf_path)
        if parsed_data:
            base_name = os.path.splitext(os.path.basename(pdf_path))[0]
            output_path = os.path.join(args.output_dir, f"{base_name}.json")
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(parsed_data, f, indent=2, ensure_ascii=False)
            print(f"Saved parsed data to {output_path}")

if __name__ == "__main__":
    main()
