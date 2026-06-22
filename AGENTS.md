# AGENTS.md

## Project
A literature assistant for ant morphology research. Ingests a personal PDF 
library, splits papers into sections, searches for evidence relevant to a 
thesis finding, and drafts discussion paragraphs.

## Python
- Use Python 3.x
- Install dependencies with pip, list them in requirements.txt as you add them
- Do not use conda

## Data
- PDFs live in pdfs/ — do not commit them (add *.pdf to .gitignore)
- Extracted JSON output goes in data/parsed/ — small text files, fine to commit
- Never commit API keys — use a .env file (already in .gitignore)

## Conventions
- One script per component (ingestion, search, classification, generation)
- Scripts take input/output paths as command-line arguments
- Output format is JSON for structured data, plain text for drafts
- Print progress to stdout, errors/warnings to stderr

## Validation — run before claiming success
- After PDF ingestion: print the first line of every extracted section 
  (abstract, results, discussion) for at least 3 papers and visually 
  confirm they contain the right kind of content
- Flag any paper where a section could not be detected — do not silently 
  skip it
- After evidence classification: never accept a "supports" or "contradicts" 
  label without the exact source excerpt attached
- Never invent a citation, DOI, or paper title that wasn't in the input

## Do not touch
- Do not commit PDF files
- Do not commit API keys or .env
- Do not auto-generate final discussion text — only drafts requiring 
  human review
