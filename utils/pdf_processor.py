import re
from typing import List, Dict, Any, Tuple
import pypdf

class PDFProcessor:
    @staticmethod
    def extract_text_from_pdf(pdf_file) -> Tuple[str, List[str]]:
        """
        Extracts text from an uploaded PDF file and returns the full text
        and a list of page-by-page texts.
        """
        reader = pypdf.PdfReader(pdf_file)
        full_text = ""
        page_texts = []
        
        for idx, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                full_text += text + "\n"
                page_texts.append(text)
            else:
                page_texts.append("")
                
        return full_text, page_texts

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
        """
        Splits a text string into overlapping chunks for indexing/QA retrieval.
        """
        if not text:
            return []
            
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk.strip())
            start += chunk_size - overlap
            
        return chunks

    @staticmethod
    def extract_equations(text: str) -> List[str]:
        """
        Heuristically extracts lines or inline text that look like mathematical formulas
        (e.g., contains LaTeX indicators, math functions, or equations).
        """
        equations = []
        # Find explicit LaTeX block structures
        latex_blocks = re.findall(r'(\$\$.*?\$\$|\\begin\{equation\}.*?\\end\{equation\})', text, re.DOTALL)
        for block in latex_blocks:
            equations.append(block.strip())
            
        # Find inline LaTeX
        inline_latex = re.findall(r'(\$.*?\$)', text)
        for formula in inline_latex:
            if len(formula) > 4: # Ignore simple variables like $x$ or $y$ unless complex
                equations.append(formula.strip())
                
        # Heuristic search for lines containing operators and equals sign
        lines = text.split("\n")
        math_operators = re.compile(r'(=|\\approx|\\neq|\\le|\\ge|\+|-|\\times|\\div|\\sum|\\int|\\alpha|\\beta|\\gamma|\\theta|\^|_|\\{)')
        for line in lines:
            line_strip = line.strip()
            # If the line contains math symbols, has numbers, and is relatively short
            if math_operators.search(line_strip) and len(line_strip) < 150:
                # Avoid regular sentences
                words = line_strip.split()
                non_words = sum(1 for w in words if not w.isalpha())
                if len(words) > 0 and (non_words / len(words)) > 0.4:
                    if line_strip not in equations:
                        equations.append(line_strip)
                        
        # Filter duplicates and return top 15 longest/most descriptive equations
        unique_eqs = list(set([eq for eq in equations if len(eq) > 3]))
        unique_eqs.sort(key=len, reverse=True)
        return unique_eqs[:15]

    @staticmethod
    def extract_tables(text: str) -> List[str]:
        """
        Finds sections of text that appear to contain tabular data,
        using patterns of multiple spaces, pipes, or numeric grids.
        """
        table_blocks = []
        lines = text.split("\n")
        current_table = []
        
        for line in lines:
            line_strip = line.strip()
            # Check if line looks like table row (contains pipes, tabs, or multiple double spaces)
            is_table_row = (
                "|" in line_strip or 
                "\t" in line_strip or 
                re.search(r'\s{3,}', line_strip) is not None
            )
            # Row should also contain alphanumeric entries
            has_content = len(line_strip) > 5 and any(c.isalnum() for c in line_strip)
            
            if is_table_row and has_content:
                current_table.append(line_strip)
            else:
                if len(current_table) >= 3: # Table needs at least 3 rows to be valid
                    table_blocks.append("\n".join(current_table))
                current_table = []
                
        if len(current_table) >= 3:
            table_blocks.append("\n".join(current_table))
            
        return table_blocks[:5] # Return top 5 tables

    @staticmethod
    def extract_references(text: str) -> List[str]:
        """
        Finds the bibliography or references section at the end of the paper
        and extracts individual publication citations.
        """
        # Look for references heading
        pattern = re.compile(r'(references|bibliography|works cited)\s*\n', re.IGNORECASE)
        matches = list(pattern.finditer(text))
        
        if not matches:
            return []
            
        # Take the last match (often references are at the end)
        ref_start_idx = matches[-1].end()
        references_text = text[ref_start_idx:]
        
        # Split references into items
        # Heuristically split by citation numbering like [1], [2] or author-year keys
        ref_items = []
        split_pattern = re.compile(r'(\[\d+\]|\b\d{1,2}\.\s+|[A-Z][a-z]+ et al\.,?\s+\d{4})')
        
        tokens = split_pattern.split(references_text)
        
        current_item = ""
        for token in tokens:
            if split_pattern.match(token):
                if current_item.strip():
                    ref_items.append(current_item.strip())
                current_item = token + " "
            else:
                current_item += token
                
        if current_item.strip():
            ref_items.append(current_item.strip())
            
        # Filter list
        cleaned_refs = []
        for ref in ref_items:
            clean = " ".join(ref.split())
            if len(clean) > 20: # Exclude tiny fragments
                cleaned_refs.append(clean)
                
        return cleaned_refs
