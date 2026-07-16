import logging
import os
import re
from logging.handlers import RotatingFileHandler
from config import LOGS_DIR

def setup_logger(name: str = "arxiv_assistant") -> logging.Logger:
    """
    Sets up a logger that outputs to both a rotating file in logs/ and to stdout.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger # Already setup
        
    logger.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s'
    )
    
    # File Handler (rotating at 5MB, keeping 3 backups)
    log_file = LOGS_DIR / "app.log"
    os.makedirs(LOGS_DIR, exist_ok=True)
    
    file_handler = RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3)
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)
    
    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

logger = setup_logger()

def clean_authors(authors_str: str) -> str:
    """
    Cleans a raw author string to make it readable in citations or dashboards.
    """
    if not authors_str:
        return "Unknown Authors"
    # Remove citations numbers like "[1]" or parentheses
    cleaned = re.sub(r'\[\d+\]', '', authors_str)
    cleaned = re.sub(r'\([^)]*\)', '', cleaned)
    return " ".join(cleaned.split()).strip()

def format_equation_markdown(eq: str) -> str:
    """
    Formats an equation string so that it renders properly in Streamlit's st.markdown latex blocks.
    Streamlit expects equations to be enclosed in $$ (for block) or $ (for inline) WITHOUT internal $-wraps.
    """
    cleaned = eq.strip()
    # Strip existing $ wraps if they exist
    if cleaned.startswith("$$") and cleaned.endswith("$$"):
        return cleaned
    if cleaned.startswith("$") and cleaned.endswith("$"):
        return f"$${cleaned[1:-1].strip()}$$"
    return f"$${cleaned}$$"

def generate_study_notes_template(title: str, summary_dict: dict) -> str:
    """
    Generates formatted printable research study notes from a summarized paper dictionary.
    """
    notes = f"""# Study Notes: {title}
*Compiled by ArXiv Research Assistant*

## Executive Summary
{summary_dict.get('short_summary', 'N/A')}

## Detailed Breakdown
{summary_dict.get('detailed_summary', 'N/A')}

## Key Takeaways
{summary_dict.get('bullet_summary', 'N/A')}

## Contributions & Novelty
{summary_dict.get('key_contributions', 'N/A')}

## Limitations & Open Gaps
{summary_dict.get('limitations', 'N/A')}

## Real-World Applications
{summary_dict.get('applications', 'N/A')}

## Future Extensions
{summary_dict.get('future_work', 'N/A')}
"""
    return notes
