"""
PDF Extraction Core Module

This module contains the core PDF extraction functionality that was originally
in the root extractor.py file. It provides functions for extracting markdown.
"""

import re

import pymupdf
import pymupdf4llm

# The layout model is several times slower and holds ~200MB more on a 4GB host.
pymupdf4llm.use_layout(False)


def _fix_glyph_names(text: str) -> str:
    """
    Convert PDF glyph names to actual Unicode characters and fix common text issues.

    PyMuPDF4LLM sometimes outputs glyph names instead of actual characters.
    This function post-processes the text to fix these issues.

    Args:
        text: Raw text from pymupdf4llm

    Returns:
        Text with glyph names replaced by actual characters
    """
    replacements = {
        # Numbers
        '/nine.LP': '9', '/eight.LP': '8', '/seven.LP': '7',
        '/six.LP': '6', '/five.LP': '5', '/four.LP': '4',
        '/three.LP': '3', '/two.LP': '2', '/one.LP': '1', '/zero.LP': '0',

        # Punctuation
        '/emdash.cap': '—', '/threequarteremdash': '—',
        '/percent.LP': '%', '/parenleft.cap': '(', '/parenright.cap': ')',
        '/periodcentered.cap': '·', '/minus.cap': '-',
        '/period.LP': '.', '/comma.LP': ',', '/colon.LP': ':',
        '/semicolon.LP': ';', '/slash.LP': '/', '/backslash.LP': '\\',

        # Quotes
        '/quotedbl.LP': '"', '/quotesingle.LP': "'",
        '/quotedblleft': '"', '/quotedblright': '"',
        '/quoteleft': ''', '/quoteright': ''',

        # Math symbols
        '/plus.LP': '+', '/equal.LP': '=', '/less.LP': '<', '/greater.LP': '>',
        '/multiply': '×', '/divide': '÷',

        # Other common glyphs
        '/space.LP': ' ', '/hyphen.LP': '-', '/underscore.LP': '_',
        '/at.LP': '@', '/numbersign.LP': '#', '/dollar.LP': '$',
        '/ampersand.LP': '&', '/asterisk.LP': '*',
        '/question.LP': '?', '/exclam.LP': '!',
        '/bracketleft.LP': '[', '/bracketright.LP': ']',
        '/braceleft.LP': '{', '/braceright.LP': '}',
    }

    # First pass: Replace known glyph names
    for glyph, char in replacements.items():
        text = text.replace(glyph, char)

    # Second pass: Fix ligature patterns using regex
    # Pattern: /letter_letter or /letter_letter_letter
    # Examples: /f_ter -> fter, /t_terns -> tterns, /a/t_tentive -> attentive
    text = re.sub(r'/([a-z])_([a-z]+)', r'\1\2', text)  # /f_ter -> fter
    text = re.sub(r'/([a-z])/([a-z])_([a-z]+)', r'\1\2\3', text)  # /a/t_tentive -> attentive

    # Third pass: Fix any remaining slash-letter patterns that might be ligatures
    # Pattern: /letter (single letter after slash)
    text = re.sub(r'/([a-z])\b', r'\1', text)  # /f -> f (but only at word boundaries)

    # Fix excessive newlines (more than 2 consecutive newlines)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Fix spaces before newlines
    text = re.sub(r' +\n', '\n', text)

    # Fix double spaces
    text = re.sub(r'  +', ' ', text)

    return text


def extract_pdf_to_markdown(file_name, page_number):
    """
    Extract PDF content as Markdown with glyph name fixes.

    Args:
        file_name: Path to the PDF file
        page_number: Specific page number to extract (None for all pages)

    Returns:
        Markdown content as string with glyph names fixed
    """
    page_number_list = None
    if page_number is not None:
        page_number_list = [page_number]

    try:
        # Extract markdown
        # ALWAYS disable header identification to avoid PyMuPDF4LLM hanging
        # PyMuPDF4LLM's header identification can cause indefinite hangs on some PDFs
        hdr_info = False

        # Keep document open to prevent garbage collection
        try:
            doc = pymupdf.open(file_name)
        except Exception as open_error:
            # If opening fails (e.g., "bad xref"), try with repair mode
            if "xref" in str(open_error).lower() or "damaged" in str(open_error).lower():
                import logging
                logging.getLogger(__name__).warning(f"PDF has structural issues ({open_error}), attempting repair...")
                # PyMuPDF can sometimes repair PDFs automatically on open
                doc = pymupdf.open(file_name, filetype="pdf")
            else:
                raise

        try:
            # Use default table_strategy for table extraction
            markdown_text = pymupdf4llm.to_markdown(doc, pages=page_number_list, hdr_info=hdr_info)
        finally:
            doc.close()

        # Normalize glyph names
        markdown_text = _fix_glyph_names(markdown_text)

        return markdown_text

    except (RuntimeError, ValueError) as e:
        error_msg = str(e).lower()
        if "not a textpage" in error_msg:
            import logging
            logging.getLogger(__name__).warning("PyMuPDF 'not a textpage' error - attempting page-by-page extraction")
            # Re-raise to trigger page-by-page extraction in pdf_processor.py
            raise
        elif "xref" in error_msg or "damaged" in error_msg or "corrupt" in error_msg:
            # PDF is corrupted, raise a more informative error
            raise ValueError(f"PDF file is corrupted or damaged: {e}") from e
        else:
            raise
    except ReferenceError as e:
        if "weakly-referenced object no longer exists" in str(e):
            # Retry with a fresh document object
            doc = pymupdf.open(file_name)
            try:
                markdown_text = pymupdf4llm.to_markdown(doc, pages=page_number_list, hdr_info=hdr_info)
                markdown_text = _fix_glyph_names(markdown_text)
                return markdown_text
            finally:
                doc.close()
        else:
            raise


def extract_pdf_to_markdown_with_doc(doc, page_number):
    """
    Extract PDF content as Markdown using an already-opened pymupdf.Document.

    This function keeps the document open to avoid garbage collection issues
    when processing pages one-by-one.

    Args:
        doc: pymupdf.Document object (already opened)
        page_number: Specific page number to extract (None for all pages)

    Returns:
        Markdown content as string with glyph names fixed
    """
    page_number_list = None
    if page_number is not None:
        page_number_list = [page_number]

    try:
        # Extract markdown using the document object
        # Disable header identification to avoid PyMuPDF4LLM bug
        hdr_info = False if page_number is not None else None
        markdown_text = pymupdf4llm.to_markdown(doc, pages=page_number_list, hdr_info=hdr_info)

        # Normalize glyph names
        markdown_text = _fix_glyph_names(markdown_text)

        return markdown_text

    except (IndexError, ValueError, RuntimeError) as e:
        error_msg = str(e).lower()
        if "xref" in error_msg or "damaged" in error_msg or "corrupt" in error_msg:
            # PDF is corrupted
            raise ValueError(f"PDF file is corrupted or damaged: {e}") from e
        elif "not in document" in error_msg or "bad page number" in error_msg or "page" in error_msg:
            # Page doesn't exist in document
            total_pages = len(doc) if hasattr(doc, '__len__') else "unknown"
            raise ValueError(f"Page {page_number} not in document (total pages: {total_pages})") from e
        else:
            raise
    except ReferenceError as e:
        if "weakly-referenced object no longer exists" in str(e):
            # Document was garbage collected, raise a more informative error
            raise ValueError(f"Document object was garbage collected while processing page {page_number}. Try using extract_pdf_to_markdown() instead.") from e
        else:
            raise
