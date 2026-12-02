# backend/text_cleaner.py
"""Whitespace and character normalization that preserves document structure."""

import re
import unicodedata
from typing import Optional


class TextCleaner:
    def remove_extra_whitespace(self, text: str) -> str:
        """Collapse repeated spaces while preserving meaningful line breaks."""
        if not text or not text.strip():
            return ""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        cleaned_lines = []
        previous_blank = False
        for raw_line in text.split("\n"):
            line = re.sub(r"[\t\f\v ]+", " ", raw_line).strip()
            is_blank = not line
            if is_blank:
                if cleaned_lines and not previous_blank:
                    cleaned_lines.append("")
                previous_blank = True
                continue
            cleaned_lines.append(line)
            previous_blank = False
        while cleaned_lines and not cleaned_lines[-1]:
            cleaned_lines.pop()
        return "\n".join(cleaned_lines)

    def remove_headers_footers(self, text: str) -> str:
        """Remove explicit page labels and standalone page numbers, not prose."""
        if not text:
            return ""
        lines = []
        for line in text.splitlines():
            stripped = line.strip()
            if re.fullmatch(r"(?:Page\s+)?\d+(?:\s+of\s+\d+)?", stripped, re.IGNORECASE):
                continue
            # Remove inline "Page N of M" markers without flattening paragraphs.
            line = re.sub(
                r"\bPage\s+\d+(?:\s+of\s+\d+)?\b", "", line,
                flags=re.IGNORECASE,
            )
            lines.append(line.rstrip())
        text = "\n".join(lines)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def remove_special_characters(self, text: str) -> str:
        """Remove control bytes while preserving technical symbols and notation."""
        if not text:
            return ""
        text = text.replace("\x00", "").replace("\ufffd", "")
        text = re.sub(r"[\x01-\x08\x0b-\x1f\x7f]", "", text)
        return text.strip()

    def normalize_text(self, text: str) -> str:
        """Normalize Unicode without lowercasing acronyms or technical terms."""
        if not text:
            return ""
        return unicodedata.normalize("NFKD", text).strip()

    def clean_text(self, text: Optional[str]) -> str:
        if not text:
            return ""
        text = self.remove_extra_whitespace(text)
        text = self.remove_headers_footers(text)
        text = self.remove_special_characters(text)
        return self.normalize_text(text)
