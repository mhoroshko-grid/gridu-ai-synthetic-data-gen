import re


class GuardrailManager:
    """Handles PII masking and prompt security."""

    def __init__(self):
        self.pii_patterns = {
            "EMAIL": r"[\w\.-]+@[\w\.-]+\.\w+",
            "PHONE": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
            "CREDIT_CARD": r"\b(?:\d[ -]*?){13,16}\b",
        }

    def tokenize_pii(self, text):
        """Replaces sensitive data with tokens to protect privacy."""
        mapping = {}
        tokenized_text = text
        for pii_type, pattern in self.pii_patterns.items():
            matches = re.findall(pattern, text)
            for i, match in enumerate(set(matches)):
                token = f"[{pii_type}_{i}]"
                mapping[token] = match
                tokenized_text = tokenized_text.replace(match, token)
        return tokenized_text, mapping

    def detokenize_pii(self, text, mapping):
        """Restores original data from tokens in the AI response."""
        for token, original in mapping.items():
            text = text.replace(token, original)
        return text
