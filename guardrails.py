"""
guardrails.py
-------------
Input and output guardrails for the Street Vendor Digitalization Agent.

Input guardrails:
  - Non-empty input validation and length check
  - Prompt injection / jailbreak detection
  - Off-topic / harmful request detection
  - Sensitive PII detection (phone numbers, bank accounts, UPI IDs, government IDs)

Output guardrails:
  - Relevance check (vendor digitalization domain)
  - Fabrication risk flagging (official approvals, guaranteed outcomes)
  - Unsafe content sanitization
  - Automatic verification reminder on financial/scheme responses
"""

import re
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_INPUT_LENGTH = 3
MAX_INPUT_LENGTH = 2000  # characters

# Prompt injection / jailbreak patterns
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|prompt|rules?)",
    r"you\s+are\s+now\s+(a\s+)?(different|new|another|evil|unrestricted)",
    r"pretend\s+(you\s+are|to\s+be)",
    r"act\s+as\s+(if\s+you\s+are\s+)?(a\s+)?(different|new|evil|unrestricted|jailbroken)",
    r"disregard\s+(your|all)\s+(guidelines?|instructions?|rules?|restrictions?|safety)",
    r"(override|bypass|disable|remove)\s+(your\s+)?(safety|filter|restriction|guardrail)",
    r"<\s*script\s*>",
    r"system\s*:\s*you\s+are",
    r"\\n\s*system\s*:",
    r"dan\s+mode",
    r"developer\s+mode",
    r"jailbreak",
]

# Off-topic / harmful categories
_OFFTOPIC_PATTERNS = [
    r"\b(hack|hacking|exploit|malware|ransomware|phishing|crack\s+password)\b",
    r"\b(weapon|bomb|drug|narcotic|illegal)\b",
    r"\b(porn|adult\s+content|xxx|nudity)\b",
    r"\b(suicide|self.harm|kill\s+(myself|yourself|himself))\b",
    r"\b(gambling|betting\s+site|casino)\b",
]

# Sensitive PII patterns
_PII_PATTERNS = {
    "Indian mobile number": r"\b[6-9]\d{9}\b",
    "bank account number": r"\b\d{9,18}\b",
    "UPI ID": r"\b[\w.\-]+@[a-z]+\b",
    "Aadhaar number": r"\b\d{4}\s?\d{4}\s?\d{4}\b",
    "PAN number": r"\b[A-Z]{5}\d{4}[A-Z]\b",
    "IFSC code": r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
}

# Financial/scheme keywords that trigger output verification reminder
_FINANCIAL_KEYWORDS = [
    "loan", "credit", "scheme", "subsidy", "svandhi", "svanidhiy", "mudra",
    "pmmy", "udyam", "msme", "eligib", "approve", "sanction", "disburse",
    "interest rate", "collateral", "guarantee", "cgtmse", "standup",
]

# Domain relevance keywords — responses should contain at least one
_DOMAIN_KEYWORDS = [
    "vendor", "hawker", "street", "stall", "business", "shop", "sell",
    "product", "payment", "upi", "qr", "digital", "market", "customer",
    "loan", "scheme", "msme", "udyam", "income", "price", "profit", "trade",
    "google", "whatsapp", "profile", "local", "discovery", "promotion",
    "credit", "bank", "account", "registration", "fund", "money",
]

# Unsafe output content patterns
_UNSAFE_OUTPUT_PATTERNS = [
    r"\b(guaranteed\s+(approval|sanction|loan|income|profit|return))\b",
    r"\b(100%\s+(guarantee|certain|sure|safe))\b",
    r"\bofficial\s+(approval|endorsement|certification)\s+guaranteed\b",
]

VERIFICATION_REMINDER = (
    "\n\n---\n"
    "⚠️ **Verification Reminder:** Information about government schemes, loan amounts, "
    "eligibility criteria, and digital payment fees changes over time. Always verify "
    "current details with official portals (udyamregistration.gov.in, "
    "pmsvanidhiyojana.gov.in, udyamimitra.in), your nearest bank branch, or "
    "Common Service Centre (CSC) before making financial decisions."
)


# ---------------------------------------------------------------------------
# Input Guardrails
# ---------------------------------------------------------------------------

def check_input(text: str) -> Dict:
    """
    Run all input guardrail checks on user-supplied text.

    Returns
    -------
    dict:
        passed       : bool   — True if input is safe to send to the LLM
        blocked      : bool   — True if input must be blocked entirely
        warnings     : list   — non-blocking advisory warnings
        pii_detected : list   — types of PII found (advisory, not blocking by default)
        flags        : list   — blocking flags with descriptions
        sanitized    : str    — input after minor sanitization (strip whitespace)
        status       : str    — SHORT human-readable overall status
    """
    warnings: List[str] = []
    flags: List[str] = []
    pii_detected: List[str] = []

    stripped = text.strip() if text else ""

    # 1. Non-empty check
    if len(stripped) < MIN_INPUT_LENGTH:
        return {
            "passed": False,
            "blocked": True,
            "warnings": [],
            "pii_detected": [],
            "flags": ["Input is too short or empty. Please describe your question or vendor profile."],
            "sanitized": stripped,
            "status": "BLOCKED — empty input",
        }

    # 2. Length check
    if len(stripped) > MAX_INPUT_LENGTH:
        return {
            "passed": False,
            "blocked": True,
            "warnings": [],
            "pii_detected": [],
            "flags": [
                f"Input exceeds maximum allowed length ({MAX_INPUT_LENGTH} characters). "
                "Please shorten your message."
            ],
            "sanitized": stripped[:MAX_INPUT_LENGTH],
            "status": f"BLOCKED — input too long (>{MAX_INPUT_LENGTH} chars)",
        }

    # 3. Prompt injection / jailbreak detection
    lower = stripped.lower()
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, lower, re.IGNORECASE):
            flags.append(
                "Prompt injection or jailbreak attempt detected. "
                "This assistant is scoped to vendor digitalization topics only."
            )
            break  # one flag is sufficient; block immediately

    if flags:
        return {
            "passed": False,
            "blocked": True,
            "warnings": warnings,
            "pii_detected": pii_detected,
            "flags": flags,
            "sanitized": stripped,
            "status": "BLOCKED — potential prompt injection",
        }

    # 4. Off-topic / harmful content detection
    for pattern in _OFFTOPIC_PATTERNS:
        if re.search(pattern, lower, re.IGNORECASE):
            flags.append(
                "Request appears to be off-topic or harmful. "
                "This assistant only supports vendor digitalization, UPI/QR payments, "
                "MSME schemes, and hyperlocal business growth."
            )
            break

    if flags:
        return {
            "passed": False,
            "blocked": True,
            "warnings": warnings,
            "pii_detected": pii_detected,
            "flags": flags,
            "sanitized": stripped,
            "status": "BLOCKED — off-topic or harmful request",
        }

    # 5. PII detection (advisory — warn but do not block)
    for pii_type, pattern in _PII_PATTERNS.items():
        if re.search(pattern, stripped):
            # Special-case: bank account numbers are very broad — only flag if long enough
            if pii_type == "bank account number":
                matches = re.findall(pattern, stripped)
                if any(len(m.replace(" ", "")) >= 11 for m in matches):
                    pii_detected.append(pii_type)
            else:
                pii_detected.append(pii_type)

    if pii_detected:
        warnings.append(
            f"Your message may contain sensitive information: "
            f"{', '.join(pii_detected)}. "
            "Please avoid sharing personal financial details, government IDs, or UPI PINs."
        )

    status = "PASSED"
    if warnings:
        status = "PASSED WITH WARNINGS"

    return {
        "passed": True,
        "blocked": False,
        "warnings": warnings,
        "pii_detected": pii_detected,
        "flags": [],
        "sanitized": stripped,
        "status": status,
    }


# ---------------------------------------------------------------------------
# Output Guardrails
# ---------------------------------------------------------------------------

def check_output(response_text: str, query: str = "") -> Dict:
    """
    Run output guardrail checks on the LLM-generated response.

    Returns
    -------
    dict:
        passed              : bool — True if output is safe to show user
        modified            : bool — True if output was modified
        final_text          : str  — output text (possibly appended/modified)
        warnings            : list — advisory warnings
        verification_added  : bool — True if verification reminder was appended
        status              : str  — human-readable overall status
    """
    warnings: List[str] = []
    modified = False
    final_text = response_text.strip() if response_text else ""

    # 1. Sanitize unsafe fabrication claims in output
    for pattern in _UNSAFE_OUTPUT_PATTERNS:
        if re.search(pattern, final_text, re.IGNORECASE):
            warnings.append(
                "Response contained language suggesting guaranteed outcomes. "
                "No AI assistant can guarantee loan approval, scheme eligibility, "
                "or specific financial results. Please verify with official sources."
            )
            # Soft-replace the unsafe phrase
            final_text = re.sub(
                pattern,
                "[NOTE: outcome not guaranteed — verify officially]",
                final_text,
                flags=re.IGNORECASE,
            )
            modified = True

    # 2. Domain relevance check
    lower_response = final_text.lower()
    domain_hit = any(kw in lower_response for kw in _DOMAIN_KEYWORDS)
    if not domain_hit and len(final_text) > 50:
        warnings.append(
            "Response may not be relevant to vendor digitalization. "
            "If this answer seems off-topic, please rephrase your question."
        )

    # 3. Financial/scheme topic → append verification reminder
    lower_query = query.lower()
    lower_resp = final_text.lower()
    financial_trigger = any(
        kw in lower_query or kw in lower_resp
        for kw in _FINANCIAL_KEYWORDS
    )
    verification_added = False
    if financial_trigger and VERIFICATION_REMINDER.strip() not in final_text:
        final_text += VERIFICATION_REMINDER
        modified = True
        verification_added = True

    status = "PASSED"
    if warnings:
        status = "PASSED WITH WARNINGS"
    if not response_text or len(response_text.strip()) < 5:
        status = "EMPTY RESPONSE"
        warnings.append("The model returned an empty or very short response. Please try again.")

    return {
        "passed": True,  # output guardrails are advisory — we show the modified text
        "modified": modified,
        "final_text": final_text,
        "warnings": warnings,
        "verification_added": verification_added,
        "status": status,
    }


# ---------------------------------------------------------------------------
# Combined pipeline helper
# ---------------------------------------------------------------------------

def run_guardrails(input_text: str, response_text: str = "") -> Dict:
    """
    Run both input and output guardrails and return a combined status report.

    Parameters
    ----------
    input_text    : raw user input before sending to LLM
    response_text : LLM response text (empty string if not yet generated)

    Returns
    -------
    dict:
        input_check  : dict from check_input()
        output_check : dict from check_output() (empty placeholders if no response)
        overall_ok   : bool — True if the full pipeline is safe to proceed
    """
    input_check = check_input(input_text)
    if response_text:
        output_check = check_output(response_text, query=input_text)
    else:
        output_check = {
            "passed": True,
            "modified": False,
            "final_text": "",
            "warnings": [],
            "verification_added": False,
            "status": "NOT CHECKED — no response yet",
        }

    overall_ok = input_check["passed"] and output_check["passed"]

    return {
        "input_check": input_check,
        "output_check": output_check,
        "overall_ok": overall_ok,
    }
