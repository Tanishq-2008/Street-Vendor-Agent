"""
rag_engine.py
-------------
Retrieval-Augmented Generation (RAG) pipeline for the Street Vendor
Digitalization Agent.

Strategy: keyword/TF-IDF-style lightweight retrieval over curated Markdown
documents stored in data/. No external vector database dependency — keeping
the stack simple and reproducible for the internship context.

Documents loaded:
  data/msme_schemes_overview.md        — MSME / credit schemes reference
  data/upi_qr_onboarding.md            — UPI & QR payment onboarding guide
  data/hyperlocal_growth_playbook.md   — Hyperlocal growth, pricing & promotions
"""

import os
import re
import math
from pathlib import Path
from typing import List, Dict, Tuple

# ---------------------------------------------------------------------------
# Document registry — relative to this file's parent directory
# ---------------------------------------------------------------------------
_DATA_DIR = Path(__file__).parent / "data"

DOCUMENT_REGISTRY: List[Dict] = [
    {
        "id": "msme_schemes",
        "filename": "msme_schemes_overview.md",
        "title": "MSME Schemes & Digital Credit Readiness",
        "description": "Udyam Registration, PM SVANidhi, Mudra Loan, CGTMSE, credit readiness checklist.",
        "topic_keywords": [
            "msme", "udyam", "registration", "loan", "credit", "pmsvandhi", "svandhi",
            "mudra", "pmmy", "scheme", "subsidy", "government", "eligibility",
            "cgtmse", "standup", "india", "fund", "borrow", "lend", "bank",
            "collateral", "repay", "licence", "certificate", "ministry",
        ],
    },
    {
        "id": "upi_qr",
        "filename": "upi_qr_onboarding.md",
        "title": "UPI & QR Code Payment Onboarding Guide",
        "description": "Setting up UPI payments, QR codes, merchant apps, security best practices.",
        "topic_keywords": [
            "upi", "qr", "payment", "phonepay", "phonpe", "gpay", "google pay",
            "paytm", "bhim", "bharat", "neft", "imps", "wallet", "digital",
            "scan", "merchant", "setup", "settle", "account", "bank", "transfer",
            "soundbox", "speaker", "kyc", "pin", "vpa", "virtual", "address",
            "transaction", "receive", "send", "pay", "cashback", "mdr",
        ],
    },
    {
        "id": "hyperlocal",
        "filename": "hyperlocal_growth_playbook.md",
        "title": "Hyperlocal Growth Playbook",
        "description": "Digital business profiles, Google Maps, WhatsApp Business, pricing, promotions.",
        "topic_keywords": [
            "hyperlocal", "local", "discovery", "profile", "google", "maps",
            "whatsapp", "business", "instagram", "facebook", "social", "media",
            "promotion", "marketing", "price", "pricing", "bundle", "discount",
            "festival", "seasonal", "customer", "loyalty", "review", "rating",
            "ondc", "swiggy", "zomato", "justdial", "indiamart", "online",
            "visibility", "stall", "vendor", "hawker", "street", "sell",
        ],
    },
]


# ---------------------------------------------------------------------------
# Document loader
# ---------------------------------------------------------------------------

def load_documents() -> Dict[str, Dict]:
    """
    Load all registered Markdown documents from data/.

    Returns
    -------
    dict mapping document id → { title, filename, content, chunks }
    """
    loaded: Dict[str, Dict] = {}
    for doc_meta in DOCUMENT_REGISTRY:
        filepath = _DATA_DIR / doc_meta["filename"]
        if not filepath.exists():
            loaded[doc_meta["id"]] = {
                **doc_meta,
                "content": "",
                "chunks": [],
                "loaded": False,
            }
            continue
        content = filepath.read_text(encoding="utf-8")
        chunks = _chunk_document(content)  # uses defaults: chunk_size=300, overlap=40
        loaded[doc_meta["id"]] = {
            **doc_meta,
            "content": content,
            "chunks": chunks,
            "loaded": True,
        }
    return loaded


def _chunk_document(text: str, chunk_size: int = 300, overlap: int = 40) -> List[str]:
    """
    Split a document into overlapping word-based chunks.

    chunk_size reduced from 600→300 words: each chunk is ~400 tokens.
    With top_k=3 chunks the total context stays under ~1,200 tokens,
    leaving ample room in the model's context window for a full answer.

    Parameters
    ----------
    text       : full document text
    chunk_size : target words per chunk (300 ≈ ~400 tokens)
    overlap    : words shared between consecutive chunks
    """
    words = text.split()
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


# ---------------------------------------------------------------------------
# Retrieval — keyword-overlap scoring (no external vector DB required)
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    """Lowercase, strip punctuation, return word tokens."""
    return re.findall(r"\b[a-z]{2,}\b", text.lower())


def _score_chunk(query_tokens: List[str], chunk: str) -> float:
    """
    Simple TF-overlap score between query tokens and a chunk.
    Returns the fraction of unique query tokens found in the chunk.
    """
    chunk_tokens = set(_tokenize(chunk))
    if not chunk_tokens:
        return 0.0
    hits = sum(1 for t in query_tokens if t in chunk_tokens)
    # Normalise by log of chunk length to avoid rewarding very long chunks
    length_penalty = math.log(max(len(chunk_tokens), 10))
    return hits / length_penalty


def retrieve(
    query: str,
    documents: Dict[str, Dict],
    top_k_chunks: int = 3,
    top_k_docs: int = 2,
) -> List[Dict]:
    """
    Retrieve the most relevant document chunks for a given query.

    Parameters
    ----------
    query        : user's question or vendor profile description
    documents    : output of load_documents()
    top_k_chunks : maximum total chunks to return
    top_k_docs   : maximum number of distinct documents to source from

    Returns
    -------
    List of dicts: { doc_id, doc_title, filename, chunk, score }
    sorted by descending relevance score.
    """
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    scored: List[Tuple[float, str, str, str, str]] = []  # score, doc_id, title, filename, chunk

    for doc_id, doc in documents.items():
        if not doc.get("loaded"):
            continue
        for chunk in doc["chunks"]:
            score = _score_chunk(query_tokens, chunk)
            if score > 0:
                scored.append((score, doc_id, doc["title"], doc["filename"], chunk))

    # Sort by score descending
    scored.sort(key=lambda x: x[0], reverse=True)

    # Enforce doc diversity — cap contributions per document
    doc_counts: Dict[str, int] = {}
    results: List[Dict] = []
    max_per_doc = max(1, top_k_chunks // top_k_docs)

    for score, doc_id, title, filename, chunk in scored:
        if len(results) >= top_k_chunks:
            break
        doc_counts.setdefault(doc_id, 0)
        if doc_counts[doc_id] >= max_per_doc:
            continue
        doc_counts[doc_id] += 1
        results.append(
            {
                "doc_id": doc_id,
                "doc_title": title,
                "filename": filename,
                "chunk": chunk,
                "score": round(score, 4),
            }
        )

    return results


# ---------------------------------------------------------------------------
# Prompt builder — assembles system + context + user query into final prompt
#
# Uses IBM Granite's native chat template so the model knows exactly where
# to start generating and does not confuse context for its own output.
# Format: <|system|> … <|user|> … <|assistant|>
# ---------------------------------------------------------------------------

# Concise system instruction — kept short to maximise generation budget.
_SYSTEM_INSTRUCTION = (
    "You are the Street Vendor Digitalization Agent, a helpful AI assistant for "
    "street vendors and micro-entrepreneurs in India. Help them with UPI/QR payment "
    "setup, digital business profiles, MSME schemes, and hyperlocal growth. "
    "Use the reference context provided. Be clear, practical, and use simple English. "
    "Use headings and bullet points to structure your answer. "
    "Never fabricate loan amounts, scheme guarantees, or approval outcomes. "
    "For financial topics, remind users to verify with official portals."
)


def build_prompt(query: str, retrieved_chunks: List[Dict]) -> Tuple[str, List[str]]:
    """
    Assemble the full LLM prompt using IBM Granite's chat template format.

    Format:
        <|system|>\\n{system}\\n
        <|user|>\\n{context + question}\\n
        <|assistant|>\\n

    Parameters
    ----------
    query            : user's question or assembled vendor profile query
    retrieved_chunks : output of retrieve()

    Returns
    -------
    Tuple of (full_prompt: str, source_names: List[str])
    """
    if retrieved_chunks:
        context_parts = []
        for item in retrieved_chunks:
            # Truncate each chunk to 250 words to keep total prompt compact
            words = item["chunk"].split()
            snippet = " ".join(words[:250])
            context_parts.append(f"[{item['doc_title']}]\n{snippet}")
        context_str = "\n\n".join(context_parts)
        source_names = list({item["doc_title"] for item in retrieved_chunks})
    else:
        context_str = "No reference context available."
        source_names = []

    user_message = (
        f"Reference information:\n{context_str}\n\n"
        f"Question: {query}"
    )

    # IBM Granite chat template
    full_prompt = (
        f"<|system|>\n{_SYSTEM_INSTRUCTION}\n"
        f"<|user|>\n{user_message}\n"
        f"<|assistant|>\n"
    )
    return full_prompt, source_names


# ---------------------------------------------------------------------------
# Top-level convenience function
# ---------------------------------------------------------------------------

def run_rag_pipeline(
    query: str, documents: Dict[str, Dict] | None = None
) -> Dict:
    """
    Full RAG pipeline: retrieve → build prompt → return artefacts.

    Parameters
    ----------
    query     : vendor's question or assembled profile description
    documents : pre-loaded documents dict (pass to avoid re-loading on every call)

    Returns
    -------
    dict:
        prompt          : str   — full assembled LLM prompt
        retrieved_chunks: list  — retrieved RAG chunks with metadata
        source_names    : list  — unique source document titles
        query           : str   — original query
    """
    if documents is None:
        documents = load_documents()

    retrieved = retrieve(query, documents)
    prompt, source_names = build_prompt(query, retrieved)

    return {
        "prompt": prompt,
        "retrieved_chunks": retrieved,
        "source_names": source_names,
        "query": query,
    }
