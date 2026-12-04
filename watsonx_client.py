"""
watsonx_client.py
-----------------
IBM watsonx.ai integration for the Street Vendor Digitalization Agent.

Model  : ibm/granite-4-h-small
Region : Frankfurt (eu-de) — https://eu-de.ml.cloud.ibm.com
Auth   : IBM Cloud IAM API Key + Project ID loaded from environment variables.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration — loaded from environment variables
# ---------------------------------------------------------------------------
WATSONX_API_KEY   = os.getenv("WATSONX_API_KEY", "")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID", "")
WATSONX_URL       = os.getenv("WATSONX_URL", "https://eu-de.ml.cloud.ibm.com")
WATSONX_MODEL_ID  = os.getenv("WATSONX_MODEL_ID", "ibm/granite-4-h-small")

# Safe generation parameters — deterministic defaults
_GENERATION_PARAMS = {
    "max_new_tokens": 2048,
    "min_new_tokens": 50,
    "temperature": 0.3,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
    # NOTE: "###" intentionally removed — Granite uses ### for Markdown subheadings,
    # keeping it as a stop sequence caused generation to halt after the first heading.
    "stop_sequences": ["<|endoftext|>", "<|end_of_text|>"],
}


def validate_config() -> dict:
    """
    Validate that all required environment variables are present.

    Returns
    -------
    dict with keys:
        valid   : bool   — True if all required vars are set
        missing : list   — names of missing variables
        message : str    — human-readable status message
    """
    missing = []
    if not WATSONX_API_KEY:
        missing.append("WATSONX_API_KEY")
    if not WATSONX_PROJECT_ID:
        missing.append("WATSONX_PROJECT_ID")
    if not WATSONX_URL:
        missing.append("WATSONX_URL")

    if missing:
        return {
            "valid": False,
            "missing": missing,
            "message": (
                f"❌ Missing environment variable(s): {', '.join(missing)}. "
                "Copy .env.example to .env and fill in your IBM Cloud credentials."
            ),
        }
    return {
        "valid": True,
        "missing": [],
        "message": (
            f"[OK] IBM watsonx.ai configured | model: {WATSONX_MODEL_ID} | "
            f"region: {WATSONX_URL}"
        ),
    }


def _build_client():
    """Lazily instantiate the IBM watsonx.ai ModelInference client."""
    try:
        from ibm_watsonx_ai import APIClient, Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference

        credentials = Credentials(
            url=WATSONX_URL,
            api_key=WATSONX_API_KEY,
        )
        client = APIClient(credentials=credentials)
        model = ModelInference(
            model_id=WATSONX_MODEL_ID,
            api_client=client,
            project_id=WATSONX_PROJECT_ID,
            params=_GENERATION_PARAMS,
        )
        return model, None
    except ImportError as exc:
        return None, f"ibm-watsonx-ai package not installed: {exc}"
    except Exception as exc:
        return None, f"Failed to initialise watsonx.ai client: {exc}"


def generate_response(prompt: str) -> dict:
    """
    Send a prompt to ibm/granite-4-h-small and return the generated text.

    Parameters
    ----------
    prompt : str
        The fully assembled prompt (system instruction + RAG context + user query).

    Returns
    -------
    dict with keys:
        success : bool
        text    : str  — generated text or error message
        model   : str  — model identifier used
        region  : str  — service URL used
    """
    cfg = validate_config()
    if not cfg["valid"]:
        return {
            "success": False,
            "text": cfg["message"],
            "model": WATSONX_MODEL_ID,
            "region": WATSONX_URL,
        }

    model, error = _build_client()
    if error:
        return {
            "success": False,
            "text": f"Client initialisation error: {error}",
            "model": WATSONX_MODEL_ID,
            "region": WATSONX_URL,
        }

    try:
        response = model.generate_text(prompt=prompt)

        # The SDK may return a plain str OR a dict like:
        # {"results": [{"generated_text": "...", "stop_reason": "..."}]}
        if isinstance(response, str):
            generated = response
        elif isinstance(response, dict):
            # Extract from results array if present
            results = response.get("results", [])
            if results and isinstance(results[0], dict):
                generated = results[0].get("generated_text", "")
                stop_reason = results[0].get("stop_reason", "")
                # Warn if the model stopped due to max_tokens rather than natural end
                if stop_reason == "max_tokens":
                    generated = generated + "\n\n*(Response reached the token limit — please ask a more focused question for a complete answer.)*"
            else:
                generated = str(response)
        else:
            generated = str(response)

        return {
            "success": True,
            "text": generated.strip(),
            "model": WATSONX_MODEL_ID,
            "region": WATSONX_URL,
        }
    except Exception as exc:
        return {
            "success": False,
            "text": f"Generation error: {exc}",
            "model": WATSONX_MODEL_ID,
            "region": WATSONX_URL,
        }
