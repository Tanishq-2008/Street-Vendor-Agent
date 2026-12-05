"""
app.py
------
Street Vendor Digitalization Agent — Main Streamlit Application

IBM SkillsBuild × Edunet Foundation Internship Project
Powered by IBM watsonx.ai | Model: ibm/granite-4-h-small | Region: eu-de (Frankfurt)
"""

import streamlit as st
from dotenv import load_dotenv

# Load .env early so all modules pick up the variables
load_dotenv()

from watsonx_client import validate_config, generate_response, WATSONX_MODEL_ID, WATSONX_URL
from rag_engine import load_documents, run_rag_pipeline
from guardrails import check_input, check_output, run_guardrails

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Street Vendor Digitalization Agent",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — clean, accessible, mobile-friendly
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ---- Global ---- */
    body { font-family: 'Segoe UI', system-ui, sans-serif; }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] { background: #f7f8fa; }

    /* ---- Tabs ---- */
    .stTabs [data-baseweb="tab"] { font-size: 0.9rem; font-weight: 600; }

    /* ---- Status badges ---- */
    .badge-ok   { background:#dcfce7; color:#166534; padding:2px 10px; border-radius:12px; font-size:0.8rem; font-weight:600; }
    .badge-warn { background:#fef9c3; color:#854d0e; padding:2px 10px; border-radius:12px; font-size:0.8rem; font-weight:600; }
    .badge-fail { background:#fee2e2; color:#991b1b; padding:2px 10px; border-radius:12px; font-size:0.8rem; font-weight:600; }

    /* ---- RAG source card ---- */
    .source-card { background:#f0f4ff; border-left:4px solid #3b82d4; padding:10px 14px; border-radius:6px; margin-bottom:8px; font-size:0.85rem; }

    /* ---- Disclaimer box ---- */
    .disclaimer { background:#fff7ed; border:1px solid #fed7aa; border-radius:8px; padding:14px 18px; font-size:0.88rem; }

    /* ---- Footer ---- */
    .footer { text-align:center; color:#6b7280; font-size:0.78rem; margin-top:40px; padding-top:12px; border-top:1px solid #e5e7eb; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "documents" not in st.session_state:
    st.session_state.documents = None
if "last_rag_result" not in st.session_state:
    st.session_state.last_rag_result = None
if "last_guardrails" not in st.session_state:
    st.session_state.last_guardrails = None
# Holds a question submitted by an example button so the generation
# pipeline can process it on the rerun (st.chat_input is None on reruns).
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


@st.cache_resource(show_spinner="📂 Loading knowledge base…")
def _load_docs():
    return load_documents()


# ---------------------------------------------------------------------------
# Sidebar — Configuration & Status
# ---------------------------------------------------------------------------
with st.sidebar:
    # st.image(
    #     "https://upload.wikimedia.org/wikipedia/commons/5/51/IBM_logo.svg",
    #     width=80,
    # )
    st.title("🛒 Street Vendor\nDigitalization Agent")
    st.caption("Powered by IBM watsonx.ai")

    st.divider()

    # Config validation
    cfg = validate_config()
    if cfg["valid"]:
        st.success(f"✅ **Model ready**\n\n`{WATSONX_MODEL_ID}`\n\n`{WATSONX_URL}`")
    else:
        st.error(cfg["message"])
        st.info(
            "👉 Copy `.env.example` → `.env` and fill in your IBM Cloud credentials "
            "to enable AI responses."
        )

    st.divider()

    # Knowledge base status
    docs = _load_docs()
    st.session_state.documents = docs
    st.markdown("**📚 Knowledge Base**")
    for doc_id, doc in docs.items():
        icon = "✅" if doc.get("loaded") else "❌"
        st.caption(f"{icon} {doc['title']}")

    st.divider()
    st.markdown(
        "<div style='font-size:0.75rem; color:#6b7280;'>"
        "IBM SkillsBuild × Edunet Foundation<br>"
        "Internship Project — 2026"
        "</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------
st.markdown(
    "## 🛒 Street Vendor Digitalization Agent",
    help="An AI-powered assistant to help street vendors build digital visibility.",
)
st.caption(
    "Helping local vendors, hawkers, and micro-entrepreneurs go digital — "
    "UPI/QR payments, business profiles, MSME schemes & hyperlocal growth."
)

# Real-time data notice — always visible
st.info(
    "⚠️ **Real-Time / Live Data Notice:** This assistant uses a curated reference knowledge base. "
    "Government scheme details, merchant fees, app features, and credit policies can change. "
    "Always verify critical information with official portals or your local bank/CSC before "
    "making financial or business decisions.",
    icon="ℹ️",
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
(
    tab_chat,
    tab_profile,
    tab_rag,
    tab_guardrails,
    tab_ethics,
    tab_disclaimer,
    tab_references,
) = st.tabs([
    "💬 Chat Assistant",
    "📋 Vendor Profile Builder",
    "🔍 RAG Sources",
    "🛡️ Guardrails & Safety",
    "⚖️ AI Ethics & Governance",
    "⚠️ Disclaimer",
    "📚 References",
])

# ===========================================================================
# TAB 1 — Chat Assistant
# ===========================================================================
with tab_chat:
    st.markdown("### 💬 Ask the Vendor Digitalization Agent")
    st.markdown(
        "Type your question below — in English — about UPI setup, digital payments, "
        "MSME schemes, business profiles, pricing, or hyperlocal growth."
    )

    # ------------------------------------------------------------------
    # Core generation function — shared by chat_input AND example buttons
    # ------------------------------------------------------------------
    def _run_chat(question: str) -> None:
        """Run the full RAG → LLM → guardrails pipeline for one question."""
        input_check = check_input(question)
        st.session_state.last_guardrails = {"input_check": input_check}

        with st.chat_message("user"):
            st.markdown(question)
        st.session_state.chat_history.append({"role": "user", "content": question})

        if not input_check["passed"]:
            block_msg = (
                "🚫 **Your request could not be processed.**\n\n"
                + "\n".join(f"- {f}" for f in input_check["flags"])
            )
            with st.chat_message("assistant"):
                st.warning(block_msg)
            st.session_state.chat_history.append({"role": "assistant", "content": block_msg})
            return

        if input_check["warnings"]:
            st.warning(" | ".join(input_check["warnings"]))

        with st.chat_message("assistant"):
            with st.spinner("🔍 Retrieving context & generating response…"):
                rag_result = run_rag_pipeline(
                    question, documents=st.session_state.documents
                )
                st.session_state.last_rag_result = rag_result

                llm_result = generate_response(rag_result["prompt"])

                if llm_result["success"]:
                    raw_response = llm_result["text"]
                else:
                    raw_response = (
                        f"⚠️ Could not generate a response from IBM watsonx.ai.\n\n"
                        f"**Error:** {llm_result['text']}\n\n"
                        "Please check your `.env` configuration and ensure your "
                        "IBM Cloud API key and Project ID are correct."
                    )

                output_check = check_output(raw_response, query=question)
                st.session_state.last_guardrails["output_check"] = output_check
                final_response = output_check["final_text"]

                st.markdown(final_response)

                if rag_result["source_names"]:
                    st.caption(
                        "📚 Sources: " + " · ".join(rag_result["source_names"])
                    )

        st.session_state.chat_history.append(
            {"role": "assistant", "content": final_response}
        )

    # ------------------------------------------------------------------
    # Replay history (messages already answered in previous runs)
    # ------------------------------------------------------------------
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ------------------------------------------------------------------
    # Process a question from an example button (set on previous rerun)
    # ------------------------------------------------------------------
    if st.session_state.pending_question:
        question_to_process = st.session_state.pending_question
        st.session_state.pending_question = None   # clear BEFORE generating
        _run_chat(question_to_process)

    # ------------------------------------------------------------------
    # Process a question typed into the chat input widget
    # ------------------------------------------------------------------
    user_input = st.chat_input(
        "e.g. How do I set up a UPI QR code for my vegetable stall?",
    )
    if user_input:
        _run_chat(user_input)

    # ------------------------------------------------------------------
    # Quick example prompts
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("**💡 Try these example questions:**")
    examples = [
        "How do I set up a UPI QR code for my vegetable stall?",
        "What is PM SVANidhi and am I eligible?",
        "How can I get customers to find my stall online?",
        "What is Udyam Registration and what are the benefits?",
        "How should I price my street food to make a profit?",
        "What is a sound box and how does it help my stall?",
    ]
    cols = st.columns(2)
    for i, ex in enumerate(examples):
        if cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
            # Store in pending_question — generation runs at the TOP of this
            # tab block on the rerun, before st.chat_input is evaluated.
            st.session_state.pending_question = ex
            st.rerun()

    if st.session_state.chat_history:
        if st.button("🗑️ Clear conversation", type="secondary"):
            st.session_state.chat_history = []
            st.session_state.last_rag_result = None
            st.session_state.last_guardrails = None
            st.session_state.pending_question = None
            st.rerun()


# ===========================================================================
# TAB 2 — Vendor Profile Builder
# ===========================================================================
with tab_profile:
    st.markdown("### 📋 Vendor Profile Builder")
    st.markdown(
        "Fill in your vendor details below and click **Generate Profile & Guidance** "
        "to receive a structured digital business profile and personalized recommendations."
    )

    with st.form("vendor_profile_form"):
        col1, col2 = st.columns(2)

        with col1:
            vendor_name = st.text_input(
                "🏷️ Vendor / Business Name",
                placeholder="e.g. Ram's Fresh Fruit Corner",
            )
            product_service = st.text_input(
                "🛍️ Product / Service Offered",
                placeholder="e.g. Seasonal fruits, cut fruit cups, fresh juices",
            )
            location = st.text_input(
                "📍 Location / Area",
                placeholder="e.g. Near Camp Bus Stand, Pune",
            )

        with col2:
            operating_hours = st.text_input(
                "🕐 Operating Hours",
                placeholder="e.g. Monday–Saturday, 7 AM – 7 PM",
            )
            goal = st.selectbox(
                "🎯 Primary Goal",
                options=[
                    "UPI / QR Payment Setup",
                    "Build a Digital Business Profile",
                    "Pricing & Promotional Ideas",
                    "MSME / Credit Scheme Awareness",
                    "All of the above",
                ],
            )
            additional_context = st.text_area(
                "📝 Additional Context (optional)",
                placeholder="e.g. I have a smartphone but no QR code yet. I sell mostly to office workers.",
                height=90,
            )

        submitted = st.form_submit_button(
            "🚀 Generate Profile & Guidance", type="primary", use_container_width=True
        )

    if submitted:
        # Assemble the profile query
        parts = []
        if vendor_name:
            parts.append(f"Vendor/Business Name: {vendor_name}")
        if product_service:
            parts.append(f"Product/Service: {product_service}")
        if location:
            parts.append(f"Location: {location}")
        if operating_hours:
            parts.append(f"Operating Hours: {operating_hours}")
        parts.append(f"Primary Goal: {goal}")
        if additional_context:
            parts.append(f"Additional Context: {additional_context}")

        if len(parts) < 2:
            st.warning("⚠️ Please fill in at least your product/service and location.")
        else:
            profile_query = (
                "Please generate a structured digital business profile and "
                "step-by-step guidance for the following vendor:\n\n"
                + "\n".join(parts)
                + "\n\nInclude: a formatted business profile card, "
                "specific actionable recommendations for their stated goal, "
                "and relevant MSME/digital scheme pointers."
            )

            # Guardrail check
            input_check = check_input(profile_query)
            st.session_state.last_guardrails = {"input_check": input_check}

            if not input_check["passed"]:
                st.error("Input validation failed: " + " | ".join(input_check["flags"]))
            else:
                with st.spinner("⚙️ Generating your vendor profile and guidance…"):
                    rag_result = run_rag_pipeline(
                        profile_query, documents=st.session_state.documents
                    )
                    st.session_state.last_rag_result = rag_result

                    llm_result = generate_response(rag_result["prompt"])

                    if llm_result["success"]:
                        raw_response = llm_result["text"]
                    else:
                        raw_response = (
                            f"⚠️ Could not generate response.\n\n**Error:** {llm_result['text']}"
                        )

                    output_check = check_output(raw_response, query=profile_query)
                    st.session_state.last_guardrails["output_check"] = output_check
                    final_response = output_check["final_text"]

                st.success("✅ Profile & guidance generated!")
                st.markdown("---")
                st.markdown(final_response)

                if rag_result["source_names"]:
                    st.info("📚 **Sources used:** " + " · ".join(rag_result["source_names"]))

                # Add to chat history
                st.session_state.chat_history.append(
                    {"role": "user", "content": profile_query}
                )
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": final_response}
                )


# ===========================================================================
# TAB 3 — RAG Sources Inspector
# ===========================================================================
with tab_rag:
    st.markdown("### 🔍 RAG Source Inspector")
    st.markdown(
        "This panel shows which reference documents and passages were retrieved "
        "to ground the AI's last response. This supports **transparency** and "
        "allows you to verify the assistant's information."
    )

    rag_result = st.session_state.last_rag_result

    if rag_result is None:
        st.info("💡 Ask a question in the **Chat Assistant** or **Profile Builder** tab to see retrieved sources here.")
    else:
        st.markdown(f"**Query:** `{rag_result['query'][:200]}`")
        st.markdown(
            f"**Sources retrieved:** {len(rag_result['retrieved_chunks'])} chunk(s) from "
            + (", ".join(f"`{s}`" for s in rag_result["source_names"]) if rag_result["source_names"] else "_none_")
        )
        st.divider()

        if rag_result["retrieved_chunks"]:
            for i, chunk in enumerate(rag_result["retrieved_chunks"], 1):
                with st.expander(
                    f"📄 Chunk {i} — {chunk['doc_title']}  (score: {chunk['score']})",
                    expanded=(i == 1),
                ):
                    st.caption(f"File: `{chunk['filename']}` | Doc ID: `{chunk['doc_id']}`")
                    st.text(chunk["chunk"][:800] + ("…" if len(chunk["chunk"]) > 800 else ""))
        else:
            st.warning("No relevant chunks retrieved for this query. The LLM responded without grounded context.")

        st.divider()
        st.markdown("**📚 All Loaded Knowledge Base Documents**")
        docs = st.session_state.documents or {}
        for doc_id, doc in docs.items():
            status = "✅ Loaded" if doc.get("loaded") else "❌ File not found"
            chunks_count = len(doc.get("chunks", []))
            st.markdown(
                f"<div class='source-card'>"
                f"<strong>{doc['title']}</strong> &nbsp; <code>{doc['filename']}</code><br>"
                f"{status} · {chunks_count} chunks · {doc.get('description', '')}"
                f"</div>",
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 4 — Guardrails & Safety Status
# ===========================================================================
with tab_guardrails:
    st.markdown("### 🛡️ Guardrails & Safety Status")
    st.markdown(
        "Every interaction passes through **input** and **output** guardrail layers. "
        "This panel shows the status of the most recent check."
    )

    gr = st.session_state.last_guardrails

    if gr is None:
        st.info("💡 Submit a query to see guardrail status here.")
    else:
        # Input guardrail
        ic = gr.get("input_check", {})
        st.markdown("#### Input Guardrails")
        col_a, col_b, col_c = st.columns(3)

        status_color_map = {
            "PASSED": "badge-ok",
            "PASSED WITH WARNINGS": "badge-warn",
        }
        ic_badge = status_color_map.get(ic.get("status", ""), "badge-fail")
        col_a.markdown(
            f"**Overall:** <span class='{ic_badge}'>{ic.get('status','—')}</span>",
            unsafe_allow_html=True,
        )
        col_b.markdown(f"**Blocked:** `{ic.get('blocked', False)}`")
        col_c.markdown(f"**PII detected:** `{', '.join(ic.get('pii_detected', [])) or 'None'}`")

        if ic.get("flags"):
            for f in ic["flags"]:
                st.error(f"🚫 {f}")
        if ic.get("warnings"):
            for w in ic["warnings"]:
                st.warning(f"⚠️ {w}")
        if not ic.get("flags") and not ic.get("warnings"):
            st.success("✅ No input issues detected.")

        st.divider()

        # Output guardrail
        oc = gr.get("output_check", {})
        st.markdown("#### Output Guardrails")
        col_d, col_e, col_f = st.columns(3)
        oc_badge = status_color_map.get(oc.get("status", ""), "badge-ok")
        col_d.markdown(
            f"**Overall:** <span class='{oc_badge}'>{oc.get('status','—')}</span>",
            unsafe_allow_html=True,
        )
        col_e.markdown(f"**Modified:** `{oc.get('modified', False)}`")
        col_f.markdown(f"**Verification added:** `{oc.get('verification_added', False)}`")

        if oc.get("warnings"):
            for w in oc["warnings"]:
                st.warning(f"⚠️ {w}")
        if not oc.get("warnings"):
            st.success("✅ No output issues detected.")

    st.divider()
    st.markdown("#### Guardrail Architecture Summary")
    with st.expander("📐 How guardrails work in this application", expanded=False):
        st.markdown(
            """
**Input Guardrails** (run before the LLM sees any text):

| Check | Action |
|---|---|
| Empty / too short input | Block with friendly message |
| Input exceeds 2,000 characters | Block with truncation note |
| Prompt injection patterns | Block, log flag |
| Off-topic or harmful keywords | Block, log flag |
| Sensitive PII detected | Warn user, still allow (advisory) |

**Output Guardrails** (run on every LLM response):

| Check | Action |
|---|---|
| Fabricated guarantees / approvals | Soft-replace text, add warning |
| Response lacks domain relevance | Advisory warning shown |
| Financial/scheme topic detected | Auto-append verification reminder |
| Empty/very short response | Warning shown |
            """
        )


# ===========================================================================
# TAB 5 — AI Ethics & Governance
# ===========================================================================
with tab_ethics:
    st.markdown("### ⚖️ AI Ethics & Governance Framework")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
#### 🤝 Fairness & Inclusivity
- Designed specifically for **micro-entrepreneurs, street vendors, and hawkers** — a 
  segment often underserved by digital tools.
- Responses are in plain English; no jargon that could exclude low-literacy users.
- Covers vendors from diverse sectors: food, produce, clothing, crafts, services.
- No assumptions about vendor's education level or digital literacy in prompts.

#### 🔍 Transparency
- Every AI response shows the **RAG sources** used to ground the answer.
- The **Guardrails & Safety** tab exposes every check performed on each interaction.
- Model identity, region, and version are displayed in the sidebar and status tab.
- The system makes no pretense of being human or a government representative.

#### 🔒 Privacy Protection
- **No PII is hardcoded** anywhere in the application.
- Secrets (API keys, project IDs) are loaded exclusively from environment variables.
- PII detection warns users before sensitive data is sent to the LLM.
- UPI PINs, bank account numbers, and government IDs are explicitly flagged.
- `.env` is excluded from version control via `.gitignore`.
            """
        )

    with col2:
        st.markdown(
            """
#### 🧑‍💼 Human-in-the-Loop
- The assistant provides **guidance and information**, not binding decisions.
- All financial and scheme guidance is explicitly framed as educational.
- Verification reminders are automatically appended to financial responses.
- Users are always directed to official portals and human advisors for final decisions.

#### 🏛️ Governance Framework

| Governance Dimension | Configuration |
|---|---|
| **LLM Model** | `ibm/granite-4-h-small` |
| **Service Region** | Frankfurt (eu-de) |
| **Service URL** | `https://eu-de.ml.cloud.ibm.com` |
| **Secret Management** | Environment variables via `.env` / python-dotenv |
| **Generation Mode** | Deterministic (temperature 0.3, top_p 0.9) |
| **Input Max Length** | 2,000 characters |
| **Output Token Limit** | 1,024 tokens |
| **Audit Visibility** | Guardrail status and RAG sources shown in UI |
| **Operational Boundary** | Vendor digitalization only |

#### 📋 Operational Boundaries
This assistant is **scoped exclusively** to:
- UPI/QR payment setup and merchant onboarding
- Digital business profile creation
- Hyperlocal discovery and growth strategies
- MSME scheme awareness (not application processing)
- Digital credit readiness education

It will **not** respond to: off-topic queries, harmful requests, prompt injection 
attempts, or requests for guaranteed financial/legal outcomes.
            """
        )


# ===========================================================================
# TAB 6 — Disclaimer
# ===========================================================================
with tab_disclaimer:
    st.markdown("### ⚠️ Disclaimer")
    st.markdown(
        """
<div class="disclaimer">

<h4>📢 Important — Please Read</h4>

<p>The <strong>Street Vendor Digitalization Agent</strong> is an AI-powered educational and
informational tool developed as part of the <strong>IBM SkillsBuild × Edunet Foundation
Internship Programme</strong>.</p>

<h5>What This Application Is</h5>
<ul>
  <li>A <strong>starter reference</strong> and guidance tool to help street vendors and
      micro-entrepreneurs understand digital payment options, MSME schemes, and
      hyperlocal growth strategies.</li>
  <li>Built on a <strong>curated knowledge base</strong> of reference documents authored
      at a point in time for educational purposes.</li>
  <li>Powered by <strong>IBM watsonx.ai</strong> (ibm/granite-4-h-small) using
      Retrieval-Augmented Generation (RAG) to ground responses in reference documents.</li>
</ul>

<h5>What This Application Is NOT</h5>
<ul>
  <li>❌ Not a <strong>real-time data feed</strong> — scheme guidelines, loan limits,
      merchant fees, and app features change over time.</li>
  <li>❌ Not a <strong>government portal</strong> or official representative of any
      ministry, bank, or payment provider.</li>
  <li>❌ Not a <strong>financial, legal, or tax advisor</strong>.</li>
  <li>❌ Not a <strong>loan or scheme application processor</strong> — no applications
      are submitted through this tool.</li>
  <li>❌ Does not <strong>guarantee eligibility, approval, loan disbursal</strong>, or
      any specific financial outcome.</li>
</ul>

<h5>Your Responsibilities as a User</h5>
<ul>
  <li>✅ <strong>Verify all information</strong> with official government portals
      (e.g., udyamregistration.gov.in, pmsvanidhiyojana.gov.in) before acting.</li>
  <li>✅ <strong>Consult your bank</strong>, a Common Service Centre (CSC), or a
      registered financial advisor for scheme applications and credit decisions.</li>
  <li>✅ <strong>Never share</strong> UPI PINs, bank passwords, Aadhaar OTPs, or other
      sensitive credentials with any AI assistant or unverified agent.</li>
  <li>✅ <strong>Use this tool as a starting point</strong> for research — not as the
      final authority on any business or financial decision.</li>
</ul>

<p><em>By using this application, you acknowledge that the developers, IBM, and Edunet
Foundation bear no liability for business or financial decisions made based on AI-generated
content from this tool.</em></p>

</div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# TAB 7 — References
# ===========================================================================
with tab_references:
    st.markdown("### 📚 References & Acknowledgements")
    st.markdown(
        """
This application was built using the following technologies and reference categories.
Only verified, official sources are cited below. No unverified or invented URLs are listed.

---

#### 🤖 AI & Cloud Platform

| Reference | Description |
|---|---|
| [IBM watsonx.ai Documentation](https://www.ibm.com/docs/en/watsonx) | Official docs for IBM watsonx.ai platform, Foundation Models API, and project setup |
| [IBM Granite Model Family](https://www.ibm.com/granite) | IBM Granite LLM series — model capabilities, usage, and research |
| [ibm-watsonx-ai Python SDK](https://ibm.github.io/watsonx-ai-python-sdk/) | Python client library for IBM watsonx.ai — ModelInference, Credentials, APIClient |
| [IBM Cloud IAM Documentation](https://cloud.ibm.com/docs/account?topic=account-iamoverview) | IBM Cloud Identity and Access Management — API key creation and management |

---

#### 🖥️ Application Framework

| Reference | Description |
|---|---|
| [Streamlit Documentation](https://docs.streamlit.io/) | Official Streamlit docs — components, layout, chat input, session state |
| [python-dotenv](https://pypi.org/project/python-dotenv/) | Environment variable management for Python projects |

---

#### 📖 Knowledge Base Reference Categories

The starter knowledge base documents (`data/*.md`) were authored using publicly available
educational and informational material from the following **categories of official sources**.
Specific portal URLs are listed in the documents themselves.

| Category | Official Source Category |
|---|---|
| MSME / Udyam Registration | Ministry of Micro, Small & Medium Enterprises (MSME), Government of India |
| PM SVANidhi Scheme | Ministry of Housing and Urban Affairs, Government of India |
| Pradhan Mantri Mudra Yojana | Ministry of Finance / MUDRA, Government of India |
| UPI / Digital Payments | National Payments Corporation of India (NPCI), Reserve Bank of India (RBI) |
| WhatsApp Business | Meta for Developers / WhatsApp Business documentation |
| Google Business Profile | Google Business support documentation |
| ONDC | Open Network for Digital Commerce (ONDC) official communications |

> **Note:** The knowledge base documents are educational summaries. They do not reproduce
> copyrighted text verbatim. All referenced portals and schemes are real and publicly known;
> current details must always be verified on the respective official portals.

---

#### 🎓 Internship Programme

| Programme | IBM SkillsBuild by Edunet Foundation |
|---|---|
| Technology Partner | IBM |
| Programme Focus | Agentic AI Application Development |
| Infrastructure | IBM watsonx.ai, IBM Cloud (Frankfurt / eu-de region) |
        """
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    "<div class='footer'>"
    "Street Vendor Digitalization Agent · IBM SkillsBuild × Edunet Foundation Internship · "
    "Built with IBM watsonx.ai (ibm/granite-4-h-small) & Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
