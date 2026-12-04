# 🛒 Street Vendor Digitalization Agent

> **IBM SkillsBuild × Edunet Foundation Internship Project**
> Agentic AI Application powered by **IBM watsonx.ai** | Model: `ibm/granite-4-h-small` | Region: Frankfurt (`eu-de`)

---

## 📌 Overview

The **Street Vendor Digitalization Agent** is a production-ready, RAG-powered Agentic AI assistant built with **Python** and **Streamlit**. It helps local street vendors, hawkers, and micro-entrepreneurs across India build digital visibility by providing:

- 🏷️ **Structured Digital Business Profiles** — formatted vendor cards ready for Google Maps, WhatsApp Business, and social media
- 📱 **UPI/QR Payment Setup Guidance** — step-by-step onboarding for PhonePe, GPay, Paytm, and BHIM
- 🗺️ **Hyperlocal Discovery & Growth** — Google Business Profile, WhatsApp Business, pricing strategies, and promotional ideas
- 🏛️ **MSME Scheme Awareness** — Udyam Registration, PM SVANidhi, Mudra Loan (PMMY), and digital credit readiness
- 🛡️ **Built-in Guardrails & Ethics** — input/output guardrails, PII detection, prompt-injection blocking, and transparency

> ⚠️ **Real-Time Data Notice:** This assistant uses a curated reference knowledge base. Government scheme details, merchant fees, and app features change over time. Always verify with official portals or your local bank/CSC.

---

## 🏗️ Architecture Overview

```
┌────────────────────────────────────────────────────────────────┐
│                        app.py (Streamlit UI)                   │
│  ┌──────────────┐  ┌─────────────┐  ┌────────────────────────┐│
│  │ Chat Assistant│  │Profile Build│  │ RAG / Guardrails / Ethics││
│  └──────┬───────┘  └──────┬──────┘  └────────────────────────┘│
│         └─────────────────┴──────────────────────┐             │
│                            ▼                      │             │
│  ┌────────────────────────────────────────────┐  │             │
│  │            guardrails.py                   │  │             │
│  │  Input: injection, PII, length, off-topic  │  │             │
│  │  Output: fabrication, relevance, reminders │  │             │
│  └─────────────────────┬──────────────────────┘  │             │
│                         ▼                         │             │
│  ┌────────────────────────────────────────────┐  │             │
│  │              rag_engine.py                 │  │             │
│  │  Load data/*.md → chunk → retrieve → prompt│  │             │
│  └─────────────────────┬──────────────────────┘  │             │
│                         ▼                         │             │
│  ┌────────────────────────────────────────────┐  │             │
│  │           watsonx_client.py                │  │             │
│  │  IBM watsonx.ai / ibm/granite-4-h-small    │  │             │
│  │  Region: https://eu-de.ml.cloud.ibm.com    │  │             │
│  └────────────────────────────────────────────┘  │             │
└────────────────────────────────────────────────────────────────┘

Knowledge Base (data/):
  ├── msme_schemes_overview.md        MSME, PM SVANidhi, Mudra Loan
  ├── upi_qr_onboarding.md           UPI setup, QR codes, security
  └── hyperlocal_growth_playbook.md  Google Maps, WhatsApp, pricing
```

---

## 📁 Project Structure

```
street-vendor-agent/
├── app.py                          # Main Streamlit application
├── watsonx_client.py               # IBM watsonx.ai LLM client
├── rag_engine.py                   # RAG pipeline (loader + retriever + prompt builder)
├── guardrails.py                   # Input & output guardrails
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── .env                            # Your local secrets (NOT committed)
├── .gitignore                      # Excludes .env and other sensitive files
├── README.md                       # This file
└── data/
    ├── msme_schemes_overview.md    # MSME schemes & credit readiness reference
    ├── upi_qr_onboarding.md        # UPI & QR payment onboarding guide
    └── hyperlocal_growth_playbook.md  # Hyperlocal growth playbook
```

---

## 🚀 Setup & Installation

### Prerequisites

- Python 3.10 or higher
- An **IBM Cloud account** with access to **IBM watsonx.ai**
- An IBM Cloud **API Key** (IAM)
- An IBM **watsonx.ai Project ID**
- Internet access to `https://eu-de.ml.cloud.ibm.com` (Frankfurt region)

---

### Step 1 — Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/street-vendor-agent.git
cd street-vendor-agent
```

---

### Step 2 — Create a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Step 4 — Configure Environment Variables

Copy the example file and fill in your credentials:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
notepad .env
```

**macOS / Linux:**
```bash
cp .env.example .env
nano .env  # or vim .env
```

Edit `.env` with your values:

```env
WATSONX_API_KEY=your_actual_ibm_cloud_api_key
WATSONX_PROJECT_ID=your_watsonx_project_id
WATSONX_URL=https://eu-de.ml.cloud.ibm.com
WATSONX_MODEL_ID=ibm/granite-4-h-small
```

#### How to Get Your IBM Cloud Credentials

| Credential | How to Obtain |
|---|---|
| `WATSONX_API_KEY` | IBM Cloud Console → **Manage** → **Access (IAM)** → **API keys** → **Create** |
| `WATSONX_PROJECT_ID` | IBM watsonx.ai → Your Project → **Manage** tab → **General** → copy **Project ID** |
| `WATSONX_URL` | Use `https://eu-de.ml.cloud.ibm.com` for Frankfurt (eu-de) region |
| `WATSONX_MODEL_ID` | Use `ibm/granite-4-h-small` (default; already set in `.env.example`) |

> ⚠️ **Never commit your `.env` file.** It is listed in `.gitignore` to prevent accidental exposure.

---

### Step 5 — Run the Application

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 🛡️ Guardrails & Safety

### Input Guardrails

| Check | Description | Action |
|---|---|---|
| Empty / too short | Input under 3 characters | Blocked |
| Too long | Over 2,000 characters | Blocked |
| Prompt injection | Jailbreak / instruction-override patterns | Blocked |
| Off-topic / harmful | Weapons, drugs, illegal content, etc. | Blocked |
| PII detection | Phone numbers, bank accounts, UPI IDs, Aadhaar, PAN | Warning (advisory) |

### Output Guardrails

| Check | Description | Action |
|---|---|---|
| Fabricated guarantees | "Guaranteed approval", "100% certain" | Text replaced + warning |
| Domain relevance | Response lacks vendor-domain keywords | Advisory warning |
| Financial topics | Loan / scheme content detected | Verification reminder auto-appended |
| Empty response | Model returns blank text | Warning shown |

---

## ⚖️ AI Ethics & Governance

| Principle | Implementation |
|---|---|
| **Fairness & Inclusivity** | Specifically designed for underserved micro-entrepreneurs |
| **Transparency** | RAG sources and guardrail status visible in every response |
| **Privacy** | No PII hardcoded; secrets in environment variables only |
| **Human-in-the-Loop** | All guidance is advisory; users directed to official sources |
| **Deterministic Generation** | Temperature 0.3, top_p 0.9 for consistent, safe outputs |
| **Auditability** | Model ID, region, and guardrail checks displayed in UI |

---

## ⚠️ Disclaimer

**The Street Vendor Digitalization Agent is for informational and educational support only.**

- It does **not** guarantee real-time data accuracy for government schemes, loan limits, or merchant fees.
- It does **not** process actual loan or scheme applications.
- It does **not** guarantee eligibility, credit approval, or financial outcomes.
- Users **must** verify all information with official government portals, banks, or payment providers before making financial or business decisions.
- The developers, IBM, and Edunet Foundation bear no liability for decisions made based on AI-generated content from this tool.

---

## 📚 References

| Reference | Description |
|---|---|
| [IBM watsonx.ai Documentation](https://www.ibm.com/docs/en/watsonx) | IBM watsonx.ai platform, Foundation Models API |
| [IBM Granite Model Family](https://www.ibm.com/granite) | ibm/granite-4-h-small model details |
| [ibm-watsonx-ai Python SDK](https://ibm.github.io/watsonx-ai-python-sdk/) | Python SDK reference |
| [IBM Cloud IAM](https://cloud.ibm.com/docs/account?topic=account-iamoverview) | API key creation and management |
| [Streamlit Documentation](https://docs.streamlit.io/) | Streamlit framework reference |
| [python-dotenv](https://pypi.org/project/python-dotenv/) | Environment variable management |
| Ministry of MSME, Govt. of India | Udyam Registration, scheme details |
| Ministry of Housing & Urban Affairs, Govt. of India | PM SVANidhi scheme |
| NPCI (npci.org.in) | UPI standards and documentation |
| Reserve Bank of India (rbi.org.in) | Payment system regulations |

---

## 🌐 GitHub & Deployment Notes

### Push to GitHub

```bash
git init
git add .
git commit -m "feat: Street Vendor Digitalization Agent — IBM watsonx.ai RAG app"
git remote add origin https://github.com/YOUR_USERNAME/street-vendor-agent.git
git push -u origin main
```

> ✅ `.env` is excluded by `.gitignore` — your secrets will NOT be pushed.
> ✅ `.env.example` IS committed as a template for collaborators.

### Deploy on Streamlit Community Cloud

1. Push to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and connect your repo.
3. Add your secrets in **App Settings → Secrets** (Streamlit's secrets manager):

```toml
WATSONX_API_KEY = "your_key_here"
WATSONX_PROJECT_ID = "your_project_id"
WATSONX_URL = "https://eu-de.ml.cloud.ibm.com"
WATSONX_MODEL_ID = "ibm/granite-4-h-small"
```

4. Set the main file path to `app.py` and deploy.

### Deploy on IBM Code Engine / Other Cloud

Set the same four environment variables as container environment variables or secrets.
No other configuration is required — the app reads from `os.getenv()` via `python-dotenv`.

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| `Missing environment variable(s)` | Copy `.env.example` to `.env` and fill in credentials |
| `Client initialisation error` | Verify `WATSONX_URL` is `https://eu-de.ml.cloud.ibm.com` |
| `Generation error: 401` | Check `WATSONX_API_KEY` is valid and not expired |
| `Generation error: 404` | Check `WATSONX_PROJECT_ID` is correct and model is available in your region |
| Knowledge base shows ❌ | Ensure `data/` folder exists with the three `.md` files |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` in your virtual environment |

---

*IBM SkillsBuild × Edunet Foundation — Agentic AI Internship, 2026*
