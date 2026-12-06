# SA Wine → Ireland Market-Entry Agent

An agentic AI assistant (powered by Google's **Gemma** model) that checks whether a South African
wine is ready for the Irish market: it reads the label photo, checks it against EU and Irish rules
using RAG, and works out the Irish shelf price including excise, VAT and minimum unit pricing.

## Setup (VS Code)

1. Clone the repo and open the folder in VS Code.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows:  .venv\Scripts\activate      Mac/Linux:  source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Get a free API key at https://aistudio.google.com/apikey
4. Copy `.env.example` to `.env` and paste your key in. (`.env` is git-ignored.)
5. Test the connection:
   ```bash
   python test_setup.py sample_labels/<your-photo>.jpg
   ```

## Project layout

| Path | What it is |
|---|---|
| `wine_agent.py` | The full agent + Streamlit interface (the submitted file) — coming in later steps |
| `test_setup.py` | Step 1 connection test |
| `knowledge_base/` | Regulation summaries used for RAG |
| `sample_labels/` | Photos of wine labels for testing |
