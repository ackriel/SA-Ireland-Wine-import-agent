# SA Wine → Ireland Market-Entry Agent

An agentic AI assistant (powered by Google's **Gemma** model) that checks whether a South African
wine is ready for the Irish market: it reads the label photo, checks it against EU and Irish rules
using RAG, and works out the Irish shelf price including excise, VAT and minimum unit pricing.
It can also compare the Republic of Ireland with Northern Ireland (UK duty and VAT, no minimum
unit price, no Irish health warnings) and check a whole CSV of wines at once in batch mode.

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

## Run the app

```bash
streamlit run wine_agent.py
```
Your browser opens the interface. Upload front/back label photos (or pick a test wine),
enter prices, and click **Run agent**. Tick **Also compare with Northern Ireland** for the
side-by-side comparison. The **Batch mode** tab takes a CSV in the same format as
`data/test_wines.csv` and returns one summary table (rule checks and prices, no Gemma calls).

**Wine database.** After you approve a report, click **Save to wine database**. The wine
is added to `data/wine_database.csv` (or updated, if the same producer, wine and vintage
is already there) with an id such as DB001, the verdicts, prices, reviewer and date.
In **Batch mode**, choose **Use my wine database** to pick saved wines for one overall
summary, or download the whole database as a CSV. The database file is git-ignored
because it holds commercial data; `data/wine_database_example.csv` shows its columns.

Command-line tests:
```bash
python test_rag.py        # RAG search only
python test_tools.py      # rule checks and pricing on the 6 test wines (no API key needed)
python test_agent.py W2   # full agent on a test wine
python test_agent.py W2 --ni   # full agent, including the Northern Ireland comparison
```

## Project layout

| Path | What it is |
|---|---|
| `wine_agent.py` | The full agent + Streamlit interface (the submitted file) |
| `test_setup.py`, `test_rag.py`, `test_tools.py`, `test_agent.py` | Step-by-step tests |
| `data/test_wines.csv` | Six fictional test wines covering edge cases |
| `data/wine_database_example.csv` | Empty wine database showing the columns (the real one is created on first save) |
| `knowledge_base/` | Regulation summaries used for RAG |
| `sample_labels/` | Photos of wine labels for testing |
