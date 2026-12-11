"""
===============================================================================
 SA Wine -> Ireland Market-Entry Agent
===============================================================================
An agentic AI assistant that helps a South African winery decide whether a wine
is ready to be sold in Ireland. Powered by Google's Gemma model.

What the finished agent will do:
  1. Read a photo of the wine label (Gemma vision).
  2. Retrieve the relevant EU and Irish rules from a knowledge base (RAG).
  3. Call tools to check the label and calculate the Irish shelf price
     (excise, VAT, minimum unit pricing).
  4. Produce a compliance report that cites the rule behind every finding.

How to run (from the project folder, with the virtual environment active):
    streamlit run wine_agent.py          <- the user interface (added in Step 6)
    python test_rag.py "your question"   <- test the RAG search on its own
    python test_tools.py                 <- test the tools on the 6 test wines
    python test_agent.py W2              <- run the full agent on a test wine

API KEY: this file never contains a real key. Put your key in a file called
.env as:  GEMINI_API_KEY=YOUR_API_KEY_HERE   (see .env.example)

File layout (sections are added step by step):
  Section 1  Configuration
  Section 2  Gemma client with retry and model fallback
  Section 3  Knowledge base: loading and chunking documents
  Section 4  RAG retrieval: semantic search (embeddings) + keyword fallback
  Section 5  Agent tools: label reading, compliance checks, tax and pricing
  Section 6  Agent loop and safeguards
  Section 7  Streamlit user interface

  How to test the agent:
1. Clone the repo and open the folder in VS Code: https://github.com/ackriel/SA-Ireland-Wine-import-agent.git
2. Create a virtual environment and install dependencies:
      python -m venv .venv
      # Windows:  .venv\Scripts\activate      Mac/Linux:  source .venv/bin/activate
      pip install -r requirements.txt
3. Get a free API key at https://aistudio.google.com/apikey
4. Copy .env.example to .env and paste your key in. (.env is git-ignored.)
5. Test the connection:
python test_setup.py sample_labels/<your-photo>.jpg
===============================================================================
"""

import csv
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Literal, Optional

import numpy as np
try:                               # optional: lets the uploader read iPhone HEIC photos
    from pillow_heif import register_heif_opener
    from PIL import Image
    register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field, ValidationError


# =============================================================================
# SECTION 1: CONFIGURATION
# =============================================================================
# All settings live here so they are easy to find and change.

PROJECT_DIR = Path(__file__).parent
KNOWLEDGE_BASE_DIR = PROJECT_DIR / "knowledge_base"   # regulation documents (.md)
INDEX_CACHE_FILE = PROJECT_DIR / ".rag_index.json"    # saved embeddings (git-ignored)

# Gemma models served through the Gemini API, in order of preference.
# If one is overloaded we automatically fall back to the next one.
GEMMA_MODELS = ["gemma-4-31b-it", "gemma-4-26b-a4b-it", "gemma-3-27b-it"]
# The agent loop needs native tool calling, which the Gemma 4 models support.
AGENT_MODELS = ["gemma-4-31b-it", "gemma-4-26b-a4b-it"]
MAX_AGENT_STEPS = 12          # hard limit on tool calls, so the agent can never loop forever
BORDERLINE_SCORE = 0.72       # RAG results below this get a second "does this answer it?" check

# Embedding model used to turn text into vectors for semantic search.
# Gemma generates the answers; this smaller model only measures text similarity.
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768

TOP_K_RESULTS = 4             # how many knowledge-base passages to retrieve
MIN_RELEVANCE_SCORE = 0.65    # tuned on test questions: relevant >= 0.67, off-topic (Japan) 0.64
RETRY_WAITS_SECONDS = [5, 15, 30]   # wait longer after each "server busy" reply (backoff)


# =============================================================================
# SECTION 2: GEMMA CLIENT WITH RETRY AND MODEL FALLBACK
# =============================================================================
# Google's servers sometimes return "503 high demand". Instead of crashing, we
# retry and then fall back to another Gemma model. This makes the agent robust.

def get_client() -> genai.Client | None:
    """Create a Gemini API client using the key in .env. Returns None if no key."""
    load_dotenv(PROJECT_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key.startswith("PASTE_YOUR"):
        return None
    return genai.Client(api_key=api_key)


def call_gemma(client: genai.Client, contents, config: types.GenerateContentConfig | None = None,
               models: list[str] = GEMMA_MODELS):
    """
    Send a request to Gemma. Returns (response, model_id_that_answered).
    Tries each model in GEMMA_MODELS, retrying busy models before moving on.
    Raises RuntimeError if every model fails, so the caller can tell the user.
    """
    last_error = None
    for model_id in models:
        for wait in RETRY_WAITS_SECONDS:
            try:
                response = client.models.generate_content(
                    model=model_id, contents=contents, config=config
                )
                return response, model_id  # also report which model answered
            except errors.ServerError as e:      # 5xx: server busy -> wait and retry
                last_error = e
                time.sleep(wait)
            except errors.ClientError as e:      # 4xx: model unavailable -> next model
                last_error = e
                break
    raise RuntimeError(f"All Gemma models failed. Last error: {last_error}")


# =============================================================================
# SECTION 3: KNOWLEDGE BASE - LOADING AND CHUNKING DOCUMENTS
# =============================================================================
# Each .md file in knowledge_base/ has a small header (between --- lines) with
# its title, jurisdiction, official source and the date it was last verified.
# We split every document into "chunks" at each "## " heading, so that search
# returns a focused passage rather than a whole document.

@dataclass
class Chunk:
    """One searchable passage from the knowledge base, with its citation details."""
    chunk_id: str        # e.g. "01_irish_minimum_unit_pricing#2"
    doc_title: str
    section: str
    source: str          # official source URL(s) - used for citations
    last_verified: str
    text: str            # the passage itself (title + section + body)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Split a document into its header fields (dict) and its body text."""
    meta = {}
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, flags=re.DOTALL)
    if not match:
        return meta, raw
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, match.group(2)


def load_knowledge_base(folder: Path = KNOWLEDGE_BASE_DIR) -> list[Chunk]:
    """Read every .md file in the knowledge base and split it into chunks."""
    chunks = []
    for path in sorted(folder.glob("*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        title = meta.get("title", path.stem)
        # Split at level-2 headings ("## ..."); text before the first one is the intro.
        parts = re.split(r"\n(?=## )", body.strip())
        for i, part in enumerate(parts):
            heading_match = re.match(r"^##\s+(.*)", part)
            section = heading_match.group(1).strip() if heading_match else "Overview"
            clean = re.sub(r"^#+\s*", "", part, flags=re.MULTILINE).strip()
            if len(clean) < 40:          # skip near-empty fragments
                continue
            chunks.append(Chunk(
                chunk_id=f"{path.stem}#{i}",
                doc_title=title,
                section=section,
                source=meta.get("source", "unknown"),
                last_verified=meta.get("last_verified", "unknown"),
                text=f"{title} - {section}\n{clean}",
            ))
    return chunks


# =============================================================================
# SECTION 4: RAG RETRIEVAL
# =============================================================================
# Primary method: SEMANTIC search. Each chunk is turned into a vector (embedding);
# the question is embedded too, and we return the chunks whose vectors point in
# the most similar direction (cosine similarity). This finds relevant rules even
# when the wording differs (e.g. "tax on bubbly" -> "sparkling wine excise").
#
# Fallback method: KEYWORD search (BM25). If the embedding API is unavailable,
# we still return results based on shared words. The agent is told which method
# was used, so it can be more cautious with keyword results.

class KnowledgeRetriever:
    """Finds the knowledge-base passages most relevant to a question."""

    def __init__(self, client: genai.Client | None, chunks: list[Chunk] | None = None):
        self.client = client
        self.chunks = chunks if chunks is not None else load_knowledge_base()
        self.vectors = None              # numpy matrix, one row per chunk
        self._build_keyword_index()
        if client is not None:
            try:
                self.vectors = self._load_or_build_embeddings()
            except Exception as e:       # API down -> keyword search still works
                print(f"[RAG] Embeddings unavailable, using keyword search: {e}")

    # ---------- semantic search (embeddings) ----------

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        """Embed a list of texts and return unit-length vectors (one row each)."""
        result = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type, output_dimensionality=EMBEDDING_DIMENSIONS
            ),
        )
        matrix = np.array([e.values for e in result.embeddings], dtype=np.float32)
        # Normalise so that a dot product equals cosine similarity.
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def _load_or_build_embeddings(self) -> np.ndarray:
        """
        Embedding costs an API call, so we save the vectors to .rag_index.json.
        A fingerprint of the documents tells us when the cache is out of date
        (e.g. after you edit a document), and then we rebuild it.
        """
        fingerprint = hashlib.sha256(
            "".join(c.chunk_id + c.text for c in self.chunks).encode()
        ).hexdigest()
        if INDEX_CACHE_FILE.exists():
            cached = json.loads(INDEX_CACHE_FILE.read_text())
            if cached.get("fingerprint") == fingerprint and cached.get("model") == EMBEDDING_MODEL:
                return np.array(cached["vectors"], dtype=np.float32)
        vectors = self._embed([c.text for c in self.chunks], task_type="RETRIEVAL_DOCUMENT")
        INDEX_CACHE_FILE.write_text(json.dumps({
            "fingerprint": fingerprint, "model": EMBEDDING_MODEL, "vectors": vectors.tolist(),
        }))
        return vectors

    # ---------- keyword search (BM25 fallback) ----------

    STOPWORDS = set(
        "a an the is are was be to of in on for and or by with at as it this that what "
        "which how much many does do can i my we our you your from into than per must "
        "need needs there their any all if when".split()
    )

    @classmethod
    def _tokenise(cls, text: str) -> list[str]:
        """Lower-case words, ignoring very common words that carry no meaning."""
        return [w for w in re.findall(r"[a-z0-9%]+", text.lower()) if w not in cls.STOPWORDS]

    def _build_keyword_index(self) -> None:
        """Pre-compute word counts for BM25, a standard keyword-ranking formula."""
        self.doc_tokens = [Counter(self._tokenise(c.text)) for c in self.chunks]
        self.doc_lengths = [sum(t.values()) for t in self.doc_tokens]
        self.avg_length = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        doc_freq = Counter(word for tokens in self.doc_tokens for word in tokens)
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in doc_freq.items()}

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        for word in self._tokenise(query):
            if word not in self.idf:
                continue
            for i, tokens in enumerate(self.doc_tokens):
                tf = tokens.get(word, 0)
                if tf:
                    norm = k1 * (1 - b + b * self.doc_lengths[i] / self.avg_length)
                    scores[i] += self.idf[word] * tf * (k1 + 1) / (tf + norm)
        # Squash to 0-1 so scores are comparable with cosine similarity.
        return scores / (scores.max() or 1.0)

    # ---------- public search method ----------

    def search(self, query: str, top_k: int = TOP_K_RESULTS) -> dict:
        """
        Return the top_k most relevant passages for a question, with citations.
        Passages scoring below MIN_RELEVANCE_SCORE are dropped, so that the agent
        can say "the knowledge base does not cover this" instead of guessing.
        """
        method = "semantic"
        scores = None
        if self.vectors is not None:
            try:
                query_vector = self._embed([query], task_type="RETRIEVAL_QUERY")[0]
                scores = self.vectors @ query_vector
            except Exception:
                scores = None
        if scores is None:
            method = "keyword"
            scores = self._bm25_scores(query)

        ranked = np.argsort(scores)[::-1][:top_k]
        threshold = MIN_RELEVANCE_SCORE if method == "semantic" else 0.2
        results = []
        for i in ranked:
            if scores[i] < threshold:
                continue
            chunk = asdict(self.chunks[i])
            chunk["score"] = round(float(scores[i]), 3)
            results.append(chunk)
        return {
            "query": query,
            "method": method,
            # Keyword search cannot judge meaning, so its results are lower confidence.
            "confidence": "high" if method == "semantic" else "low (keyword fallback)",
            "results": results,
            "found_relevant_rules": bool(results),
        }


# =============================================================================
# SECTION 5: AGENT TOOLS
# =============================================================================
# The agent (Gemma) decides WHICH tools to call, but the tools themselves are
# plain, deterministic Python. This is a key anti-hallucination design choice:
# every number (tax, price) and every pass/fail verdict comes from code that
# follows the rules in the knowledge base, never from the language model.
# Each result names the knowledge-base document it is based on, for citation.

# ---- Tax and pricing constants (sources: knowledge_base documents 01, 02, 03, 08, 10) ----
MUP_EUR_PER_GRAM = 0.10            # doc 01: minimum unit price, EUR per gram of alcohol
ETHANOL_DENSITY = 0.789            # doc 01: grams per ml of pure alcohol
VAT_RATE = 0.23                    # doc 03: Irish standard VAT rate
EXCISE_EUR_PER_HL = {              # doc 02: Irish Alcohol Products Tax on wine
    "low_abv": 141.57,             # still or sparkling, <= 5.5% vol
    "still": 424.84,               # still, > 5.5% and <= 15% vol
    "still_over_15": 616.45,       # still, > 15% vol (incl. fortified)
    "sparkling": 849.68,           # sparkling, > 5.5% vol
}
MFN_CUSTOMS_EUR_PER_LITRE = 0.14   # doc 08: approx. EU duty if EPA quota is used up (estimate)
HEALTH_LABELS_MANDATORY_FROM = date(2028, 9, 3)   # doc 04
INGREDIENT_RULES_FIRST_VINTAGE = 2024              # doc 06

# ---- Northern Ireland constants (sources: knowledge_base documents 11 and 12) ----
UK_DUTY_GBP_PER_LITRE_ALCOHOL = {  # doc 11: UK Alcohol Duty on wine from 1 Feb 2026, per litre of pure alcohol
    "up_to_1.2": 0.00,
    "1.3_to_below_3.5": 9.96,
    "3.5_to_below_8.5": 26.61,
    "8.5_to_22": 30.62,
    "above_22": 33.99,
}
UK_DUTY_UPRATING = (date(2027, 2, 1), 0.0455)   # doc 11: all rates rise 4.55% from 1 Feb 2027
UK_VAT_RATE = 0.20                 # doc 11: UK standard VAT rate, applies in NI
UK_MFN_CUSTOMS_GBP_PER_LITRE = 0.10   # doc 12: UK tariff GBP 10/hl if the UK quota is used up

# Default commercial assumptions (doc 10). These are NOT law and can be changed in the UI.
DEFAULT_ZAR_PER_EUR = 20.0         # exchange rate assumption - update to the current rate
DEFAULT_GBP_PER_EUR = 0.87         # exchange rate assumption for Northern Ireland prices
DEFAULT_FREIGHT_EUR_PER_750ML = 0.35
DEFAULT_IMPORTER_MARGIN = 0.25     # 25% on landed cost
DEFAULT_RETAILER_MARGIN = 0.30     # 30% on importer's price


class LabelData(BaseModel):
    """
    Structured facts read from a wine label. Every field is Optional: None means
    "could not be read", which the checks report as UNKNOWN instead of guessing.
    """
    producer: Optional[str] = None
    wine_name: Optional[str] = None
    style: Optional[Literal["still", "sparkling", "fortified"]] = None
    category_term: Optional[str] = None          # e.g. "Wine", "Cap Classique"
    cultivar: Optional[str] = None
    vintage: Optional[int] = Field(default=None, ge=1900, le=2100)
    abv_percent: Optional[float] = Field(default=None, ge=0, le=25)
    volume_ml: Optional[int] = Field(default=None, gt=0, le=20000)
    origin_statement: Optional[str] = None        # e.g. "Wine of South Africa"
    has_sulphites_statement: Optional[bool] = None
    has_energy_value: Optional[bool] = None
    has_ingredients_list: Optional[bool] = None
    has_ingredients_qr: Optional[bool] = None
    has_importer: Optional[bool] = None
    has_lot_number: Optional[bool] = None
    has_sugar_term: Optional[bool] = None         # only relevant for sparkling wine
    has_health_warnings: Optional[bool] = None
    label_language: Optional[str] = None          # main language of mandatory text
    image_quality: Optional[Literal["good", "poor", "unreadable"]] = None


# ---------- Tool 1: read the label photo with Gemma vision ----------

LABEL_READING_PROMPT = """You are reading a wine label photo for a compliance check.
Return ONLY a JSON object with exactly these keys:
producer, wine_name, style ("still"|"sparkling"|"fortified"), category_term, cultivar,
vintage (integer), abv_percent (number), volume_ml (integer), origin_statement,
has_sulphites_statement, has_energy_value, has_ingredients_list, has_ingredients_qr,
has_importer, has_lot_number, has_sugar_term, has_health_warnings (booleans),
label_language, image_quality ("good"|"poor"|"unreadable").

STRICT RULES:
- Only report what is clearly visible. If you cannot read a field, use null. Never guess.
- A boolean is true only if you can see it, false only if the label is clearly
  readable and the item is absent, otherwise null.
- Convert volumes to ml (75 cl -> 750). Report ABV as a number (13.5% vol -> 13.5).
- category_term: copy the words on the label that state what kind of wine product
  this is, e.g. "Wine", "Wine of South Africa", "Wine of Origin Western Cape",
  "Méthode Cap Classique", "Quality sparkling wine". Any phrase that contains the
  word "Wine" describing the product counts. Look at the back label too.
"""

# Phrases that state the EU category "wine" on South African labels (doc 05).
# Checked in code so the result does not depend on how the model reads the photo.
CATEGORY_WORD_PATTERN = re.compile(r"\bwine\b|\bcap classique\b|\bsparkling\b", re.IGNORECASE)


def find_category_statement(label: "LabelData") -> str | None:
    """
    Return the label text that states the wine category, or None if there is none.
    Uses the model's category_term first. If that is empty, falls back to the
    origin statement: on SA labels "Wine of South Africa" / "Wine of Origin ..."
    already contains the category word "Wine", so the category is stated.
    """
    for text in (label.category_term, label.origin_statement):
        if text and CATEGORY_WORD_PATTERN.search(text):
            return text.strip()
    return label.category_term or None



def read_wine_label(client: genai.Client, images: list[tuple[bytes, str]]) -> dict:
    """
    TOOL: Extract label facts from one or more photos (e.g. front and back label)
    using Gemma's vision ability. `images` is a list of (image_bytes, mime_type).
    The JSON answer is validated against LabelData; invalid answers are retried
    once and then rejected, so malformed model output never reaches the checks.
    """
    image_parts = [types.Part.from_bytes(data=data, mime_type=mime) for data, mime in images]
    last_problem = ""
    for _ in range(2):
        prompt = LABEL_READING_PROMPT + (f"\nYour previous answer was invalid: {last_problem}" if last_problem else "")
        # temperature 0 = the same photo gives the same reading every run
        response, model_used = call_gemma(client, [*image_parts, prompt],
                                          config=types.GenerateContentConfig(temperature=0))
        raw = response.text or ""
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)   # tolerate ```json fences
        try:
            data = LabelData.model_validate_json(match.group(0) if match else raw)
            unreadable = [k for k, v in data.model_dump().items() if v is None]
            return {"ok": True, "label": data.model_dump(), "unreadable_fields": unreadable,
                    "model_used": model_used}
        except ValidationError as e:
            last_problem = str(e)[:300]
    return {"ok": False, "error": "Label could not be read reliably. Please ask a human "
                                  "to check the photo or enter the details manually."}


# ---------- Tool 2: minimum unit pricing ----------

def calculate_minimum_unit_price(volume_ml: float, abv_percent: float) -> dict:
    """TOOL: Irish legal minimum shelf price for a bottle (doc 01)."""
    grams = volume_ml * (abv_percent / 100) * ETHANOL_DENSITY
    return {
        "grams_of_alcohol": round(grams, 2),
        "minimum_price_eur": round(grams * MUP_EUR_PER_GRAM, 2),
        "source_doc": "01_irish_minimum_unit_pricing",
    }


# ---------- Tool 3: excise duty ----------

def calculate_excise_duty(style: str, abv_percent: float, volume_ml: float) -> dict:
    """TOOL: Irish excise duty for one bottle, choosing the correct band (doc 02)."""
    if abv_percent <= 5.5:
        band = "low_abv"
    elif style == "sparkling":
        band = "sparkling"
    elif abv_percent > 15:
        band = "still_over_15"
    else:
        band = "still"
    rate = EXCISE_EUR_PER_HL[band]
    return {
        "band": band,
        "rate_eur_per_hectolitre": rate,
        "duty_eur": round(rate * volume_ml / 100_000, 2),   # 1 hectolitre = 100,000 ml
        "source_doc": "02_irish_excise_duty_wine",
    }


# ---------- Tool 4: shelf price build-up (and reverse calculation) ----------

def calculate_shelf_price(
    ex_cellar_zar: float, style: str, abv_percent: float, volume_ml: float = 750,
    zar_per_eur: float = DEFAULT_ZAR_PER_EUR, within_epa_quota: bool = True,
    importer_margin: float = DEFAULT_IMPORTER_MARGIN, retailer_margin: float = DEFAULT_RETAILER_MARGIN,
    freight_eur_per_750ml: float = DEFAULT_FREIGHT_EUR_PER_750ML,
) -> dict:
    """
    TOOL: Build the expected Irish shelf price from the South African cellar price,
    step by step (doc 10), then compare it with the legal minimum (doc 01).
    """
    steps = {}
    steps["ex_cellar_eur"] = ex_cellar_zar / zar_per_eur
    steps["freight_insurance_eur"] = freight_eur_per_750ml * volume_ml / 750
    steps["customs_duty_eur"] = 0.0 if within_epa_quota else MFN_CUSTOMS_EUR_PER_LITRE * volume_ml / 1000
    steps["excise_duty_eur"] = calculate_excise_duty(style, abv_percent, volume_ml)["duty_eur"]
    landed = sum(steps.values())
    steps["importer_margin_eur"] = landed * importer_margin
    importer_price = landed + steps["importer_margin_eur"]
    steps["retailer_margin_eur"] = importer_price * retailer_margin
    net_retail = importer_price + steps["retailer_margin_eur"]
    steps["vat_eur"] = net_retail * VAT_RATE
    shelf = net_retail + steps["vat_eur"]

    mup = calculate_minimum_unit_price(volume_ml, abv_percent)
    return {
        "breakdown_eur": {k: round(v, 2) for k, v in steps.items()},
        "estimated_shelf_price_eur": round(shelf, 2),
        "minimum_legal_price_eur": mup["minimum_price_eur"],
        "below_minimum_price": shelf < mup["minimum_price_eur"],
        "assumptions": {
            "zar_per_eur": zar_per_eur, "within_epa_quota": within_epa_quota,
            "importer_margin": importer_margin, "retailer_margin": retailer_margin,
            "freight_eur_per_750ml": freight_eur_per_750ml,
        },
        "note": "Margins, freight and exchange rate are assumptions (doc 10), not law.",
        "source_docs": ["10_irish_landed_cost_model", "02_irish_excise_duty_wine",
                        "03_irish_vat_alcohol", "01_irish_minimum_unit_pricing"],
    }


def calculate_max_ex_cellar_price(
    target_shelf_price_eur: float, style: str, abv_percent: float, volume_ml: float = 750,
    zar_per_eur: float = DEFAULT_ZAR_PER_EUR, within_epa_quota: bool = True,
    importer_margin: float = DEFAULT_IMPORTER_MARGIN, retailer_margin: float = DEFAULT_RETAILER_MARGIN,
    freight_eur_per_750ml: float = DEFAULT_FREIGHT_EUR_PER_750ML,
) -> dict:
    """
    TOOL: Work BACKWARDS from a target Irish shelf price to the highest cellar price
    the winery can charge (doc 10, "Reverse calculation"). Also checks the target
    against the legal minimum price.
    """
    mup = calculate_minimum_unit_price(volume_ml, abv_percent)
    net_retail = target_shelf_price_eur / (1 + VAT_RATE)
    importer_price = net_retail / (1 + retailer_margin)
    landed = importer_price / (1 + importer_margin)
    fixed_costs = (
        freight_eur_per_750ml * volume_ml / 750
        + (0.0 if within_epa_quota else MFN_CUSTOMS_EUR_PER_LITRE * volume_ml / 1000)
        + calculate_excise_duty(style, abv_percent, volume_ml)["duty_eur"]
    )
    max_eur = landed - fixed_costs
    return {
        "target_shelf_price_eur": target_shelf_price_eur,
        "target_below_minimum_price": target_shelf_price_eur < mup["minimum_price_eur"],
        "minimum_legal_price_eur": mup["minimum_price_eur"],
        "max_ex_cellar_eur": round(max_eur, 2),
        "max_ex_cellar_zar": round(max_eur * zar_per_eur, 2),
        "viable": max_eur > 0 and target_shelf_price_eur >= mup["minimum_price_eur"],
        "note": "Margins, freight and exchange rate are assumptions (doc 10), not law.",
        "source_docs": ["10_irish_landed_cost_model", "01_irish_minimum_unit_pricing"],
    }


# ---------- Tool 5: label compliance checks ----------

def _finding(rule: str, status: str, detail: str, source_doc: str) -> dict:
    """One line of the compliance report. status: PASS, FAIL, ADVISORY or UNKNOWN."""
    return {"rule": rule, "status": status, "detail": detail, "source_doc": source_doc}


def check_label_compliance(label: dict, check_date: date | None = None) -> dict:
    """
    TOOL: Run fixed rule checks on the label facts (docs 04-07).
    Missing (None) facts give UNKNOWN, so a human checks them rather than the
    agent assuming a pass or fail.
    """
    today = check_date or date.today()
    L = LabelData.model_validate(label)
    findings = []

    def presence(rule, value, doc, fail_msg, pass_msg="Present on label."):
        if value is None:
            findings.append(_finding(rule, "UNKNOWN", "Could not be read - human check needed.", doc))
        elif value:
            findings.append(_finding(rule, "PASS", pass_msg, doc))
        else:
            findings.append(_finding(rule, "FAIL", fail_msg, doc))

    doc05 = "05_eu_wine_label_mandatory_particulars"
    category = find_category_statement(L)
    presence("Category of wine stated", category and True, doc05,
             "No category term such as 'Wine' found.",
             f"Stated as '{category}'." if category else "Present on label.")
    presence("Alcoholic strength (% vol)", L.abv_percent is not None or None, doc05,
             "Alcoholic strength not shown.", f"{L.abv_percent}% vol shown.")
    presence("Nominal volume", L.volume_ml is not None or None, doc05,
             "Volume not shown.", f"{L.volume_ml} ml shown.")
    presence("Provenance (e.g. 'Wine of South Africa')", L.origin_statement and True, doc05,
             "No country of origin statement found.")
    presence("Importer name and address", L.has_importer, doc05,
             "Imported wines must name the EU importer. Can be added with an Irish sticker.")
    presence("Lot number", L.has_lot_number, doc05, "No lot/batch number found.")
    if L.style == "sparkling":
        presence("Sugar content term (e.g. 'Brut')", L.has_sugar_term, doc05,
                 "Sparkling wine must state a sugar term such as 'Brut'.")

    # Language: mandatory text must be understood by Irish consumers (English or Irish).
    if L.label_language is None:
        findings.append(_finding("Label language", "UNKNOWN", "Language not determined.", doc05))
    elif L.label_language.strip().lower() in {"english", "irish", "en", "ga"}:
        findings.append(_finding("Label language", "PASS", f"Mandatory text in {L.label_language}.", doc05))
    else:
        findings.append(_finding("Label language", "FAIL",
                                 f"Mandatory text in {L.label_language}; English is needed for Ireland.", doc05))

    presence("Allergen statement ('Contains sulphites')", L.has_sulphites_statement,
             "07_eu_allergens_sulphites",
             "Almost all wines exceed 10 mg/l SO2 and must state 'Contains sulphites'.")

    # Ingredients / nutrition (doc 06) only apply from the 2024 vintage onwards.
    doc06 = "06_eu_ingredients_nutrition_elabel"
    if L.vintage is not None and L.vintage < INGREDIENT_RULES_FIRST_VINTAGE:
        findings.append(_finding("Energy value and ingredients", "ADVISORY",
                                 f"Vintage {L.vintage} predates the Dec 2023 rules; recommended for future vintages.", doc06))
    else:
        presence("Energy value on physical label", L.has_energy_value, doc06,
                 "Energy value (kJ/kcal) must be printed on the bottle.")
        has_ingredients = None
        if L.has_ingredients_list or L.has_ingredients_qr:
            has_ingredients = True
        elif L.has_ingredients_list is False and L.has_ingredients_qr is False:
            has_ingredients = False
        presence("Ingredients list or 'Ingredients' QR e-label", has_ingredients, doc06,
                 "No ingredients list or e-label QR code found.")

    # Irish health warnings (doc 04): advisory until the deferred start date.
    doc04 = "04_irish_health_warning_labels_2028"
    if today < HEALTH_LABELS_MANDATORY_FROM:
        status = "PASS" if L.has_health_warnings else "ADVISORY"
        findings.append(_finding("Irish health warnings", status,
                                 f"Mandatory from {HEALTH_LABELS_MANDATORY_FROM:%d %B %Y}; plan label changes now.", doc04))
    else:
        presence("Irish health warnings", L.has_health_warnings, doc04,
                 "Irish health warning labels are mandatory.")

    counts = Counter(f["status"] for f in findings)
    return {
        "overall": "NOT READY" if counts["FAIL"] else ("NEEDS HUMAN CHECK" if counts["UNKNOWN"] else "READY"),
        "counts": dict(counts),
        "findings": findings,
    }


# ---------- Tool 6: Northern Ireland vs Republic of Ireland ----------
# Northern Ireland is in the UK for tax (UK duty and VAT, in pounds) but, under the
# Windsor Framework, still follows EU wine labelling rules. Irish health warnings and
# Irish minimum unit pricing do not apply there (docs 11 and 12).

def calculate_uk_alcohol_duty(abv_percent: float, volume_ml: float, on_date: date | None = None) -> dict:
    """TOOL: UK Alcohol Duty for one bottle sold in Northern Ireland (doc 11).
    UK duty is charged per litre of PURE ALCOHOL, so stronger wines pay more."""
    on_date = on_date or date.today()
    if abv_percent <= 1.2:
        band = "up_to_1.2"
    elif abv_percent < 3.5:
        band = "1.3_to_below_3.5"
    elif abv_percent < 8.5:
        band = "3.5_to_below_8.5"
    elif abv_percent <= 22:
        band = "8.5_to_22"
    else:
        band = "above_22"
    rate = UK_DUTY_GBP_PER_LITRE_ALCOHOL[band]
    uprated = on_date >= UK_DUTY_UPRATING[0]
    if uprated:
        rate = round(rate * (1 + UK_DUTY_UPRATING[1]), 2)
    litres_alcohol = volume_ml / 1000 * abv_percent / 100
    return {
        "band": band,
        "litres_of_alcohol": round(litres_alcohol, 4),
        "rate_gbp_per_litre_alcohol": rate,
        "rate_is_estimated_uprating": uprated,
        "duty_gbp": round(litres_alcohol * rate, 2),
        "source_doc": "11_ni_alcohol_duty_and_vat",
    }


def calculate_ni_shelf_price(
    ex_cellar_zar: float, abv_percent: float, volume_ml: float = 750,
    zar_per_eur: float = DEFAULT_ZAR_PER_EUR, gbp_per_eur: float = DEFAULT_GBP_PER_EUR,
    within_epa_quota: bool = True, importer_margin: float = DEFAULT_IMPORTER_MARGIN,
    retailer_margin: float = DEFAULT_RETAILER_MARGIN,
    freight_eur_per_750ml: float = DEFAULT_FREIGHT_EUR_PER_750ML, **_unused,
) -> dict:
    """TOOL: Expected Northern Ireland shelf price in pounds, built up the same way as
    the Irish price (doc 10) but with UK duty and 20% VAT (docs 11, 12). There is no
    minimum unit price in Northern Ireland."""
    steps = {}
    steps["ex_cellar_gbp"] = ex_cellar_zar / zar_per_eur * gbp_per_eur
    steps["freight_insurance_gbp"] = freight_eur_per_750ml * gbp_per_eur * volume_ml / 750
    steps["customs_duty_gbp"] = 0.0 if within_epa_quota else UK_MFN_CUSTOMS_GBP_PER_LITRE * volume_ml / 1000
    steps["uk_alcohol_duty_gbp"] = calculate_uk_alcohol_duty(abv_percent, volume_ml)["duty_gbp"]
    landed = sum(steps.values())
    steps["importer_margin_gbp"] = landed * importer_margin
    importer_price = landed + steps["importer_margin_gbp"]
    steps["retailer_margin_gbp"] = importer_price * retailer_margin
    net_retail = importer_price + steps["retailer_margin_gbp"]
    steps["vat_gbp"] = net_retail * UK_VAT_RATE
    shelf = net_retail + steps["vat_gbp"]
    return {
        "breakdown_gbp": {k: round(v, 2) for k, v in steps.items()},
        "estimated_shelf_price_gbp": round(shelf, 2),
        "estimated_shelf_price_eur_equivalent": round(shelf / gbp_per_eur, 2),
        "minimum_legal_price": "None - Northern Ireland has no minimum unit pricing.",
        "assumptions": {"zar_per_eur": zar_per_eur, "gbp_per_eur": gbp_per_eur,
                        "within_duty_free_quota": within_epa_quota},
        "source_docs": ["11_ni_alcohol_duty_and_vat", "12_ni_market_rules", "10_irish_landed_cost_model"],
    }


def check_label_compliance_ni(label: dict, check_date: date | None = None) -> dict:
    """TOOL: Label checks for Northern Ireland. The EU checks are the same as for the
    Republic (Windsor Framework, doc 12), but Irish health warnings are not required."""
    report = check_label_compliance(label, check_date)
    findings = []
    for f in report["findings"]:
        if f["rule"] == "Irish health warnings":
            f = _finding("Irish health warnings", "PASS",
                         "Not required in Northern Ireland (Irish law covers sales in the State only).",
                         "12_ni_market_rules")
        elif f["rule"] == "Importer name and address" and f["status"] == "FAIL":
            f = {**f, "detail": "Imported wines must name the importer. Can be added with a sticker."}
        findings.append(f)
    counts = Counter(f["status"] for f in findings)
    return {
        "overall": "NOT READY" if counts["FAIL"] else ("NEEDS HUMAN CHECK" if counts["UNKNOWN"] else "READY"),
        "counts": dict(counts),
        "findings": findings,
    }


def _roi_assumptions(assumptions: dict | None) -> dict:
    """The Irish price functions take every assumption except the pound rate."""
    return {k: v for k, v in (assumptions or {}).items() if k != "gbp_per_eur"}


def compare_markets(label: dict, ex_cellar_zar: float | None = None, assumptions: dict | None = None) -> dict:
    """
    TOOL: Side-by-side comparison of the Republic of Ireland and Northern Ireland for
    one wine: rule-check verdicts, the label items that differ, tax and shelf price.
    Every figure comes from the deterministic tools above.
    """
    assumptions = assumptions or {}
    L = LabelData.model_validate(label)
    roi_checks, ni_checks = check_label_compliance(label), check_label_compliance_ni(label)
    roi_status = {f["rule"]: f["status"] for f in roi_checks["findings"]}
    differences = [{"rule": f["rule"], "republic_of_ireland": roi_status.get(f["rule"]),
                    "northern_ireland": f["status"], "why": f["detail"], "source_doc": f["source_doc"]}
                   for f in ni_checks["findings"] if roi_status.get(f["rule"]) != f["status"]]
    result = {
        "republic_of_ireland": {
            "verdict": roi_checks["overall"], "currency": "EUR", "vat_rate": VAT_RATE,
            "minimum_unit_pricing": "Yes - EUR 0.10 per gram of alcohol",
            "health_warnings": f"Required from {HEALTH_LABELS_MANDATORY_FROM:%d %B %Y}",
        },
        "northern_ireland": {
            "verdict": ni_checks["overall"], "currency": "GBP", "vat_rate": UK_VAT_RATE,
            "minimum_unit_pricing": "None",
            "health_warnings": "Not required",
        },
        "label_rule_differences": differences,
        "source_docs": ["11_ni_alcohol_duty_and_vat", "12_ni_market_rules", "01_irish_minimum_unit_pricing",
                        "02_irish_excise_duty_wine", "03_irish_vat_alcohol", "04_irish_health_warning_labels_2028"],
    }
    if L.style is None or L.abv_percent is None:
        result["pricing"] = "Style or alcohol % unknown, so tax and prices cannot be compared."
        return result
    volume = L.volume_ml or 750
    roi_excise = calculate_excise_duty(L.style, L.abv_percent, volume)
    ni_duty = calculate_uk_alcohol_duty(L.abv_percent, volume)
    result["republic_of_ireland"].update({"duty_per_bottle_eur": roi_excise["duty_eur"],
                                          "duty_basis": f"EUR {roi_excise['rate_eur_per_hectolitre']} per hectolitre of wine",
                                          "minimum_legal_price_eur": calculate_minimum_unit_price(volume, L.abv_percent)["minimum_price_eur"]})
    result["northern_ireland"].update({"duty_per_bottle_gbp": ni_duty["duty_gbp"],
                                       "duty_basis": f"GBP {ni_duty['rate_gbp_per_litre_alcohol']} per litre of pure alcohol"})
    if ex_cellar_zar:
        roi_price = calculate_shelf_price(ex_cellar_zar, L.style, L.abv_percent, volume, **_roi_assumptions(assumptions))
        ni_price = calculate_ni_shelf_price(ex_cellar_zar, L.abv_percent, volume, **assumptions)
        gap = roi_price["estimated_shelf_price_eur"] - ni_price["estimated_shelf_price_eur_equivalent"]
        result["republic_of_ireland"]["estimated_shelf_price_eur"] = roi_price["estimated_shelf_price_eur"]
        result["northern_ireland"]["estimated_shelf_price_gbp"] = ni_price["estimated_shelf_price_gbp"]
        result["northern_ireland"]["estimated_shelf_price_eur_equivalent"] = ni_price["estimated_shelf_price_eur_equivalent"]
        result["price_gap_eur"] = round(gap, 2)
        result["cheaper_market"] = "Northern Ireland" if gap > 0 else "Republic of Ireland"
    return result


# =============================================================================
# SECTION 6: THE AGENT LOOP AND SAFEGUARDS
# =============================================================================
# How the agent works (a "ReAct"-style loop: reason -> act -> observe -> repeat):
#   1. Gemma receives the task and a list of tools it may call.
#   2. Gemma decides the next step and asks for a tool (e.g. "read_label").
#   3. Our Python code runs that tool and sends the result back to Gemma.
#   4. Repeat until Gemma writes the final report (or MAX_AGENT_STEPS is reached).
#   5. Safeguards verify the report before it is shown (see verify_report).
#
# Design choice - "shared state": the label facts and price results are stored
# in Python (self.state), not copied around by the model. Tools read from that
# state, so Gemma never re-types numbers and cannot alter them by mistake.

AGENT_SYSTEM_PROMPT = f"""You are a market-entry compliance assistant for South African wineries
exporting wine to the Republic of Ireland. Today's date is {{today}}.

YOUR JOB: decide whether the wine is ready for Irish retail, and explain what must change.

HOW TO WORK:
1. First, make a short plan of which checks you need.
2. Use the tools. If a label photo was provided, call read_label first.
3. If the label could not be read reliably, call ask_human and stop. Never guess label facts.
4. Call check_label for the rule checks.
5. For EVERY FAIL and ADVISORY finding, call search_regulations with a specific question
   (e.g. "Must imported wine labels name the importer?") to retrieve the rule text.
   Base your explanation on the retrieved text.
6. If a cellar price was given, call calculate_price. If a target shelf price was given,
   call calculate_max_cellar_price.
7. If asked to compare with Northern Ireland, call compare_markets once, and call
   search_regulations about the Northern Ireland rules before explaining them.

STRICT RULES (to avoid mistakes):
- NEVER calculate or invent numbers yourself. Only quote numbers returned by tools.
- Every finding in your report must cite its source document in square brackets,
  e.g. [05_eu_wine_label_mandatory_particulars].
- If search_regulations returns no relevant rules, say the knowledge base does not cover
  it. Do not answer from general knowledge.
- Prices depend on assumptions (exchange rate, margins, freight). Say so.

FINAL REPORT FORMAT (markdown):
## Verdict
READY / NOT READY / NEEDS HUMAN CHECK, in one sentence.
## Label findings
Bullet list of every FAIL, UNKNOWN and ADVISORY finding: what the rule says (from the
retrieved text), the fix, and the citation. Cite one document per bracket.
## Pricing in Ireland
Shelf price, legal minimum price, excise band and key assumptions (only if calculated).
## Northern Ireland vs Republic of Ireland
ONLY if a comparison was requested: verdicts, label rules that differ, duty and prices in
both markets (EUR and GBP, from compare_markets), with citations.
## Recommended actions
Numbered, most important first.
"""

# Tool descriptions that Gemma sees. Gemma chooses tools based on these descriptions.
TOOL_DECLARATIONS = [
    types.FunctionDeclaration(
        name="read_label",
        description="Read the uploaded wine label photo and extract the label facts "
                    "(alcohol %, volume, allergens, importer, etc.). Takes no arguments.",
        parameters_json_schema={"type": "object", "properties": {}},
    ),
    types.FunctionDeclaration(
        name="check_label",
        description="Run the EU and Irish label compliance checks on the label facts. "
                    "Returns PASS/FAIL/ADVISORY/UNKNOWN findings with source documents.",
        parameters_json_schema={"type": "object", "properties": {}},
    ),
    types.FunctionDeclaration(
        name="search_regulations",
        description="Search the regulation knowledge base (EU and Irish wine rules, Irish taxes, "
                    "South African export rules). Returns relevant passages with sources.",
        parameters_json_schema={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "A specific question about a rule."}},
            "required": ["query"],
        },
    ),
    types.FunctionDeclaration(
        name="calculate_price",
        description="Calculate the expected Irish shelf price, excise duty and legal minimum price "
                    "from the South African ex-cellar price. Uses the label's style, ABV and volume.",
        parameters_json_schema={
            "type": "object",
            "properties": {"ex_cellar_zar": {"type": "number", "description": "Price per bottle in rand."}},
            "required": ["ex_cellar_zar"],
        },
    ),
    types.FunctionDeclaration(
        name="calculate_max_cellar_price",
        description="Work backwards from a target Irish shelf price to the maximum cellar price "
                    "in rand, and check the target against the legal minimum price.",
        parameters_json_schema={
            "type": "object",
            "properties": {"target_shelf_price_eur": {"type": "number"}},
            "required": ["target_shelf_price_eur"],
        },
    ),
    types.FunctionDeclaration(
        name="compare_markets",
        description="Compare selling this wine in Northern Ireland (UK duty and VAT in GBP, EU label "
                    "rules, no Irish health warnings, no minimum unit price) with the Republic of Ireland. "
                    "Uses the stored label facts, cellar price and assumptions. Takes no arguments.",
        parameters_json_schema={"type": "object", "properties": {}},
    ),
    types.FunctionDeclaration(
        name="ask_human",
        description="Stop and ask a human for help when information is missing or unclear "
                    "(e.g. unreadable photo). Explain exactly what is needed.",
        parameters_json_schema={
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    ),
]


class WineComplianceAgent:
    """
    The agent. Create it once, then call run(...) for each wine.
    Every step is recorded in self.trace so the interface can show the agent's
    reasoning and tool use (useful for the report's screenshots too).
    """

    def __init__(self, client: genai.Client, retriever: KnowledgeRetriever | None = None):
        self.client = client
        self.retriever = retriever or KnowledgeRetriever(client)

    # ---------- tool implementations (called when Gemma asks for them) ----------

    def _tool_read_label(self, args: dict) -> dict:
        if self.state.get("label"):            # facts were entered manually
            return {"ok": True, "label": self.state["label"], "note": "Label facts provided by the user."}
        if not self.state.get("images"):
            return {"ok": False, "error": "No label photo was provided."}
        result = read_wine_label(self.client, self.state["images"])
        if result["ok"]:
            self.state["label"] = result["label"]
            # Safeguard: a poor photo, or too many unknown fields, means a human must check.
            if result["label"].get("image_quality") == "unreadable" or len(result["unreadable_fields"]) > 8:
                result["warning"] = "Too much of the label is unreadable. Call ask_human."
        return result

    def _tool_check_label(self, args: dict) -> dict:
        if not self.state.get("label"):
            return {"error": "No label facts yet. Call read_label first."}
        report = check_label_compliance(self.state["label"])
        self.state["compliance"] = report
        return report

    def _tool_search_regulations(self, args: dict) -> dict:
        result = self.retriever.search(args.get("query", ""))
        # Second safeguard layer: for borderline matches, ask Gemma whether the
        # passages really answer the question. If not, report "not covered".
        top = result["results"][0]["score"] if result["results"] else 0
        if result["results"] and result["method"] == "semantic" and top < BORDERLINE_SCORE:
            if not self._passages_answer_question(result):
                result["results"], result["found_relevant_rules"] = [], False
                result["note"] = "Borderline matches were judged not relevant to the question."
        # Keep only what Gemma needs (shorter prompts = faster, cheaper, less confusion).
        result["results"] = [{"source_doc": r["chunk_id"].split("#")[0], "section": r["section"],
                              "score": r["score"], "text": r["text"]} for r in result["results"]]
        self.state["retrieved_docs"].update(r["source_doc"] for r in result["results"])
        return result

    def _passages_answer_question(self, result: dict) -> bool:
        """Ask Gemma a strict yes/no question: do these passages answer the query?"""
        passages = "\n---\n".join(r["text"] for r in result["results"])
        prompt = (f"Question: {result['query']}\n\nPassages:\n{passages}\n\n"
                  "Do these passages directly answer the question? Reply with only YES or NO.")
        try:
            response, _ = call_gemma(self.client, prompt)
            return (response.text or "").strip().upper().startswith("YES")
        except RuntimeError:
            return True   # if Gemma is unavailable, keep the results (already above threshold)

    def _label_value(self, key: str):
        return (self.state.get("label") or {}).get(key)

    def _tool_calculate_price(self, args: dict) -> dict:
        style, abv, volume = self._label_value("style"), self._label_value("abv_percent"), self._label_value("volume_ml")
        if style is None or abv is None:
            return {"error": "Style or alcohol % unknown, so tax cannot be calculated. Ask a human."}
        result = calculate_shelf_price(float(args["ex_cellar_zar"]), style, abv, volume or 750,
                                       **_roi_assumptions(self.state["assumptions"]))
        self.state["price"] = result
        return result

    def _tool_calculate_max_cellar_price(self, args: dict) -> dict:
        style, abv, volume = self._label_value("style"), self._label_value("abv_percent"), self._label_value("volume_ml")
        if style is None or abv is None:
            return {"error": "Style or alcohol % unknown, so tax cannot be calculated. Ask a human."}
        result = calculate_max_ex_cellar_price(float(args["target_shelf_price_eur"]), style, abv,
                                               volume or 750, **_roi_assumptions(self.state["assumptions"]))
        self.state["target_price"] = result
        return result

    def _tool_compare_markets(self, args: dict) -> dict:
        if not self.state.get("label"):
            return {"error": "No label facts yet. Call read_label first."}
        result = compare_markets(self.state["label"], self.state.get("ex_cellar_zar"), self.state["assumptions"])
        self.state["comparison"] = result
        return result

    def _tool_ask_human(self, args: dict) -> dict:
        self.state["human_question"] = args.get("question", "Please review this wine manually.")
        return {"ok": True, "note": "The question has been passed to the user. Stop and summarise."}

    TOOLS = {
        "read_label": _tool_read_label,
        "check_label": _tool_check_label,
        "search_regulations": _tool_search_regulations,
        "calculate_price": _tool_calculate_price,
        "calculate_max_cellar_price": _tool_calculate_max_cellar_price,
        "compare_markets": _tool_compare_markets,
        "ask_human": _tool_ask_human,
    }

    # ---------- the main loop ----------

    def _log(self, kind: str, **details) -> None:
        self.trace.append({"step": len(self.trace) + 1, "kind": kind, **details})
        if self.on_step:
            self.on_step(self.trace[-1])     # lets the interface show steps live

    def run(self, images: list[tuple[bytes, str]] | None = None,
            label_facts: dict | None = None, ex_cellar_zar: float | None = None,
            target_shelf_price_eur: float | None = None, assumptions: dict | None = None,
            user_question: str = "", compare_ni: bool = False, on_step=None) -> dict:
        """Run the agent on one wine. Returns the final report, the trace and the checks."""
        self.trace, self.on_step = [], on_step
        self.state = {
            "images": images or [],
            "label": LabelData.model_validate(label_facts).model_dump() if label_facts else None,
            "assumptions": assumptions or {}, "retrieved_docs": set(),
            "ex_cellar_zar": ex_cellar_zar, "target_shelf_price_eur": target_shelf_price_eur,
        }
        if not images and not label_facts:
            return {"report": "Please upload a label photo or enter the label details.", "trace": [],
                    "verification": None, "state": self.state}

        task = ["Assess this South African wine for sale in Ireland."]
        task.append(f"{len(images)} label photo(s) uploaded (e.g. front and back)." if images else
                    "The label facts were entered manually and are stored; call read_label to retrieve them.")
        if ex_cellar_zar:
            task.append(f"The ex-cellar price is R{ex_cellar_zar} per bottle.")
        if target_shelf_price_eur:
            task.append(f"The target Irish shelf price is EUR {target_shelf_price_eur}.")
        if compare_ni:
            task.append("Also compare selling it in Northern Ireland with the Republic of Ireland "
                        "(call compare_markets) and include the Northern Ireland section in the report.")
        if user_question:
            task.append(f"The user also asks: {user_question}")
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=" ".join(task))])]

        config = types.GenerateContentConfig(
            system_instruction=AGENT_SYSTEM_PROMPT.format(today=date.today().isoformat()),
            tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,   # low temperature = more consistent, less creative answers
        )

        report = None
        for _ in range(MAX_AGENT_STEPS):
            try:
                response, model_used = call_gemma(self.client, contents, config, models=AGENT_MODELS)
            except RuntimeError as e:
                self._log("error", message=str(e))
                self.state["gemma_unavailable"] = True
                break
            if not response.candidates or not response.candidates[0].content:
                self._log("error", message="Gemma returned an empty answer.")
                break
            content = response.candidates[0].content
            contents.append(content)
            calls = response.function_calls or []

            # Any text alongside tool calls is Gemma's visible reasoning / plan.
            text = "".join(p.text for p in content.parts if getattr(p, "text", None))
            if not calls:
                # Keep only the report itself: drop any "thinking" Gemma wrote before it.
                if "## Verdict" in text:
                    text = text[text.index("## Verdict"):]
                # Supervisor check: do not accept a report that explains FAIL/ADVISORY
                # findings without having looked up the rule text (RAG) first.
                needs_rules = self.state.get("compliance") and any(
                    f["status"] in ("FAIL", "ADVISORY") for f in self.state["compliance"]["findings"])
                if needs_rules and not self.state["retrieved_docs"] and not self.state.get("nudged"):
                    self.state["nudged"] = True
                    self._log("supervisor", message="Report attempted without retrieving rule text - "
                                                    "asking Gemma to call search_regulations first.")
                    contents.append(types.Content(role="user", parts=[types.Part.from_text(
                        text="Before writing the report, call search_regulations for each FAIL and "
                             "ADVISORY finding so your explanations are based on the rule text.")]))
                    continue
                report = text
                self._log("final", model=model_used)
                break
            if text.strip():
                self._log("thought", text=text.strip())

            results = []
            for call in calls:
                args = dict(call.args or {})
                self._log("tool_call", tool=call.name, args=args, model=model_used)
                tool = self.TOOLS.get(call.name)
                try:
                    output = tool(self, args) if tool else {"error": f"Unknown tool {call.name}"}
                except Exception as e:                       # a tool bug must not crash the agent
                    output = {"error": f"Tool failed: {e}"}
                self._log("tool_result", tool=call.name, result=output)
                results.append(types.Part.from_function_response(name=call.name, response={"result": output}))
            contents.append(types.Content(role="user", parts=results))
            if self.state.get("human_question"):
                break
        else:
            self._log("error", message=f"Stopped after {MAX_AGENT_STEPS} steps (safety limit).")

        if self.state.get("human_question"):
            report = (f"## Verdict\nNEEDS HUMAN CHECK\n\n**The agent needs your help:** "
                      f"{self.state['human_question']}")
        # Graceful degradation: if Gemma became unavailable part-way through, the tool
        # results already collected are still valid, so we write a plain report from them.
        if not report and self.state.get("compliance"):
            report = build_fallback_report(self.state)
            self._log("fallback", message="Gemma unavailable - report built directly from tool results.")
        report = report or "The AI service is busy and the agent could not finish. Please try again shortly."

        verification = verify_report(report, self.state, self.trace)
        can_revise = not self.state.get("human_question") and not self.state.get("gemma_unavailable")
        if verification["issues"] and can_revise:
            report = self._revise_report(contents, config, report, verification)
            verification = verify_report(report, self.state, self.trace)
        return {"report": report, "trace": self.trace, "verification": verification, "state": self.state}

    def _revise_report(self, contents, config, report: str, verification: dict) -> str:
        """Self-correction: send the safeguard findings back to Gemma for one revision."""
        feedback = ("Your report failed these automatic checks:\n- " + "\n- ".join(verification["issues"])
                    + "\nRewrite the full report, fixing these problems. Only use numbers and sources "
                      "from the tool results above. Do not call any tools.")
        self._log("revision", issues=verification["issues"])
        contents = contents + [types.Content(role="user", parts=[types.Part.from_text(text=feedback)])]
        try:
            response, _ = call_gemma(self.client, contents, config, models=AGENT_MODELS)
            return response.text or report
        except RuntimeError:
            return report


def build_fallback_report(state: dict) -> str:
    """
    Write the report WITHOUT the language model, straight from the tool results.
    Used when Gemma is unavailable. Less fluent, but every statement is exact.
    """
    compliance = state["compliance"]
    lines = ["## Verdict", f"{compliance['overall']} (based on {sum(compliance['counts'].values())} rule checks).",
             "", "## Label findings"]
    for f in compliance["findings"]:
        if f["status"] != "PASS":
            lines.append(f"- **{f['status']}** {f['rule']}: {f['detail']} [{f['source_doc']}]")
    price, target = state.get("price"), state.get("target_price")
    if price or target:
        lines += ["", "## Pricing in Ireland"]
    if price:
        b = price["breakdown_eur"]
        lines.append(f"- Estimated shelf price EUR {price['estimated_shelf_price_eur']} "
                     f"(legal minimum EUR {price['minimum_legal_price_eur']}); "
                     f"excise EUR {b['excise_duty_eur']} [02_irish_excise_duty_wine] [01_irish_minimum_unit_pricing]")
    if target:
        status = "BELOW the legal minimum" if target["target_below_minimum_price"] else "allowed"
        lines.append(f"- Target shelf price EUR {target['target_shelf_price_eur']} is {status}; "
                     f"maximum cellar price ZAR {target['max_ex_cellar_zar']} [10_irish_landed_cost_model]")
    if price or target:
        lines.append("- Prices use assumed exchange rate, freight and margins [10_irish_landed_cost_model].")
    comparison = state.get("comparison")
    if comparison:
        roi, ni = comparison["republic_of_ireland"], comparison["northern_ireland"]
        lines += ["", "## Northern Ireland vs Republic of Ireland",
                  f"- Verdict: Republic {roi['verdict']}, Northern Ireland {ni['verdict']} [12_ni_market_rules]"]
        for d in comparison["label_rule_differences"]:
            lines.append(f"- {d['rule']}: Republic {d['republic_of_ireland']}, Northern Ireland "
                         f"{d['northern_ireland']} [{d['source_doc']}]")
        if "estimated_shelf_price_gbp" in ni:
            lines.append(f"- Shelf price: Republic EUR {roi['estimated_shelf_price_eur']}, Northern Ireland "
                         f"GBP {ni['estimated_shelf_price_gbp']} (about EUR {ni['estimated_shelf_price_eur_equivalent']}) "
                         f"[11_ni_alcohol_duty_and_vat]")
    lines += ["", "## Recommended actions", "1. Fix every FAIL finding above before shipping.",
              "2. Have a compliance officer review this report.",
              "", "_Written automatically from the tool results because the AI model was busy._"]
    return "\n".join(lines)


# ---------- Safeguards: automatic checks on the final report ----------

def _numbers_in(obj) -> set[float]:
    """Collect every number that appears anywhere in the tool results."""
    found = set()
    if isinstance(obj, dict):
        for v in obj.values():
            found |= _numbers_in(v)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            found |= _numbers_in(v)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        found.add(round(float(obj), 2))
    elif isinstance(obj, str):
        found |= {round(float(n), 2) for n in re.findall(r"\d+(?:\.\d+)?", obj)}
    return found


def verify_report(report: str, state: dict, trace: list) -> dict:
    """
    Hallucination safeguards, run on every final report:
      1. Every euro/rand amount in the report must match a number a tool produced.
      2. Every cited source document must have actually been used by a tool.
      3. The verdict must agree with the rule checks (e.g. no "READY" when a check FAILED).
      4. The report must cite at least one source.
    Returns a list of issues; an empty list means the report passed.
    """
    issues = []
    tool_numbers = _numbers_in([t.get("result") for t in trace if t["kind"] == "tool_result"])
    tool_numbers |= _numbers_in([t.get("args") for t in trace if t["kind"] == "tool_call"])
    tool_numbers |= _numbers_in(state.get("assumptions"))

    # 1. Money amounts (EUR 9.87, €9.87, R95, ZAR 79.19, £7.50, GBP 7.50) must come from tool results.
    amounts = re.findall(r"(?:€|£|EUR\s?|GBP\s?|ZAR\s?|\bR\s?)(\d+(?:[.,]\d+)?)", report)
    for a in amounts:
        value = round(float(a.replace(",", "")), 2)
        if not any(abs(value - n) <= 0.01 for n in tool_numbers):
            issues.append(f"Amount {a} does not match any tool result (possible invented number).")

    # 2. Citations must refer to documents that tools actually returned or used.
    used_docs = set(state.get("retrieved_docs", set()))
    for t in trace:
        if t["kind"] == "tool_result":
            used_docs |= set(re.findall(r"\d{2}_[a-z0-9_]+", json.dumps(t["result"], default=str)))
    # Citations may be single [05_x] or grouped [05_x, 02_y]; collect every document ID.
    cited = set()
    for bracket in re.findall(r"\[([^\]]+)\]", report):
        cited |= set(re.findall(r"\d{2}_[a-z0-9_]+", bracket))
    for doc in cited - used_docs:
        issues.append(f"Cites [{doc}] but no tool returned that document.")
    if not cited and "NEEDS HUMAN CHECK" not in report:
        issues.append("The report cites no sources.")

    # 3. Verdict consistency with the deterministic rule checks.
    compliance = state.get("compliance")
    if compliance:
        expected = compliance["overall"]
        verdict_section = report.split("##", 2)[1] if report.count("##") >= 1 else report
        verdict_upper = verdict_section.upper()
        wrong = expected not in verdict_upper or (expected == "READY" and "NOT READY" in verdict_upper)
        if wrong:
            issues.append(f"Verdict should be '{expected}' according to the rule checks.")

    return {"passed": not issues, "issues": issues, "amounts_checked": len(amounts),
            "citations_checked": len(cited)}


# =============================================================================
# SECTION 7: STREAMLIT USER INTERFACE
# =============================================================================
# Run with:   streamlit run wine_agent.py
# The interface lets a user upload label photos (or pick a test wine), enter
# prices, watch the agent work step by step, and review/approve the report.
# Human-in-the-loop: the report is a DRAFT until a person approves it.

# Plain symbols (not emojis) for the rule-check table, each shown in its own colour.
STATUS_ICONS = {"PASS": "✓", "FAIL": "✕", "ADVISORY": "!", "UNKNOWN": "?"}
STATUS_COLOURS = {"✓": "#0C5A44",   # the green of Streamlit's "Passed" message
                  "✕": "#C53948",   # same red as the selected tab heading
                  "!": "#956B0F",   # the amber of Streamlit's warning message
                  "?": "#808495"}   # grey for "could not be read"
VERDICT_STYLE = {"READY": "success", "NOT READY": "error", "NEEDS HUMAN CHECK": "warning"}


def load_test_wines(path: Path = PROJECT_DIR / "data" / "test_wines.csv") -> dict:
    """Read the demo wines so the app can be tried without photos."""
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["wine_id"]: row for row in csv.DictReader(f)}


def csv_row_to_label(row: dict) -> dict:
    """Turn a CSV row (all text) into validated label facts; blank cells mean unknown."""
    label = {}
    for key in LabelData.model_fields:
        value = (row.get(key) or "").strip()
        label[key] = None if value == "" else (value.lower() == "true" if value.lower() in ("true", "false") else value)
    return LabelData.model_validate(label).model_dump()


def heic_to_jpeg(data: bytes) -> bytes:
    """Convert an iPhone HEIC photo to JPEG so the browser and Gemma can read it."""
    import io
    buffer = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def describe_step(step: dict) -> str:
    """One readable line per agent step, for the live progress panel.
    Gemma's actions are in bold; results that come back are marked with "->"."""
    kind = step["kind"]
    if kind == "thought":
        text = step["text"]
        if len(text) > 400:     # keep the panel short; cut at a word boundary
            text = text[:400].rsplit(" ", 1)[0] + " ..."
        return f"**Thinking:** {text}"
    if kind == "tool_call":
        args = f" `{step['args']}`" if step["args"] else ""
        return f"**Calls tool:** `{step['tool']}`{args}"
    if kind == "tool_result":
        result = step["result"]
        if step["tool"] == "search_regulations":
            docs = ", ".join(r["source_doc"] for r in result.get("results", [])) or "no relevant rules"
            return f"-> Retrieved ({result.get('method')}): {docs}"
        if step["tool"] == "check_label":
            return f"-> Rule checks: **{result.get('overall')}** {result.get('counts')}"
        if "estimated_shelf_price_eur" in result:
            return f"-> Shelf price EUR {result['estimated_shelf_price_eur']} (legal minimum EUR {result['minimum_legal_price_eur']})"
        if "max_ex_cellar_zar" in result:
            return f"-> Max cellar price R{result['max_ex_cellar_zar']} for target EUR {result['target_shelf_price_eur']}"
        return f"-> Result from `{step['tool']}`: {'ok' if result.get('ok', 'error' not in result) else result.get('error')}"
    if kind == "supervisor":
        return f"**Supervisor:** {step['message']}"
    if kind == "revision":
        return f"**Safeguard triggered, revising:** {'; '.join(step['issues'])}"
    if kind == "fallback":
        return f"**Fallback:** {step['message']}"
    if kind == "error":
        return f"**Error:** {step['message']}"
    return f"-> Final report written by `{step.get('model')}`"


BRAND_COLOUR = "#7F3034"    # deep wine red used for the title and the Run button
TAB_COLOUR = "#C53948"      # the colour Streamlit gives the selected tab heading


# ---------- "running" animation: a bottle filling a wine glass ----------
# Streamlit normally shows a little running man (top right) while the app is busy.
# We hide it and show these five simple drawings in turn instead: empty glass, three
# pouring steps, full glass, then back to empty. Each is a 24 x 24 SVG drawn in the
# same flat grey style as Streamlit's own icon.

def _wine_glass_frame(wine_level: float | None, pouring: bool) -> str:
    """One frame of the animation. wine_level is the height of the wine surface
    (smaller = fuller; None = empty glass)."""
    wine = ('<clipPath id="bowl"><path d="M4.2 10.2H12.8C12.8 14 11 16.3 8.5 16.3S4.2 14 4.2 10.2Z"/></clipPath>'
            f'<rect x="3" y="{wine_level}" width="11" height="8" clip-path="url(#bowl)"/>') if wine_level else ""
    stream = (f'<path d="M10.3 8.3C9.3 9.3 8.9 10 8.9 {wine_level or 15.8}" fill="none" '
              'stroke="#2F2D2B" stroke-width="0.9" stroke-linecap="round"/>') if pouring else ""
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="#2F2D2B"><g opacity="0.6">'
            # the bottle, tipped over the glass
            '<g transform="translate(11.2 7.6) rotate(-120) translate(0 3.4)">'
            '<rect x="-0.85" y="-3.4" width="1.7" height="3.6" rx="0.4"/>'
            '<path d="M-0.85 0.1C-2.3 0.8-2.4 1.6-2.4 2.6V8.8Q-2.4 9.6-1.6 9.6H1.6Q2.4 9.6 2.4 8.8V2.6'
            'C2.4 1.6 2.3 0.8 0.85 0.1Z"/></g>'
            # the glass: bowl outline, stem and foot
            '<path d="M3.5 9.5H13.5C13.5 14.4 11.4 17 8.5 17S3.5 14.4 3.5 9.5Z'
            'M4.9 10.9C5.1 14.2 6.6 15.6 8.5 15.6S11.9 14.2 12.1 10.9Z" fill-rule="evenodd"/>'
            '<rect x="7.9" y="16.6" width="1.2" height="4.2"/><rect x="5.5" y="20.3" width="6" height="1.4" rx="0.7"/>'
            + wine + stream + '</g></svg>')


def wine_pour_css(seconds: float = 3.0) -> str:
    """CSS that replaces Streamlit's running-man icon with the wine-pouring animation."""
    from urllib.parse import quote
    frames = [_wine_glass_frame(None, False), _wine_glass_frame(15.2, True), _wine_glass_frame(13.4, True),
              _wine_glass_frame(11.6, True), _wine_glass_frame(11.6, False)]
    steps = " ".join(f'{i * 20}% {{background-image: url("data:image/svg+xml,{quote(f)}");}}'
                     for i, f in enumerate(frames))
    return ('[data-testid="stStatusWidgetRunningIcon"] svg {display: none;}'
            '[data-testid="stStatusWidgetRunningIcon"] {width: 1.6rem; height: 1.6rem;'
            ' background-size: contain; background-repeat: no-repeat;'
            f' animation: wine-pour {seconds}s step-end infinite;}}'
            f'@keyframes wine-pour {{{steps}}}')


# ---------- live exchange rate ----------

FX_SOURCES = [
    # (name shown in the citation, URL). Both publish the European Central Bank reference rate.
    ("European Central Bank reference rate via Frankfurter",
     "https://api.frankfurter.dev/v1/latest?base=EUR&symbols=ZAR,GBP"),
    ("European Central Bank euro foreign exchange reference rates",
     "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml"),
]


def fetch_zar_per_eur(timeout: float = 8.0) -> dict:
    """
    Get today's ZAR per EUR rate (and GBP per EUR, for Northern Ireland). Tries Frankfurter (JSON) and then the ECB's own
    XML feed. Returns the rate, the date the rate applies to, the source and the
    time it was retrieved. If both fail, returns the default with ok=False so the
    interface can say the rate is an assumption.
    """
    import requests
    from datetime import datetime
    retrieved = datetime.now().strftime("%d %B %Y, %H:%M")
    for name, url in FX_SOURCES:
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            if url.endswith(".xml"):
                rate = float(re.search(r"currency=.ZAR.\s+rate=.([\d.]+)", response.text).group(1))
                gbp = float(re.search(r"currency=.GBP.\s+rate=.([\d.]+)", response.text).group(1))
                rate_date = re.search(r"time=.(\d{4}-\d{2}-\d{2})", response.text).group(1)
            else:
                data = response.json()
                rate, gbp, rate_date = float(data["rates"]["ZAR"]), float(data["rates"]["GBP"]), data["date"]
            return {"ok": True, "rate": round(rate, 4), "gbp_rate": round(gbp, 4), "rate_date": rate_date,
                    "source": name, "url": url, "retrieved": retrieved}
        except Exception:
            continue
    return {"ok": False, "rate": DEFAULT_ZAR_PER_EUR, "gbp_rate": DEFAULT_GBP_PER_EUR, "rate_date": None, "source": None,
            "url": None, "retrieved": retrieved}


# ---------- report downloads (Word and PDF) ----------

def _report_lines(markdown_text: str):
    """Split the report into (kind, text) pairs: heading, bullet, numbered or paragraph."""
    for raw in markdown_text.splitlines():
        line = raw.strip()
        if not line or line == "---":
            continue
        if line.startswith("#"):
            yield "heading", line.lstrip("#").strip()
        elif re.match(r"^[-*]\s+", line):
            yield "bullet", re.sub(r"^[-*]\s+", "", line)
        elif re.match(r"^\d+\.\s+", line):
            yield "numbered", line
        else:
            yield "paragraph", line


def report_to_docx(markdown_text: str, title: str, footer: str) -> bytes:
    """Build a Word document from the report text (**bold** is kept)."""
    import io
    from docx import Document
    doc = Document()
    doc.add_heading(title, level=0)
    for kind, text in _report_lines(markdown_text):
        if kind == "heading":
            doc.add_heading(text, level=2)
            continue
        style = {"bullet": "List Bullet", "numbered": None, "paragraph": None}[kind]
        para = doc.add_paragraph(style=style)
        for i, part in enumerate(re.split(r"\*\*", text)):   # odd parts were inside **...**
            para.add_run(part).bold = i % 2 == 1
    doc.add_paragraph().add_run(footer).italic = True
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _latin1(text: str) -> str:
    """The built-in PDF fonts only cover Latin-1, so swap common symbols for safe text."""
    for a, b in {"€": "EUR ", "–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "→": "->"}.items():
        text = text.replace(a, b)
    return text.encode("latin-1", "replace").decode("latin-1")


def report_to_pdf(markdown_text: str, title: str, footer: str) -> bytes:
    """Build a PDF from the report text (**bold** is kept)."""
    from fpdf import FPDF
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 9, _latin1(title), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    for kind, text in _report_lines(markdown_text):
        if kind == "heading":
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(0, 7, _latin1(text), new_x="LMARGIN", new_y="NEXT")
            continue
        pdf.set_font("Helvetica", "", 10.5)
        prefix = "\u00b7 " if kind == "bullet" else ""   # middle dot: a bullet the built-in fonts can print
        pdf.multi_cell(0, 5.5, _latin1(prefix + text), markdown=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 9.5)
    pdf.multi_cell(0, 5, _latin1(footer), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


# ---------- Northern Ireland comparison and batch mode (no Gemma needed) ----------

def comparison_table(comparison: dict) -> list[dict]:
    """Rows for the side-by-side Republic of Ireland vs Northern Ireland table."""
    roi, ni = comparison["republic_of_ireland"], comparison["northern_ireland"]
    rows = [("Rule-check verdict", roi["verdict"], ni["verdict"]),
            ("Irish health warnings", roi["health_warnings"], ni["health_warnings"]),
            ("Minimum unit pricing", roi["minimum_unit_pricing"], ni["minimum_unit_pricing"])]
    if "duty_per_bottle_eur" in roi:
        rows += [("How duty is charged", roi["duty_basis"], ni["duty_basis"]),
                 ("Duty per bottle", f"EUR {roi['duty_per_bottle_eur']:.2f}", f"GBP {ni['duty_per_bottle_gbp']:.2f}"),
                 ("Legal minimum shelf price", f"EUR {roi['minimum_legal_price_eur']:.2f}", "None")]
    rows.append(("VAT", f"{roi['vat_rate']:.0%}", f"{ni['vat_rate']:.0%}"))
    if "estimated_shelf_price_gbp" in ni:
        rows.append(("Estimated shelf price", f"EUR {roi['estimated_shelf_price_eur']:.2f}",
                     f"GBP {ni['estimated_shelf_price_gbp']:.2f} (about EUR {ni['estimated_shelf_price_eur_equivalent']:.2f})"))
    return [{"": item, "Republic of Ireland": r, "Northern Ireland": n} for item, r, n in rows]


BATCH_TEMPLATE_COLUMNS = ["wine_id", *LabelData.model_fields, "ex_cellar_zar", "target_shelf_price_eur"]


# ---------- the importer's wine database (a CSV that grows with every approved wine) ----------
# Each wine is saved only AFTER a person has approved its report, so the database holds
# human-checked label facts. It uses the same columns as data/test_wines.csv, so batch
# mode can read it directly. It is git-ignored: it holds commercial pricing data.
WINE_DATABASE_FILE = PROJECT_DIR / "data" / "wine_database.csv"
DATABASE_COLUMNS = BATCH_TEMPLATE_COLUMNS + [
    "roi_verdict", "ni_verdict", "roi_shelf_price_eur", "ni_shelf_price_gbp",
    "reviewer", "approved_on", "input_source"]


def load_wine_database(path: Path | None = None) -> list[dict]:
    """Read every saved wine (an empty list if nothing has been saved yet)."""
    path = path or WINE_DATABASE_FILE
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _wine_key(row: dict) -> tuple:
    """Two rows are the same wine if producer, name and vintage match (ignoring case)."""
    return tuple(str(row.get(k) or "").strip().lower() for k in ("producer", "wine_name", "vintage"))


def save_to_wine_database(label: dict, reviewer: str, ex_cellar_zar: float | None = None,
                          target_shelf_price_eur: float | None = None, compliance: dict | None = None,
                          comparison: dict | None = None, input_source: str = "",
                          path: Path | None = None) -> dict:
    """
    Add an approved wine to the database, or update it if the same wine is already
    there (no duplicates). Returns {"ok", "wine_id", "action"} or {"ok": False, "error"}.
    """
    if not (label.get("producer") or label.get("wine_name")):
        return {"ok": False, "error": "The producer and wine name are unknown, so the wine cannot be "
                                      "identified in the database. Check the label first."}
    def cell(value):
        if value is None:
            return ""
        if isinstance(value, bool):
            return "true" if value else "false"
        return value
    roi = (comparison or {}).get("republic_of_ireland", {})
    ni = (comparison or {}).get("northern_ireland", {})
    new_row = {k: cell(label.get(k)) for k in LabelData.model_fields}
    new_row.update({
        "ex_cellar_zar": cell(ex_cellar_zar), "target_shelf_price_eur": cell(target_shelf_price_eur),
        "roi_verdict": (compliance or {}).get("overall", roi.get("verdict", "")),
        "ni_verdict": ni.get("verdict", ""),
        "roi_shelf_price_eur": cell(roi.get("estimated_shelf_price_eur")),
        "ni_shelf_price_gbp": cell(ni.get("estimated_shelf_price_gbp")),
        "reviewer": reviewer, "approved_on": date.today().isoformat(), "input_source": input_source,
    })
    path = path or WINE_DATABASE_FILE
    rows = load_wine_database(path)
    match = next((r for r in rows if _wine_key(r) == _wine_key(new_row)), None)
    if match:
        new_row["wine_id"] = match["wine_id"]
        rows = [new_row if r is match else r for r in rows]
        action = "updated"
    else:
        numbers = [int(r["wine_id"][2:]) for r in rows if str(r.get("wine_id", "")).startswith("DB")
                   and r["wine_id"][2:].isdigit()]
        new_row["wine_id"] = f"DB{max(numbers, default=0) + 1:03d}"
        rows.append(new_row)
        action = "added"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")                     # write a copy first, then swap it in,
    with open(temp, "w", newline="", encoding="utf-8") as f:   # so a crash cannot corrupt the file
        writer = csv.DictWriter(f, fieldnames=DATABASE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    return {"ok": True, "wine_id": new_row["wine_id"], "action": action}


def run_batch(rows: list[dict], assumptions: dict) -> list[dict]:
    """
    BATCH MODE: run the deterministic rule checks and price tools on many wines at
    once (for example a whole price list). No Gemma calls are made, so it is instant,
    free and fully repeatable; open a wine in "Assess a wine" for the full agent report.
    """
    out = []
    for i, row in enumerate(rows, start=1):
        def number(key):
            try:
                return float(row.get(key) or 0) or None
            except ValueError:
                return None
        try:
            label = csv_row_to_label(row)
        except ValidationError as e:
            out.append({"Wine": row.get("wine_id") or f"Row {i}", "Name": row.get("wine_name") or "",
                        "Problem": f"Invalid data: {e.errors()[0]['loc'][0]} - {e.errors()[0]['msg']}"})
            continue
        roi, ni = check_label_compliance(label), check_label_compliance_ni(label)
        result = {
            "Wine": row.get("wine_id") or f"Row {i}",
            "Name": " ".join(x for x in [label.get("producer"), label.get("wine_name")] if x) or "(unknown)",
            "ROI verdict": roi["overall"],
            "NI verdict": ni["overall"],
            "Failed rules": "; ".join(f["rule"] for f in roi["findings"] if f["status"] == "FAIL") or "None",
            "Unreadable": "; ".join(f["rule"] for f in roi["findings"] if f["status"] == "UNKNOWN") or "None",
        }
        zar, target = number("ex_cellar_zar"), number("target_shelf_price_eur")
        if label["style"] and label["abv_percent"] is not None:
            volume = label["volume_ml"] or 750
            result["ROI min price (EUR)"] = calculate_minimum_unit_price(volume, label["abv_percent"])["minimum_price_eur"]
            if zar:
                roi_price = calculate_shelf_price(zar, label["style"], label["abv_percent"], volume,
                                                  **_roi_assumptions(assumptions))
                ni_price = calculate_ni_shelf_price(zar, label["abv_percent"], volume, **assumptions)
                result["ROI shelf price (EUR)"] = roi_price["estimated_shelf_price_eur"]
                result["Below ROI minimum?"] = "Yes" if roi_price["below_minimum_price"] else "No"
                result["NI shelf price (GBP)"] = ni_price["estimated_shelf_price_gbp"]
            if target:
                max_price = calculate_max_ex_cellar_price(target, label["style"], label["abv_percent"], volume,
                                                          **_roi_assumptions(assumptions))
                result["Target (EUR)"] = target
                result["Max cellar price (ZAR)"] = max_price["max_ex_cellar_zar"]
        else:
            result["Problem"] = "Style or alcohol % unknown, so prices were not calculated."
        out.append(result)
    return out


def main() -> None:
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="SA Wine → Ireland Agent", page_icon="🍷", layout="wide")
    # Brand colour on the title and the primary (Run agent) button.
    st.markdown(f"""<style>
        .stButton button[kind="primary"] {{background-color: {BRAND_COLOUR}; border-color: {BRAND_COLOUR};}}
        .stButton button[kind="primary"]:hover {{filter: brightness(1.15);}}
        h1.brand-title {{color: {BRAND_COLOUR}; padding-bottom: 0;}}
        /* The ">>" button that opens the sidebar, and the "<<" that closes it, in the tab colour. */
        [data-testid="stExpandSidebarButton"], [data-testid="stExpandSidebarButton"] *,
        [data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"] * {{
            color: {TAB_COLOUR} !important;}}
        {wine_pour_css()}
        </style>""", unsafe_allow_html=True)
    st.markdown("<h1 class='brand-title'>SA Wine → Ireland Market-Entry Agent</h1>", unsafe_allow_html=True)
    st.caption("Checks a South African wine label against EU and Irish rules, and works out the shelf "
               "price in the Republic of Ireland and Northern Ireland. Powered by Gemma. Every finding "
               "cites its source.")

    @st.cache_resource(show_spinner="Loading knowledge base...")
    def get_agent():
        client = get_client()
        return (WineComplianceAgent(client) if client else None), client is not None

    agent, has_key = get_agent()

    @st.cache_data(ttl=3600, show_spinner="Fetching today's exchange rate...")
    def get_exchange_rate():
        return fetch_zar_per_eur()      # refreshed at most once an hour

    fx = get_exchange_rate()

    # Every input on the "Assess a wine" tab has a key ending in this number. The Reset
    # button bumps the number, so Streamlit treats them as new widgets with their
    # starting values, and the previous result is cleared.
    st.session_state.setdefault("form_id", 0)
    form_id = st.session_state["form_id"]

    def reset_inputs():
        st.session_state["form_id"] += 1
        st.session_state.pop("result", None)

    # ---------- sidebar: settings and assumptions ----------
    with st.sidebar:
        st.header("Settings")
        st.write("API key:", "found" if has_key else "missing - add it to `.env`")
        st.subheader("Pricing assumptions")
        st.caption("These are commercial estimates, not law. Adjust per deal.")
        assumptions = {
            "zar_per_eur": st.number_input("Exchange rate (ZAR per EUR)", 5.0, 50.0, fx["rate"], 0.01,
                                           format="%.4f"),
        }
        # Citation for the exchange rate, shown directly under it.
        assumptions["gbp_per_eur"] = st.number_input("Exchange rate (GBP per EUR, for Northern Ireland)",
                                                     0.5, 1.5, fx.get("gbp_rate", DEFAULT_GBP_PER_EUR), 0.001,
                                                     format="%.4f")
        if fx["ok"]:
            st.caption(f"Source: [{fx['source']}]({fx['url']}), rates for {fx['rate_date']}. "
                       f"Retrieved {fx['retrieved']}. You can edit both rates above.")
        else:
            st.caption(f"Live rates unavailable (retried at {fx['retrieved']}). Using the assumed "
                       f"rates of R{DEFAULT_ZAR_PER_EUR:.2f} and GBP {DEFAULT_GBP_PER_EUR:.2f} per euro; "
                       "edit them above.")
        assumptions.update({
            "freight_eur_per_750ml": st.number_input("Freight + insurance (EUR / 750 ml)", 0.0, 5.0,
                                                     DEFAULT_FREIGHT_EUR_PER_750ML, 0.05),
            "importer_margin": st.slider("Importer margin", 0.0, 1.0, DEFAULT_IMPORTER_MARGIN, 0.01),
            "retailer_margin": st.slider("Retailer margin", 0.0, 1.0, DEFAULT_RETAILER_MARGIN, 0.01),
            "within_epa_quota": st.checkbox("Within SA duty-free quota (EU and UK)", value=True),
        })
        st.divider()
        st.caption(f"Models: {', '.join(AGENT_MODELS)} (with automatic fallback)")

    tab_assess, tab_batch, tab_kb = st.tabs(["Assess a wine", "Batch mode", "Knowledge base"])

    # ---------- tab 1: assess a wine ----------
    with tab_assess:
        left, right = st.columns([1, 1])
        with left:
            source = st.selectbox("Label input", ["Upload label photos", "Use a test wine"],
                                  index=None, placeholder="Choose an input",
                                  key=f"source_{form_id}")
            images, label_facts, defaults = [], None, {}
            if source == "Upload label photos":
                files = st.file_uploader("Front and back label photos", type=["jpg", "jpeg", "png", "webp", "heic"],
                                         accept_multiple_files=True, key=f"photos_{form_id}")
                for f in files or []:
                    data, mime = f.getvalue(), f.type or "image/jpeg"
                    if f.name.lower().endswith((".heic", ".heif")):
                        if not HEIC_SUPPORTED:
                            st.error(f"{f.name}: HEIC photos need 'pip install pillow-heif'. "
                                     "Or export the photo as JPEG.")
                            continue
                        data, mime = heic_to_jpeg(data), "image/jpeg"
                    images.append((data, mime))
                if images:
                    st.image([data for data, _ in images], width=180)
            elif source == "Use a test wine":
                wines = load_test_wines()
                wine_id = st.selectbox("Test wine", list(wines),
                                       format_func=lambda w: f"{w}: {wines[w]['wine_name'] or '(unreadable photo)'}",
                                       key=f"wine_{form_id}")
                row = wines[wine_id]
                st.info(row["scenario_note"])
                label_facts = csv_row_to_label(row)
                defaults = {"zar": float(row["ex_cellar_zar"] or 0), "target": float(row["target_shelf_price_eur"] or 0)}
        with right:
            ex_cellar = st.number_input("SA cellar price per bottle (ZAR, 0 = skip)", 0.0, 10000.0,
                                        defaults.get("zar", 0.0), 1.0,
                                        key=f"zar_{form_id}_{defaults.get('zar')}")
            target = st.number_input("Target Irish shelf price (EUR, 0 = skip)", 0.0, 1000.0,
                                     defaults.get("target", 0.0), 0.5,
                                     key=f"target_{form_id}_{defaults.get('target')}")
            question = st.text_input("Anything else to ask? (optional)",
                                     placeholder="e.g. Can the importer details go on a sticker?",
                                     key=f"question_{form_id}")
            compare_ni = st.checkbox("Also compare with Northern Ireland", value=True,
                                     key=f"compare_ni_{form_id}")
            run = st.button("Run agent", type="primary", disabled=agent is None, width="stretch")
            reset_slot = st.empty()     # the Reset button appears here once a report exists

        if run:
            if not images and not label_facts:
                st.warning("Please choose an input: upload at least one label photo or pick a test wine.")
            else:
                with st.status("The agent is working...", expanded=True) as status:
                    result = agent.run(images=images, label_facts=label_facts,
                                       ex_cellar_zar=ex_cellar or None, target_shelf_price_eur=target or None,
                                       assumptions=assumptions, user_question=question,
                                       compare_ni=compare_ni,
                                       on_step=lambda s: st.markdown(describe_step(s)))
                    status.update(label=f"Done in {len(result['trace'])} steps", state="complete", expanded=False)
                result["compare_ni"] = compare_ni
                st.session_state["result"] = result

        result = st.session_state.get("result")
        if result:
            # Clears every input and the report, ready for the next wine.
            reset_slot.button("Reset for a new wine", on_click=reset_inputs, width="stretch",
                              key="reset_top")
            state, v = result["state"], result["verification"]
            st.divider()
            compliance = state.get("compliance")
            if compliance:
                verdict = compliance["overall"]
                getattr(st, VERDICT_STYLE[verdict])(f"**Verdict (from rule checks): {verdict}**")

            col_report, col_detail = st.columns([3, 2])
            with col_report:
                st.subheader("Draft report")
                # Shrink the report's "## " headings so they sit neatly under this subheader.
                st.markdown(re.sub(r"^## ", "#### ", result["report"], flags=re.MULTILINE))
            with col_detail:
                st.subheader("Safeguard checks")
                if v and v["passed"]:
                    st.success(f"Passed: {v['amounts_checked']} amounts and {v['citations_checked']} "
                               "citations verified against tool results.")
                elif v:
                    st.error("Issues found:\n\n- " + "\n- ".join(v["issues"]))
                if compliance:
                    st.subheader("Rule checks")
                    checks = pd.DataFrame([{"": STATUS_ICONS[f["status"]], "Rule": f["rule"],
                                            "Detail": f["detail"], "Source": f["source_doc"]}
                                           for f in compliance["findings"]])
                    # Colour each symbol: green tick, red cross, amber "!", grey "?".
                    styled = checks.style.map(
                        lambda icon: f"color: {STATUS_COLOURS.get(icon, 'inherit')}; font-weight: bold;",
                        subset=[""])
                    st.dataframe(styled, hide_index=True, width="stretch")
                if state.get("price"):
                    st.subheader("Price build-up (per bottle)")
                    breakdown = state["price"]["breakdown_eur"]
                    st.dataframe(pd.DataFrame({"Step": [k.replace("_eur", "").replace("_", " ") for k in breakdown],
                                               "EUR": list(breakdown.values())}), hide_index=True)
                    st.metric("Estimated shelf price", f"EUR {state['price']['estimated_shelf_price_eur']}",
                              f"legal minimum EUR {state['price']['minimum_legal_price_eur']}", delta_color="off")

            # Side-by-side market comparison, worked out directly from the tools
            # (the same figures the agent was given), so it is always exact.
            if result.get("compare_ni") and state.get("label"):
                st.subheader("Northern Ireland vs Republic of Ireland")
                comparison = state.get("comparison") or compare_markets(
                    state["label"], state.get("ex_cellar_zar"), state["assumptions"])
                st.dataframe(pd.DataFrame(comparison_table(comparison)), hide_index=True, width="stretch")
                if "price_gap_eur" in comparison:
                    st.caption(f"{comparison['cheaper_market']} is cheaper by about EUR "
                               f"{abs(comparison['price_gap_eur']):.2f} per bottle, at the exchange rates in the sidebar. "
                               "Label rules are the same in both, because EU wine law still applies in "
                               "Northern Ireland, except for the Irish health warnings.")
                else:
                    st.caption(comparison.get("pricing", "Enter a cellar price to compare shelf prices."))

            with st.expander("Full agent trace (every step and tool result)"):
                st.json(result["trace"], expanded=False)

            # Human-in-the-loop approval before the report can be used.
            st.subheader("Human review")
            reviewer = st.text_input("Reviewer name", key=f"reviewer_{form_id}")
            approved = st.checkbox("I have reviewed this report and approve it.", key=f"approved_{form_id}")
            ready = bool(approved and reviewer)
            footer = (f"Approved by {reviewer} on {date.today():%d %B %Y}. Prepared with the SA Wine to "
                      "Ireland Market-Entry Agent (Gemma); prices rest on the stated assumptions.")
            title = "Irish market-entry report"
            if state.get("label") and state["label"].get("wine_name"):
                title += f": {state['label'].get('producer') or ''} {state['label']['wine_name']}".rstrip()
            col_word, col_pdf, _ = st.columns([1, 1, 3])
            with col_word:
                st.download_button("Download Word report",
                                   report_to_docx(result["report"], title, footer) if ready else b"",
                                   file_name="wine_report.docx", disabled=not ready,
                                   mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            with col_pdf:
                st.download_button("Download PDF report",
                                   report_to_pdf(result["report"], title, footer) if ready else b"",
                                   file_name="wine_report.pdf", disabled=not ready, mime="application/pdf")
            if not ready:
                st.caption("Enter a reviewer name and tick the approval box to enable the downloads "
                           "and saving to the wine database.")
            # Save the approved wine to the importer's database (used by Batch mode).
            if st.button("Save to wine database", disabled=not ready or not state.get("label"),
                         key=f"save_{form_id}"):
                comparison = state.get("comparison") or compare_markets(
                    state["label"], state.get("ex_cellar_zar"), state["assumptions"])
                saved = save_to_wine_database(
                    state["label"], reviewer, state.get("ex_cellar_zar"), state.get("target_shelf_price_eur"),
                    state.get("compliance"), comparison,
                    input_source="label photos" if state.get("images") else "entered label facts")
                if saved["ok"]:
                    st.success(f"Wine {saved['action']} in the database as {saved['wine_id']}. "
                               "Find it in the Batch mode tab.")
                else:
                    st.error(saved["error"])

    # ---------- tab 2: batch mode ----------
    with tab_batch:
        st.write("Check many wines at once, either from a CSV file or from your wine database (wines "
                 "saved after approval). Batch mode runs the rule checks and price calculations only, "
                 "without Gemma, so it is instant and uses no API quota. Open a single wine in "
                 "\"Assess a wine\" for the full agent report.")

        def show_batch_summary(rows: list[dict], file_name: str) -> None:
            """Summary counts, one row per wine, and a CSV download."""
            table = pd.DataFrame(run_batch(rows, assumptions))
            verdicts = table["ROI verdict"].value_counts() if "ROI verdict" in table else {}
            c1, c2, c3 = st.columns(3)
            c1.metric("Ready for Ireland", int(verdicts.get("READY", 0)))
            c2.metric("Not ready", int(verdicts.get("NOT READY", 0)))
            c3.metric("Need a human check", int(verdicts.get("NEEDS HUMAN CHECK", 0)))
            st.dataframe(table, hide_index=True, width="stretch")
            st.download_button("Download summary (CSV)", table.to_csv(index=False).encode("utf-8"),
                               file_name=file_name, mime="text/csv")

        batch_source = st.radio("Wine list", ["Use my wine database", "Upload a CSV"], horizontal=True,
                                key="batch_source")
        if batch_source == "Use my wine database":
            database = load_wine_database()
            if not database:
                st.info("Your wine database is empty. Run the agent on a wine, approve the report under "
                        "Human review, and click \"Save to wine database\".")
            else:
                names = {r["wine_id"]: f"{r['wine_id']}: {r.get('producer') or ''} {r.get('wine_name') or ''} "
                                       f"{r.get('vintage') or ''} (approved {r.get('approved_on')})".replace("  ", " ")
                         for r in database}
                chosen = st.multiselect(f"Wines to include ({len(database)} in the database)", list(names),
                                        default=list(names), format_func=names.get, key="batch_db_wines")
                st.download_button("Download the whole database (CSV)", WINE_DATABASE_FILE.read_bytes(),
                                   file_name="wine_database.csv", mime="text/csv")
                if chosen:
                    show_batch_summary([r for r in database if r["wine_id"] in chosen],
                                       "wine_database_summary.csv")
                else:
                    st.caption("Select at least one wine to see the summary.")
        else:
            template = PROJECT_DIR / "data" / "test_wines.csv"
            if template.exists():
                st.download_button("Download an example CSV (the six test wines)", template.read_bytes(),
                                   file_name="wine_batch_template.csv", mime="text/csv")
            upload = st.file_uploader("Wine list (CSV)", type=["csv"], key="batch_csv")
            if upload is not None:
                import io
                rows = list(csv.DictReader(io.StringIO(upload.getvalue().decode("utf-8-sig"))))
                missing = [c for c in ("abv_percent", "style") if rows and c not in rows[0]]
                if not rows:
                    st.warning("The file has no wine rows.")
                elif missing:
                    st.error(f"The CSV is missing these columns: {', '.join(missing)}. "
                             "Use the example CSV as a template.")
                else:
                    show_batch_summary(rows, "wine_batch_results.csv")

    # ---------- tab 3: browse and search the knowledge base ----------
    with tab_kb:
        st.write("These are the documents the agent retrieves rules from (RAG).")
        query = st.text_input("Search the rules", placeholder="e.g. How much tax is charged on bubbly wine?")
        if query and agent:
            found = agent.retriever.search(query)
            st.caption(f"Method: {found['method']} · confidence: {found['confidence']}")
            if not found["results"]:
                st.warning("No relevant rules found in the knowledge base.")
            for r in found["results"]:
                with st.expander(f"{r['score']:.2f} · {r['doc_title']} › {r['section']}"):
                    st.markdown(r["text"])
                    st.caption(f"Source: {r['source']} (verified {r['last_verified']})")
        for path in sorted(KNOWLEDGE_BASE_DIR.glob("*.md")):
            meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
            with st.expander(meta.get("title", path.stem)):
                st.markdown(body)
                st.caption(f"Source: {meta.get('source')} · last verified {meta.get('last_verified')}")


if __name__ == "__main__":
    # `streamlit run wine_agent.py` starts the interface. Running it with plain
    # `python wine_agent.py` just explains how to start it.
    from streamlit.runtime import exists as running_in_streamlit
    if running_in_streamlit():
        main()
    else:
        print("Start the interface with:  streamlit run wine_agent.py")
