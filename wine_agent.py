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

API KEY: this file never contains a real key. Put your key in a file called
.env as:  GEMINI_API_KEY=YOUR_API_KEY_HERE   (see .env.example)

File layout (sections are added step by step):
  Section 1  Configuration
  Section 2  Gemma client with retry and model fallback
  Section 3  Knowledge base: loading and chunking documents
  Section 4  RAG retrieval: semantic search (embeddings) + keyword fallback
  Section 5  Agent tools: label reading, compliance checks, tax and pricing
  Section 6  Agent loop and safeguards      (Step 5 - coming next)
  Section 7  Streamlit user interface       (Step 6)
===============================================================================
"""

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

# Embedding model used to turn text into vectors for semantic search.
# Gemma generates the answers; this smaller model only measures text similarity.
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768

TOP_K_RESULTS = 4             # how many knowledge-base passages to retrieve
MIN_RELEVANCE_SCORE = 0.65    # tuned on test questions: relevant >= 0.67, off-topic (Japan) 0.64
MAX_RETRIES_PER_MODEL = 2
RETRY_WAIT_SECONDS = 5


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


def call_gemma(client: genai.Client, contents, config: types.GenerateContentConfig | None = None):
    """
    Send a request to Gemma. Returns (response, model_id_that_answered).
    Tries each model in GEMMA_MODELS, retrying busy models before moving on.
    Raises RuntimeError if every model fails, so the caller can tell the user.
    """
    last_error = None
    for model_id in GEMMA_MODELS:
        for attempt in range(1, MAX_RETRIES_PER_MODEL + 1):
            try:
                response = client.models.generate_content(
                    model=model_id, contents=contents, config=config
                )
                return response, model_id  # also report which model answered
            except errors.ServerError as e:      # 5xx: server busy -> wait and retry
                last_error = e
                time.sleep(RETRY_WAIT_SECONDS)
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

# Default commercial assumptions (doc 10). These are NOT law and can be changed in the UI.
DEFAULT_ZAR_PER_EUR = 20.0         # exchange rate assumption - update to the current rate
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
"""


def read_wine_label(client: genai.Client, image_bytes: bytes, mime_type: str = "image/jpeg") -> dict:
    """
    TOOL: Extract label facts from one or more photos using Gemma's vision ability.
    The JSON answer is validated against LabelData; invalid answers are retried
    once and then rejected, so malformed model output never reaches the checks.
    """
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    last_problem = ""
    for _ in range(2):
        prompt = LABEL_READING_PROMPT + (f"\nYour previous answer was invalid: {last_problem}" if last_problem else "")
        response, model_used = call_gemma(client, [image_part, prompt])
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
    presence("Category of wine stated", L.category_term and True, doc05,
             "No category term such as 'Wine' found.")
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
