"""
test_setup.py - Step 1 smoke test for the SA Wine -> Ireland agent.

Checks that:
  1. your API key is found,
  2. Gemma answers a text prompt, and
  3. Gemma can read a wine label photo.

Run from the project folder:
    python test_setup.py                          (text test only)
    python test_setup.py sample_labels/my.jpg     (text + image test)
"""
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# Gemma models served through the Gemini API (Google AI Studio), in order of preference.
# If one is busy (503 "high demand"), we wait briefly and then try the next one.
MODEL_IDS = ["gemma-4-31b-it", "gemma-4-26b-a4b-it", "gemma-3-27b-it"]


def get_client() -> genai.Client:
    """Load the API key from .env and return a Gemini API client."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_YOUR_API_KEY_HERE":
        sys.exit("No API key found. Copy .env.example to .env and add your AI Studio key.")
    return genai.Client(api_key=api_key)


def ask_gemma(client: genai.Client, contents) -> str:
    """Send a request to Gemma, retrying and falling back to another model if busy."""
    for model_id in MODEL_IDS:
        for attempt in range(1, 3):  # up to 2 tries per model
            try:
                response = client.models.generate_content(model=model_id, contents=contents)
                print(f"   (answered by {model_id})")
                return response.text.strip()
            except errors.ServerError as e:  # 5xx: Google's servers are busy
                print(f"   {model_id} busy (attempt {attempt}): {e.code}. Waiting 5s...")
                time.sleep(5)
            except errors.ClientError as e:  # 4xx: e.g. model not available for this key
                print(f"   {model_id} not usable: {e.code} {e.message}")
                break
    sys.exit("All Gemma models are busy right now. Please try again in a few minutes.")


def test_text(client: genai.Client) -> None:
    """Ask Gemma a simple question to prove the connection works."""
    answer = ask_gemma(
        client, "In one sentence, what is minimum unit pricing for alcohol in Ireland?"
    )
    print("TEXT TEST OK ->", answer, "\n")


def test_image(client: genai.Client, image_path: str) -> None:
    """Send a label photo to Gemma and ask it to read the key fields."""
    path = Path(image_path)
    mime_types = {".png": "image/png", ".heic": "image/heic", ".webp": "image/webp"}
    mime = mime_types.get(path.suffix.lower(), "image/jpeg")  # default: .jpg/.jpeg
    image_part = types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)
    answer = ask_gemma(
        client,
        [
            image_part,
            "Read this wine label. List: producer, wine name, vintage, alcohol %, "
            "volume, country/region of origin, and any allergen statements. "
            "Write 'NOT VISIBLE' for anything you cannot read. Do not guess.",
        ],
    )
    print("IMAGE TEST OK ->\n", answer)


if __name__ == "__main__":
    client = get_client()
    test_text(client)
    if len(sys.argv) > 1:
        test_image(client, sys.argv[1])
    else:
        print("Tip: pass a label photo path to also test image reading.")
