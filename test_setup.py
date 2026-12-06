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
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Gemma model served through the Gemini API (Google AI Studio).
# gemma-4-26b-a4b-it is fast; swap to "gemma-4-31b-it" if you want the larger model.
MODEL_ID = "gemma-4-26b-a4b-it"


def get_client() -> genai.Client:
    """Load the API key from .env and return a Gemini API client."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "PASTE_YOUR_API_KEY_HERE":
        sys.exit("No API key found. Copy .env.example to .env and add your AI Studio key.")
    return genai.Client(api_key=api_key)


def test_text(client: genai.Client) -> None:
    """Ask Gemma a simple question to prove the connection works."""
    response = client.models.generate_content(
        model=MODEL_ID,
        contents="In one sentence, what is minimum unit pricing for alcohol in Ireland?",
    )
    print("TEXT TEST OK ->", response.text.strip(), "\n")


def test_image(client: genai.Client, image_path: str) -> None:
    """Send a label photo to Gemma and ask it to read the key fields."""
    path = Path(image_path)
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    image_part = types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=[
            image_part,
            "Read this wine label. List: producer, wine name, vintage, alcohol %, "
            "volume, country/region of origin, and any allergen statements. "
            "Write 'NOT VISIBLE' for anything you cannot read. Do not guess.",
        ],
    )
    print("IMAGE TEST OK ->\n", response.text.strip())


if __name__ == "__main__":
    client = get_client()
    test_text(client)
    if len(sys.argv) > 1:
        test_image(client, sys.argv[1])
    else:
        print("Tip: pass a label photo path to also test image reading.")
