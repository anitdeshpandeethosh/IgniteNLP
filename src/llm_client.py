"""Wrapper around the Gemini API. All LLM calls in the project go through here."""

import os
import json
import google.generativeai as genai


def _get_model() -> genai.GenerativeModel:
    """Configure and return the Gemini model. Uses GEMINI_API_KEY env var."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Get a key at https://aistudio.google.com/apikey"
        )
    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.5-flash")


def call_llm(prompt: str, system_instruction: str | None = None) -> str:
    """Send a prompt to the Gemini API and return the text response.

    Args:
        prompt: The user prompt to send.
        system_instruction: Optional system-level instruction for the model.

    Returns:
        The model's text response.
    """
    if system_instruction:
        model = genai.GenerativeModel(
            "gemini-2.5-flash",
            system_instruction=system_instruction,
        )
        api_key = os.environ.get("GEMINI_API_KEY")
        genai.configure(api_key=api_key)
    else:
        model = _get_model()

    response = model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            temperature=0.1,
            max_output_tokens=8192,
        ),
    )
    return response.text


def call_llm_json(prompt: str, system_instruction: str | None = None) -> dict:
    """Send a prompt and parse the response as JSON.

    The prompt should instruct the model to respond with valid JSON only.

    Returns:
        Parsed JSON dict.

    Raises:
        ValueError: If the response cannot be parsed as JSON.
    """
    raw = call_llm(prompt, system_instruction)

    # Strip markdown code fences if present
    cleaned = raw.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"LLM response is not valid JSON. Raw response:\n{raw[:500]}"
        ) from e
