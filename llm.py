"""The only file that talks to the Gemini API.

Keeping the model call in one small function makes it easy to swap in another
provider later: only this file would need to change.
"""

import os

# Change it in your .env file if Google retires this model or you want another one.
DEFAULT_MODEL = "gemini-2.5-flash-lite"


class LLMError(Exception):
    """Raised when the model cannot be called or returns nothing."""


def ask_gemini(prompt, system_instruction):
    # Imported here so the rest of the project (and its tests) work without the Gemini libraries.
    from dotenv import load_dotenv
    from google import genai
    from google.genai import errors, types

    load_dotenv()  # reads GEMINI_API_KEY (and optionally GEMINI_MODEL) from the .env file
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise LLMError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,  # we want factual, repeatable answers, not creative ones
            ),
        )
    except errors.APIError as error:
        raise LLMError(f"Gemini API error ({error.code}): {error.message}") from error
    except Exception as error:  # no internet, blocked network, timeout...
        raise LLMError(f"Could not reach the Gemini API: {error}") from error

    if not response.text:
        raise LLMError("The model returned an empty answer (it may have been blocked).")
    return response.text.strip()
