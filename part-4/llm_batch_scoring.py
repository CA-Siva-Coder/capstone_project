import json
import os
import re

import pandas as pd
import requests
from jsonschema import ValidationError, validate


DATASET_FILE = "cleaned_data.csv"
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


ASSESSMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "risk_tier": {"type": "string", "enum": ["low", "medium", "high"]},
        "flag_for_review": {"type": "boolean"},
        "primary_signal": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "recommended_action": {"type": "string"},
    },
    "required": [
        "risk_tier",
        "flag_for_review",
        "primary_signal",
        "confidence",
        "recommended_action",
    ],
    "additionalProperties": False,
}


FALLBACK_ASSESSMENT = {
    "risk_tier": None,
    "flag_for_review": None,
    "primary_signal": None,
    "confidence": None,
    "recommended_action": None,
}


def load_env_file(file_name=".env"):
    if not os.path.exists(file_name):
        return

    with open(file_name, "r", encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file()


SYSTEM_PROMPT = """
You are a banking risk review assistant. Score loan applicant records using the rubric below.
Return only valid JSON. Do not add markdown, comments, or extra text.

Rubric:
- low risk: strong CIBIL score, stable income, and loan amount looks reasonable compared with income.
- medium risk: mixed signals, such as average CIBIL score, moderate loan burden, or unclear repayment strength.
- high risk: weak CIBIL score, very high loan burden, or signs that the applicant should be manually reviewed.
- flag_for_review should be true when the case has high risk or mixed signals that need human review.
- confidence should be high only when the record has clear signals.

Worked example:
Input:
{
  "no_of_dependents": 1,
  "education": "Graduate",
  "self_employed": "No",
  "income_annum": 8500000,
  "loan_amount": 18000000,
  "loan_term": 10,
  "cibil_score": 760,
  "residential_assets_value": 9000000,
  "commercial_assets_value": 4000000,
  "luxury_assets_value": 12000000,
  "bank_asset_value": 6000000,
  "loan_status": "Approved"
}
Output:
{
  "risk_tier": "low",
  "flag_for_review": false,
  "primary_signal": "Strong CIBIL score and loan amount appears manageable compared with income.",
  "confidence": "high",
  "recommended_action": "Proceed with normal approval documentation."
}
""".strip()


def print_section(title):
    print(f"\n--- {title} ---")


def has_pii(text):
    email_pattern = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
    phone_pattern = r"\b\d{10}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"
    return bool(re.search(email_pattern, text) or re.search(phone_pattern, text))


def call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=512):
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")

    if not api_key:
        print("API key missing. Set LLM_API_KEY or OPENAI_API_KEY before running.")
        return None

    if api_key.startswith("sk-or-"):
        api_url = os.getenv("LLM_API_URL", OPENROUTER_API_URL)
        model = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
    else:
        api_url = os.getenv("LLM_API_URL", OPENAI_API_URL)
        model = os.getenv("LLM_MODEL", "gpt-5-mini")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    response = requests.post(api_url, headers=headers, json=payload)

    if response.status_code != 200:
        print("LLM API call failed.")
        print("Status code:", response.status_code)
        print("Response:", response.text)
        return None

    return response.json()["choices"][0]["message"]["content"]


def safe_call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=512):
    if has_pii(user_prompt):
        print("Input blocked: PII detected.")
        return None

    return call_llm(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def parse_and_validate_response(raw_response):
    if raw_response is None:
        return FALLBACK_ASSESSMENT.copy(), "fail: no response"

    try:
        parsed = json.loads(raw_response.strip())
    except json.JSONDecodeError as error:
        print("JSON parsing failed:", error)
        return FALLBACK_ASSESSMENT.copy(), f"fail: JSON error - {error}"

    try:
        validate(instance=parsed, schema=ASSESSMENT_SCHEMA)
    except ValidationError as error:
        print("Schema validation failed:", error.message)
        return FALLBACK_ASSESSMENT.copy(), f"fail: schema error - {error.message}"

    return parsed, "pass"


def make_user_prompt(record):
    return (
        "Score this loan applicant record using the required JSON schema.\n"
        "Return only the JSON assessment.\n\n"
        f"Input record:\n{json.dumps(record, indent=2)}"
    )


def load_three_records():
    df = pd.read_csv(DATASET_FILE)
    df.columns = df.columns.str.strip()

    useful_columns = [
        "no_of_dependents",
        "education",
        "self_employed",
        "income_annum",
        "loan_amount",
        "loan_term",
        "cibil_score",
        "residential_assets_value",
        "commercial_assets_value",
        "luxury_assets_value",
        "bank_asset_value",
        "loan_status",
    ]

    records = df[useful_columns].head(3).to_dict(orient="records")
    return records


def test_api_connection():
    print_section("API Test")

    test_response = safe_call_llm(
        system_prompt="You are a test assistant. Reply with only the requested word.",
        user_prompt="Reply with only the word: hello",
        temperature=0.0,
        max_tokens=20,
    )

    print("Test response:", test_response)


def test_pii_guardrail():
    print_section("PII Guardrail Test")

    blocked_input = "Applicant email is test@example.com and income is 5000000."
    clean_input = "Applicant has income of 5000000 and CIBIL score of 740."

    print("Email input test:")
    blocked_response = safe_call_llm(
        system_prompt="Reply with valid JSON only.",
        user_prompt=blocked_input,
        temperature=0.0,
        max_tokens=50,
    )
    print("Blocked test response:", blocked_response)

    print("\nClean input test:")
    clean_response = safe_call_llm(
        system_prompt="Reply with only this JSON: {\"status\":\"allowed\"}",
        user_prompt=clean_input,
        temperature=0.0,
        max_tokens=50,
    )
    print("Clean test response:", clean_response)


def run_batch_scoring(records):
    print_section("Track B: Tabular Record Batch Scoring")

    results = []

    for index, record in enumerate(records, start=1):
        user_prompt = make_user_prompt(record)

        raw_response = safe_call_llm(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=512,
        )
        assessment, validation_status = parse_and_validate_response(raw_response)

        result = {
            "record_number": index,
            "input_record": record,
            "raw_response": raw_response,
            "assessment": assessment,
            "validation_status": validation_status,
            "guardrail_result": "pass",
        }
        results.append(result)

        print(f"\nRecord {index} input:")
        print(json.dumps(record, indent=2))
        print("\nRaw LLM response:")
        print(raw_response)
        print("\nValidation outcome:", validation_status)

    return results


def run_temperature_comparison(records):
    print_section("Temperature A/B Comparison")

    comparisons = []

    for index, record in enumerate(records, start=1):
        user_prompt = make_user_prompt(record)

        output_temp_0 = safe_call_llm(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=512,
        )
        output_temp_07 = safe_call_llm(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.7,
            max_tokens=512,
        )

        comparison = {
            "record_number": index,
            "output_temp_0": output_temp_0,
            "output_temp_07": output_temp_07,
        }
        comparisons.append(comparison)

        print(f"\nRecord {index}")
        print("Output at temperature 0:")
        print(output_temp_0)
        print("\nOutput at temperature 0.7:")
        print(output_temp_07)

    return comparisons


def main():
    records = load_three_records()

    test_api_connection()
    test_pii_guardrail()

    run_batch_scoring(records)
    run_temperature_comparison(records)


main()
