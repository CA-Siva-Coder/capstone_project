# Part 4: LLM-Powered Feature

For Part 4, I chose **Track B: Tabular Record Batch Scoring**. This matches my loan approval project because the cleaned dataset already has applicant records with income, loan amount, CIBIL score, asset values, and loan status.

The purpose of this part is to send three loan records to an LLM and get back a simple JSON risk assessment for each record.

The API key is not written inside the Python file. I stored it in a local `.env` file:

```text
LLM_API_KEY=your_real_api_key_here
```

I added `.env` to `.gitignore` so the key does not get uploaded to GitHub.

The Python script uses the `requests` library to call the LLM API. It sends the model name, system prompt, user prompt, temperature, and maximum tokens in a JSON request. If the key starts with `sk-or-`, the script uses OpenRouter. Otherwise, it uses the OpenAI URL.

The system prompt tells the LLM to act like a banking risk review assistant. It gives a simple scoring rule for low, medium, and high risk. It also gives exactly one worked example, which is required for Track B.

The user prompt sends one loan record at a time in JSON format and asks the LLM to return only the JSON assessment.

For the main output, I used `temperature=0` because the response needs to follow a fixed JSON format. A low temperature makes the output more consistent. I also tested `temperature=0.7` to compare how the answer changes when the model is allowed to be more flexible.

The expected JSON output has five required fields:

```json
{
  "risk_tier": "low|medium|high",
  "flag_for_review": true,
  "primary_signal": "string",
  "confidence": "low|medium|high",
  "recommended_action": "string"
}
```

The script checks the LLM response using `json.loads()` and `jsonschema.validate()`. If the response is not valid JSON or does not match the schema, the script prints the error and returns a fallback result.

I also added a PII guardrail. Before every LLM call, the script checks for email addresses and phone numbers. If PII is found, the input is blocked and the LLM is not called.

The script runs the full process on three records from `cleaned_data.csv`. For each one, it prints the input record, the raw LLM response, and whether validation passed.

The Part 4 files are:

```text
part4_llm_batch_scoring.py
README_part4.md
cleaned_data.csv
.gitignore
```

The `.env` file stays only on my computer and should not be uploaded.
