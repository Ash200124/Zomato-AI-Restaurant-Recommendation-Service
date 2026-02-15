# Zomato AI Restaurant Recommendation Service — Architecture

## Overview

This document describes the **phase-wise architecture** for the Zomato AI Restaurant Recommendation Service. The system takes **city** and **price** from the user and returns ranked restaurant recommendations using the [Zomato Restaurant Recommendation dataset](https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation) (~51,717 rows, ~574 MB). Recommendations are powered by a **Groq LLM**. **Development** will use a **CLI** first; the interface will move to a **Web UI** later.

---

## Dataset Reference

| Property        | Value                          |
|----------------|---------------------------------|
| **Source**     | Hugging Face Hub                |
| **Dataset**    | `ManikaSaini/zomato-restaurant-recommendation` |
| **Rows**       | 51,717                          |
| **Format**     | Parquet (auto-converted), 152 MB |
| **User inputs**| City, Price (or price range)    |

---

## High-Level Flow

```
[Dataset] → STEP 1 (Load) → STEP 2 (User Input) → STEP 3 (Integrate) → STEP 4 (Recommend) → STEP 5 (Display)
```

---

## STEP 1 — Input the Zomato Data

**Goal:** Load, validate, and make the dataset available for the rest of the pipeline.

### 1.1 Data Acquisition

- **Method:** Use Hugging Face `datasets` to load the dataset (streaming optional for large size).
- **Identifier:** `ManikaSaini/zomato-restaurant-recommendation`.
- **Options:** Load full dataset or by split if the dataset defines splits (train/test).

### 1.2 Loading Options

| Option        | Use case                          | Library / API                          |
|---------------|------------------------------------|----------------------------------------|
| One-time load | Small enough to fit in memory      | `datasets.load_dataset("ManikaSaini/zomato-restaurant-recommendation")` |
| Streaming     | Memory-constrained or very large   | `load_dataset(..., streaming=True)`    |
| Caching       | Repeated runs                     | Use `datasets` cache dir or local copy |

### 1.3 Data Validation & Schema

- **Validate:** Row count, missing values, dtypes.
- **Required for pipeline:** Columns that map to **city** and **price** (or price range), plus any used for ranking (e.g. rating, votes, cuisine).
- **Normalize:** City names (strip, lowercase or standardize), price/price_range to a consistent scale (e.g. 1–4 or low/medium/high).
- **Output of Step 1:** A clean, in-memory (or cached) dataset/DataFrame ready for filtering and recommendation.

### 1.4 Deliverables (Step 1)

- Script/module that loads the dataset from Hugging Face.
- Validation and basic cleaning (nulls, types, normalized city and price).
- Documented schema (column names and types) after inspection.

---

## STEP 2 — User Input

**Goal:** Capture and validate user preferences: **city** and **price**.

### 2.1 Input Specification

| Input   | Type   | Validation / Notes                                      |
|--------|--------|---------------------------------------------------------|
| **City** | String | Non-empty; match against cities present in the dataset |
| **Price** | String or number | Price range (e.g. "1", "2", "3", "4") or "low"/"medium"/"high"; validate against dataset values |

### 2.2 Input Methods (Phased)

- **Development (current):** **CLI only** — command-line arguments or interactive prompts (e.g. `input()` or `argparse`) for `city` and `price`.
- **Later:** Web UI will collect the same inputs (city, price) via form or controls; the input contract remains `{"city": "...", "price": "..."}` so the same validation and pipeline can be reused.

### 2.3 Validation Rules

- Reject empty or invalid city/price.
- Optionally: suggest nearest valid city name (e.g. fuzzy match) if not found.
- Map price to the same representation used in the dataset (e.g. numeric level or category).

### 2.4 Deliverables (Step 2)

- Clear contract: inputs are `city` and `price`.
- Validation logic and error messages.
- Input layer (CLI and/or API request parsing) that outputs a structured object, e.g. `{"city": "...", "price": "..."}`.

---

## STEP 3 — Integrate

**Goal:** Connect the loaded dataset (Step 1) with the user input (Step 2) so that only relevant records are considered for recommendation.

### 3.1 Filtering

- **By city:** Filter rows where the city column matches the user’s city (after normalizing both).
- **By price:** Filter rows where the price (or price_range) column matches the user’s price.

### 3.2 Integration Points

- **Data:** Use the cleaned dataset from Step 1.
- **Input:** Use the validated `city` and `price` from Step 2.
- **Output:** A **filtered subset** of restaurants (same schema as original, fewer rows).

### 3.3 Edge Cases

- No restaurants for (city, price): return empty set and a clear message.
- Very large result set: cap or paginate later (e.g. in Step 4/5).

### 3.4 Deliverables (Step 3)

- Integration function: `(dataset, user_input) → filtered_restaurants`.
- Handled edge cases (no results, too many results).
- Single “integrated” dataset that feeds into the recommendation step.

---

## STEP 4 — Recommendation (Groq LLM)

**Goal:** Use a **Groq-hosted LLM** to rank and select the best restaurants from the integrated (filtered) list and return a short list of top recommendations.

### 4.1 Groq LLM Integration

- **Provider:** [Groq](https://groq.com/) — use Groq’s API to call a chosen model (e.g. Llama, Mixtral, or other Groq-supported models).
- **Role:** The LLM receives the filtered restaurant list (or a summarized subset) plus user context (city, price) and returns a **ranked recommendation list** (and optionally short reasons).
- **Flow:** Build a prompt with (1) user context (city, price), (2) structured or summarized restaurant data (name, rating, cuisine, price, votes, etc.), and (3) instructions to pick and order top-K; call Groq API; parse the model response into a list of recommended restaurants.

### 4.2 Prompt Design

- **System prompt:** Define the assistant as a restaurant recommender; output format (e.g. ordered list, or JSON with restaurant IDs/names and optional reason).
- **User prompt:** Include city, price, and the candidate restaurants (e.g. as a table or JSON). If the filtered set is large, optionally pre-truncate (e.g. top 50 by rating) before sending to the LLM to stay within context limits.
- **Output:** Prefer **structured output** (e.g. JSON array of recommended restaurant names/IDs in order) so Step 5 can display reliably; handle free-text fallback if needed.

### 4.3 Inputs & Outputs

- **Input:** Filtered list from Step 3, user context (city, price), and optional `top_k`.
- **Output:** Ordered list of top-K restaurants (e.g. list of dicts or rows with id, name, city, price, rating, cuisine, and optional LLM-generated reason).

### 4.4 Configuration & Security

- **API key:** Store Groq API key in environment variable (e.g. `GROQ_API_KEY`) or a config file excluded from version control; never hardcode.
- **Model:** Configurable model name (e.g. `llama3-70b-8192` or current Groq model ID) so it can be switched without code change.

### 4.5 Deliverables (Step 4)

- Groq client integration (e.g. `groq` Python SDK or `requests` to Groq API).
- Recommendation function: `(filtered_restaurants, user_context, top_k) → recommended_list`, using the LLM to produce the ordered list.
- Prompt templates and response parsing (to structured list).
- Configurable Groq model and API key handling.

---

## STEP 5 — Display to the User

**Goal:** Present the recommended restaurants to the user in a clear, readable format.

### 5.1 Output Formats (Phased)

| Phase        | Format     | Use case |
|--------------|------------|----------|
| **Development (current)** | **CLI / Console** | Pretty-printed table or numbered list in terminal; optional JSON to stdout for scripting |
| **Later**    | **Web UI** | Same data rendered as cards or table in a web page; API can return JSON for the Web UI to consume |

### 5.2 Content to Show (Minimum)

- Restaurant name.
- City, price (or price range).
- Rating (and optionally votes/review count).
- Cuisine type(s).
- Any other useful fields from the dataset (e.g. address, URL if present).

### 5.3 Behavior

- If no recommendations: show a clear “No restaurants found for this city and price” message.
- If results exist: show top N with consistent formatting.

### 5.4 Deliverables (Step 5)

- **Now (CLI):** Display function: `(recommended_list) → formatted_output` for console (e.g. `rich` or `tabulate` table, or numbered list).
- **Later (Web UI):** Same `recommended_list` structure consumed by the front end for cards/table; optional JSON endpoint for the UI.
- Consistent field selection and naming for user-facing output.
- Handled empty-result case in both CLI and (later) Web UI.

---

## End-to-End Pipeline Summary

| Step   | Name          | Input                    | Output                          |
|--------|---------------|---------------------------|---------------------------------|
| **1**  | Input data    | HF dataset ID / config    | Clean, validated dataset        |
| **2**  | User input    | Raw user input            | Validated `{ city, price }`     |
| **3**  | Integrate     | Dataset + user input      | Filtered restaurant list        |
| **4**  | Recommendation| Filtered list + user context; **Groq LLM** | Ranked top-K recommendations    |
| **5**  | Display       | Recommended list          | CLI (dev); Web UI later         |

---

## Suggested File / Module Mapping (Reference Only)

- **Step 1:** `data/load_dataset.py` or `data/ingest.py`
- **Step 2:** `input/user_input.py` or `api/request_parser.py`
- **Step 3:** `pipeline/integrate.py` or `services/filter_service.py`
- **Step 4:** `recommendation/engine.py` (Groq LLM client, prompts, response parsing)
- **Step 5:** `display/formatter.py` or `api/response_formatter.py`  
- **Orchestration:** `main.py` or `app.py` that runs: load → get input → integrate → recommend → display.

*(No deployment step included, as requested.)*

---

## Technology Suggestions

- **Language:** Python 3.9+.
- **Data:** `datasets` (Hugging Face), `pandas` for cleaning and filtering.
- **Recommendation (Step 4):** **Groq** — use official `groq` Python SDK or REST API; configure `GROQ_API_KEY` and model name.
- **Interface:** **CLI** for development; **Web UI** later (e.g. FastAPI + Jinja/React, or static HTML + fetch).
- **Optional:** `rich` or `tabulate` for CLI tables; FastAPI or Flask when adding Web UI.

---

## Summary

The system is designed in **5 steps**: (1) load and clean Zomato data from Hugging Face, (2) collect and validate user city and price, (3) integrate by filtering the dataset, (4) **recommend using a Groq LLM** to rank and select top-K restaurants from the filtered list, and (5) display results to the user. **Development** uses a **CLI**; the interface will move to a **Web UI** later. No deployment phase is included. One markdown file (`ARCHITECTURE.md`) describes the full architecture.
