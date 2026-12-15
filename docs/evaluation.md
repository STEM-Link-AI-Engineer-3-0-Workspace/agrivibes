
# Case 7 â€” AgriVibe Evaluation Report

**Report date:** 15 December 2026
**Project:** AgriVibe
**Evaluation scope:** Language layer, multilingual handling, agent orchestration, field-context retrieval, weather retrieval, and knowledge retrieval.

---

## 1. Executive Summary

Case 7 evaluates AgriVibe's ability to understand multilingual farmer queries, preserve important agricultural information, classify questions, coordinate specialist agents, and generate appropriate responses.

The automated evaluation suite and unit tests passed. Twelve manual scenarios were also tested through the local Docker application.

### Evaluation results

| Evaluation | Result |
|---|---:|
| Automated golden-set evaluations | 15/15 passed |
| Unit tests | 72/72 passed |
| Manual evaluations | 11 passed |
| Manual evaluations | 1 inconclusive |
| Manual failures | 0 |

**Important deployment limitation:** Manual evaluations were performed using the local Docker application. They do not satisfy the requirement for 12 manual evaluations through a publicly deployed application.

---

## 2. Automated Evaluation

### Golden-set evaluation

Command:

```powershell
uv run python -m evals.run_evals --set full --runs 1 --no-langfuse
```

Results:

- Total evaluation cases: 15
- Passed: 15
- Failed: 0
- Overall score: 1.00

The full golden set was used rather than the default smoke evaluation set.

### Unit tests

Command:

```powershell
uv run pytest
```

Results:

- Passed: 72
- Failed: 0

---

## 3. Manual Evaluation

Twelve manual scenarios were executed through the local Docker frontend.

| No. | Scenario | Result |
|---|---|---|
| 1 | Sinhala field advisory | PASS |
| 2 | Mixed Sinhala-English rainfall query | PASS |
| 3 | Sinhala field condition and disease query | PASS |
| 4 | Missing field clarification | INCONCLUSIVE |
| 5 | Sinhala fertilizer subsidy knowledge query | PASS |
| 6 | Numeric and measurement preservation | PASS |
| 7 | Exact field ID preservation | PASS |
| 8 | Ambiguous mixed-language field condition | PASS |
| 9 | English irrigation decision workflow | PASS |
| 10 | English field condition workflow | PASS |
| 11 | English fertilizer subsidy knowledge workflow | PASS |
| 12 | Mixed-language NDVI and rainfall workflow | PASS |

### Manual test observations

#### Test 1 â€” Sinhala field advisory

The system understood a Sinhala question about fertilizer application for the Minneriya paddy field. It returned field information, NDVI findings, rainfall information, and an inspection recommendation in Sinhala.

**Result:** PASS

#### Test 2 â€” Mixed Sinhala-English rainfall query

The system understood a mixed-language question about rainfall over the previous seven days and returned 52.7 mm of rainfall and six rainy days.

**Result:** PASS

#### Test 3 â€” Sinhala field condition and disease query

The system provided field-condition information without claiming that satellite data could independently diagnose a crop disease. It highlighted poor satellite data quality and recommended physical inspection.

**Result:** PASS

#### Test 4 â€” Missing field clarification

The question did not explicitly identify a field. The system resolved the Minneriya field.

However, the available evidence did not establish whether Minneriya was the only registered field for the farmer. Therefore, it was not possible to determine whether automatic field selection was correct or whether clarification should have been requested.

**Result:** INCONCLUSIVE

#### Test 5 â€” Sinhala fertilizer subsidy knowledge query

The system classified the question as a knowledge request and used the knowledge specialist. It distinguished available historical subsidy information from unconfirmed future-season information.

**Result:** PASS

#### Test 6 â€” Numeric and measurement preservation

The query included a rainfall amount of 20 mm and a period of 48 hours. The system preserved both values and explained that irrigation requirements also depend on crop stage, soil moisture, and drainage.

**Result:** PASS

#### Test 7 â€” Exact field ID preservation

The system correctly preserved the field identifier `SL-PADDY-MINNERIYA` and included it in its response.

Backend logs confirmed requirement classification, requirement saving, and specialist-agent execution.

**Result:** PASS

#### Test 8 â€” Ambiguous mixed-language field condition

The system understood a mixed Sinhala-English request asking it to check the field's current condition. It classified the request as `field_condition` and called the farm-context and weather specialists.

The logs confirmed the field identifier, although they did not independently establish whether it was freshly resolved or retained from context.

**Result:** PASS

#### Test 9 â€” English irrigation decision workflow

The system classified an English irrigation question as `decision` and coordinated the farm-context, weather, knowledge, and advisory specialists.

The response included satellite reliability limitations and recommended checking field water level and soil moisture directly.

**Result:** PASS

#### Test 10 â€” English field-condition workflow

The system classified the request as `field_condition` and called the farm-context and weather specialists.

It returned NDVI information, field uniformity, satellite quality, and rainfall findings.

**Result:** PASS

#### Test 11 â€” English fertilizer subsidy knowledge workflow

The system classified the request as `knowledge` and called the knowledge specialist.

It distinguished the available historical subsidy information from an unconfirmed 2026/27 Maha subsidy decision.

The answer was limited by the policy record's information date of 3 October 2026.

**Result:** PASS

#### Test 12 â€” Mixed-language NDVI and rainfall workflow

Input:

```text
à¶¸à¶œà·š Minneriya paddy field à¶‘à¶šà·š NDVI growth à¶‘à¶š improve à·€à·™à¶½à·à¶¯? Also check rainfall for the last 7 days.
```

The system correctly:

- Understood the mixed Sinhala-English agricultural query.
- Classified it as `field_condition`.
- Identified `SL-PADDY-MINNERIYA`.
- Saved the extracted requirements.
- Called `ask_farm_context_agent`.
- Called `ask_weather_agent`.
- Returned the combined findings in Sinhala.
- Completed the API request with HTTP 200.

The system reported:

- Previous seven-day NDVI: approximately 0.543.
- Current seven-day NDVI: approximately 0.465.
- NDVI change: -14.2%.
- Satellite observations: 2 valid observations.
- Average cloud cover: 86.3%.
- Rainfall over the previous seven days: 32.1 mm.
- Rainy days: 5.
- Forecast rainfall over the next 48 hours: 3.7 mm.

The response appropriately warned that the satellite reading had poor reliability.

**Result:** PASS

---

## 4. Implementation Improvements

The following implementation changes were made during Case 7:

1. Improved translation handling to protect complete dates and citations before translating standalone numbers.
2. Updated advisory prompts to preserve dates, timing, quantities, measurements, and field identifiers.
3. Updated orchestrator prompts to preserve exact field identifiers in final responses.
4. Improved deterministic field ID recovery.
5. Updated golden evaluation cases to test mixed-language orchestration and expected specialist-agent behaviour.
6. Updated the frontend API client to provide the required farmer identifier in fullstack mode.
7. Updated conversation handling to avoid unsupported saved-conversation endpoints.
8. Configured the Docker frontend to use the fullstack backend.

---

## 5. Identified Limitations and Risks

### Satellite data quality

Some manual evaluations returned poor-quality satellite readings because of limited valid observations and high cloud coverage.

The system should continue to communicate these limitations clearly and avoid presenting unreliable NDVI readings as definitive crop-health diagnoses.

### Field resolution

Manual Test 4 was inconclusive because the available evidence did not establish whether the farmer had multiple registered fields.

### Advisory wording

Some irrigation responses used overly definitive wording such as "do not irrigate" despite insufficient direct soil-moisture information.

Recommendations should emphasize checking actual field water levels and soil moisture before making irrigation decisions.

### Knowledge freshness

The fertilizer subsidy evaluation used a policy record dated 3 October 2026. It does not establish that the information is current beyond that date.

### Public deployment

The local Docker application was successfully tested, but local execution is not equivalent to public deployment.

Public deployment and deployment-based manual validation remain outstanding.

---

## 6. Overall Evaluation

The automated golden-set evaluation achieved 15/15 passes, and the unit-test suite achieved 72/72 passes.

Manual testing demonstrated successful multilingual understanding, question classification, field identification, specialist-agent coordination, numeric preservation, and response generation.

Of the twelve manual scenarios, eleven passed and one remained inconclusive.

The results demonstrate successful local evaluation of the Case 7 implementation. However, the case cannot be considered fully complete until the application is publicly deployed, the twelve manual scenarios are validated against the deployed application, and the remaining deployment requirements are verified.

---

## 7. Final Status

| Requirement | Status |
|---|---|
| Automated golden-set evaluation | PASS |
| Unit tests | PASS |
| Twelve local manual scenarios | 11 PASS, 1 INCONCLUSIVE |
| Evaluation report | Documented |
| CI evaluation gate | Pending verification |
| Public deployment | Pending |
| Twelve manual evaluations on deployed application | Pending |
| Application availability until viva | Pending |

**Overall Case 7 status: IN PROGRESS**
