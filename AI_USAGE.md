# AI Usage

## Tools Used
- **Gemini 4 Hydrogen**: Used for implementing `nour/drift.py`, `nour/guards.py`, and `nour/service.py`

## What AI Was Asked To Do
- Implement `psi`, `categorical_psi`, and `drift_report` in `nour/drift.py` according to the task specification.
- Implement `find_pii` and `redact` in `nour/guards.py` for Egyptian National IDs and mobile phone numbers across ASCII, Arabic-Indic, and Persian digits.
- Implement `PredictRequest`, `PredictResponse`, `band_for`, `ShortageService`, and `create_app` in `nour/service.py` with strict validation, range checks, fallback handling, PII redaction, and metrics.

## PII Edge Cases Initially Missed & How They Were Discovered
- **Mixed digit scripts and offset preservation**: Replacing non-ASCII digits without preserving 1-to-1 character indices would shift offsets; mapping `٠-٩` and `۰-۹` to ASCII `0-9` via `str.maketrans` keeps character positions identical to the original string.
- **Prefix separators and `+` boundaries**: A naive phone regex misses single spaces/dashes inside the `002` prefix (e.g., `00 2`) or accidentally matches local numbers preceded by a stray `+` (e.g., `+010...` or `++2010...`), which was caught while checking the boundary rules in `README.md`.
- **Calendar date & governorate validation**: Regex alone cannot reject invalid dates like `29` February in a non-leap year or day `31` in a 30-day month; validating `YYMMDD` with `datetime.date` and checking the explicit governorate code set handles this cleanly.
- **Overlapping matches**: Filtering out `PHONE` spans that overlap any valid `NATIONAL_ID` span ensures National IDs always take precedence.

## Manual & Test Checks
- Ran `nour.drift.drift_report` directly via `uv run python` on `data/reference.csv` and `data/current.csv` to obtain the exact PSI values, missing rates, and drifted column list in `DRIFT.md`.
- Reviewed `nour/drift.py`, `nour/guards.py`, and `nour/service.py` against `README.md` and `tests/test_public.py`.

## Fallback Behavior (For Pharmacists)
If the prediction model is unavailable, produces an invalid number, or receives values outside its normal training range, the service automatically switches to our standard rule-based shortage check so you still get a reliable risk score without any interruption.
