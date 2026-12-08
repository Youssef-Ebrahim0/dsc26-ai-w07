# Drift Report

Comparison of `data/reference.csv` and `data/current.csv` using `nour.drift.drift_report` (`threshold = 0.2`):

| Column | Type | PSI | Missing Rate (Ref) | Missing Rate (Cur) | Drifted |
|---|---|---:|---:|---:|---|
| `weeks_of_cover` | numeric | 1.2173 | 0.0000 | 0.0000 | True |
| `supplier_lead_time_days` | numeric | 3.3172 | 0.0000 | 0.0000 | True |
| `orders_last_4w` | numeric | 0.0037 | 0.0000 | 0.0000 | False |
| `supplier_fill_rate` | numeric | 3.7145 | 0.0310 | 0.1567 | True |
| `therapeutic_class` | categorical | 0.0023 | 0.0000 | 0.0000 | False |

**Drifted columns:** `supplier_fill_rate`, `supplier_lead_time_days`, `weeks_of_cover`

## Summary for Dr. Mona

Dr. Mona, three supply-side features shifted sharply between the reference and current months: `supplier_fill_rate` (PSI 3.7145, with missingness jumping from 3.1% to 15.7%), `supplier_lead_time_days` (PSI 3.3172, mean rising from 14.0 to 25.9 days), and `weeks_of_cover` (PSI 1.2173, mean dropping from 7.9 to 5.0 weeks). Meanwhile, `orders_last_4w` (PSI 0.0037) and `therapeutic_class` (PSI 0.0023) remained stable, showing that branch demand and product mix have not changed. Together, these shifts point to an upstream supplier disruption where distributors are delivering smaller, delayed shipments and leaving more fill-rate records unreported. Because the model's inputs have moved far outside its training distribution, the service should rely on `training_ranges` guards to route out-of-range requests to the rule-based fallback and flag elevated fallback rates in `/metrics`. We should also audit why `supplier_fill_rate` is increasingly missing at intake and retrain or recalibrate the model on post-shock data once supply stabilizes.
