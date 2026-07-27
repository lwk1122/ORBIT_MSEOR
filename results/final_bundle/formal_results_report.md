# ORQ Formal Results Bundle

This bundle is generated from archived prediction files. It does not rerun live provider calls.

- Baseline: `direct_minimax_recorded`
- Methods: `direct_minimax_recorded`, `orbit_modeling_fast_current`, `orbit_full_current_archived`, `orbit_full_direct_fallback`, `orbit_no_review_current`, `orbit_no_solver_validation_proxy`

## Overall Raw Pass@1

| Method | Raw Pass@1 | Adjusted Pass@1 |
| --- | ---: | ---: |
| `direct_minimax_recorded` | 0.7152 | 0.7152 |
| `orbit_modeling_fast_current` | 0.5911 | 0.6391 |
| `orbit_full_current_archived` | 0.7070 | 0.7550 |
| `orbit_full_direct_fallback` | 0.8485 | 0.8965 |
| `orbit_no_review_current` | 0.5911 | 0.6391 |
| `orbit_no_solver_validation_proxy` | 0.0811 | 0.1291 |

## Fallback Summary

| Method | Cases | Raw Correct | Adjusted Correct |
| --- | ---: | ---: | ---: |
| `orbit_full_direct_fallback` | 283 | 171 | 171 |

## Cost Proxy

| Method | Runtime Count | Avg Runtime s | P95 Runtime s | Fallback Count |
| --- | ---: | ---: | ---: | ---: |
| `direct_minimax_recorded` | 1208 | 38.776 | 113.355 | 0 |
| `orbit_modeling_fast_current` | 1208 | 31.373 | 180.962 | 0 |
| `orbit_full_current_archived` | 1208 | 37.154 | 180.962 | 0 |
| `orbit_full_direct_fallback` | 1208 | 46.201 | 186.852 | 283 |
| `orbit_no_review_current` | 1208 | 31.373 | 180.962 | 0 |
| `orbit_no_solver_validation_proxy` | 1208 | 37.154 | 180.962 | 0 |

## Files

- `outputs/experiments/orq_formal_20260527_v1/final_bundle/main_accuracy.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/main_accuracy_by_split.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/statistical_tests_raw.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/statistical_tests_adjusted.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/fallback_summary.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/state_partition_paired_audit.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/cost_summary.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/failure_taxonomy_by_prediction.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/prediction_record_schema.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/case_vignette_index.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/audit_sample_frame.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/mamo_easy_unresolved_root_cause_audit.csv`
- `outputs/experiments/orq_formal_20260527_v1/final_bundle/mamo_easy_unresolved_root_cause_summary.csv`
