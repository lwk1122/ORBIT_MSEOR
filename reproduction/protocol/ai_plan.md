# Two masked AI reads of a new sample

This diagnostic uses two separate OpenAI Codex sessions based on the same GPT-6 model family, launched on 22 December 2026 with no inherited conversation turns. It is an exploratory analysis of a previously prepared sample. No human judgments are represented and no independent model families are compared. Training-set exposure and shared error patterns are possible.

## Input and restrictions

Each session is instructed to read only one assigned packet and its blank form and rubric. It has access to local computation for checking assignments, but is instructed not to consult the other assessor, other records, external materials, online resources or the coordinator. The instructions and separate working directories provide procedural isolation within a shared workspace. We do not claim physical access isolation. No packet includes the reference score, reference answer, original case identifier, explicit split label or an ID shared with the other packet. The solver output is intentionally visible.

The sampling frame comprises the 909 supported records. A within-split uniform draw without replacement allocated 12 records per split, without route or outcome stratification. The Python 3.11.4 random seed is 386592205. A private shuffle assigns distinct pseudonyms and packet orders. This draw is separate from the original blinded review. Its seed and sampling procedure apply only to these two AI sessions. The [original review totals](../data/original_audit.csv) are reported independently.

## Read and lock

The two sessions received the same task and the [original rubric](ai_rubric.md) with separate packet paths. They were asked to read every question, component record, executable formulation and solver return, judge all six fields, and give a specific English rationale for every case, including cases scored fully correct. Insufficient evidence must be documented rather than guessed. The model release beyond the stated family, decoding settings and random seeds for the two sessions are unavailable. No claim of bitwise reproducibility of AI generation is possible.

Before joining reference outcomes, validate the 48 packet-specific identifiers, values and notes per assessor. Require two completed, separately finalized files with recorded digests. Do not impute missing ratings or revise scores after seeing outcomes. Preserve both judgments and all disagreements. Keep any subsequent diagnostic re-solves separate.

## Analysis

Use the 3 × 3 paired table for the overall semantic rating (0 material, 1 minor, 2 preserved), exact agreement and linearly weighted Cohen’s kappa. A primary flag requires at least one overall rating of 0. A stricter flag requires both overall ratings to be 0. Summarize both definitions among reference matches and among mismatches, with descriptive 95% Wilson intervals. Keep solver consistency separate. Compare calculations to an independent implementation. The denominator is a case, never a rating. Equal per-split allocation and shared-model dependence rule out interpreting the figures as population error rates or human inter-rater reliability.
