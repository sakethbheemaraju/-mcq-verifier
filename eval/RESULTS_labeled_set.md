# Accuracy test (labeled_set.json, 01 Dec 2026)

**Overall: 40/42 = 95%**

| Group | Questions | Handled correctly | For the right reason |
|---|---|---|---|
| GOOD | 21 | 20 | 20 |
| WRONG_KEY | 8 | 7 | 7 |
| HALLUCINATION | 7 | 7 | 5 |
| BAD_DISTRACTOR | 6 | 6 | 6 |

- Bad questions caught: **20/21**
- Good questions wrongly failed: **1/21** (clean PASS: 15/21)
- Evidence found on the right page: 20/21
- Wrong answer keys where the checker named the correct option: 7/8
- Speed: 0.64 s per question on a laptop CPU, no internet

## Misses

- `g2` (GOOD): got FAIL CONTRADICTED,NEAR_DUPLICATE,GRAMMAR_CUE - Mass by volume percentage tells us how many grams of solute are present in:
- `w1` (WRONG_KEY): got WARN WEAK_GROUNDING - Aerated drinks like soda contain which gas dissolved in water?
- `u1` (HALLUCINATION): got FAIL WRONG_KEY - At what temperature does ethanol boil?
- `u2` (HALLUCINATION): got FAIL CONTRADICTED - In which year was the paperfuge invented?
