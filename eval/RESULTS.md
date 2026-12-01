# Accuracy test (labeled_set.json, 01 Dec 2026)

**Overall: 33/42 = 79%**

| Group | Questions | Handled correctly | For the right reason |
|---|---|---|---|
| GOOD | 21 | 16 | 16 |
| WRONG_KEY | 8 | 6 | 6 |
| HALLUCINATION | 7 | 7 | 5 |
| BAD_DISTRACTOR | 6 | 4 | 4 |

- Bad questions caught: **17/21**
- Good questions wrongly failed: **5/21** (clean PASS: 11/21)
- Evidence found on the right page: 20/21
- Wrong answer keys where the checker named the correct option: 6/8
- Speed: 1.00 s per question on a laptop CPU, no internet

## Misses

- `g1` (GOOD): got FAIL UNGROUNDED - Which of these is a homogeneous mixture?
- `g2` (GOOD): got FAIL CONTRADICTED,NEAR_DUPLICATE,GRAMMAR_CUE - Mass by volume percentage tells us how many grams of solute are present in:
- `g10` (GOOD): got FAIL UNGROUNDED - Which town in Uttar Pradesh is known as the perfume capital of India?
- `g12` (GOOD): got FAIL UNGROUNDED - When mustard oil and water stand in a separating funnel, which forms the upper layer?
- `g16` (GOOD): got FAIL UNGROUNDED - The paperfuge can help detect which diseases in remote areas?
- `w3` (WRONG_KEY): got PASS  - In a separating funnel with mustard oil and water, which layer does water form?
- `w5` (WRONG_KEY): got WARN AMBIGUOUS - What is the particle size of a solute in a solution?
- `u1` (HALLUCINATION): got FAIL WRONG_KEY - At what temperature does ethanol boil?
- `u2` (HALLUCINATION): got FAIL CONTRADICTED - In which year was the paperfuge invented?
- `d3` (BAD_DISTRACTOR): got PASS  - When vapour cools and changes back into a solid without becoming a liquid, the process is called:
- `d5` (BAD_DISTRACTOR): got WARN AMBIGUOUS - In laboratories, the process of forming crystals from a saturated solution is called:
