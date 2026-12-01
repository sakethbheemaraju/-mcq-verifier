# Accuracy test (heldout_set.json, 01 Dec 2026)

**Overall: 22/26 = 85%**

| Group | Questions | Handled correctly | For the right reason |
|---|---|---|---|
| GOOD | 14 | 11 | 11 |
| WRONG_KEY | 4 | 4 | 4 |
| HALLUCINATION | 4 | 4 | 3 |
| BAD_DISTRACTOR | 4 | 3 | 3 |

- Bad questions caught: **11/12**
- Good questions wrongly failed: **3/14** (clean PASS: 11/14)
- Evidence found on the right page: 13/14
- Wrong answer keys where the checker named the correct option: 4/4
- Speed: 0.69 s per question on a laptop CPU, no internet

## Misses

- `h7` (GOOD): got FAIL UNGROUNDED - What forms when a hot saturated copper sulfate solution is allowed to cool slowly without disturbing it?
- `h8` (GOOD): got FAIL UNGROUNDED - The Mawsmai Cave, known for its natural crystal formations, is located in:
- `h9` (GOOD): got FAIL UNGROUNDED,LONGEST_ANSWER_CUE - The gaseous fraction from a petroleum refinery is filled in steel cylinders and used as domestic fuel in the form of:
- `hh2` (HALLUCINATION): got FAIL WRONG_KEY - What is the density of mustard oil?
- `hd4` (BAD_DISTRACTOR): got FAIL CONTRADICTED - Which technique separates the different colours in black sketch-pen ink?
