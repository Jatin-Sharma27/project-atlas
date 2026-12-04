# Blind answer labelling for the abstract tasks (plan item 3, prepared 3 Dec 2026)

**Why:** our LLM result (+19 pts on 7 houses) is set aside because the same people who built the method also wrote the
answer key (`scripts/propose_answers.py`). Two team members who have NOT seen that key or any result label the answers
independently; the runs are then re-scored with their key.

## For each labeller (about 20-30 minutes)

1. Open **your own** file: `labeller_A.csv` or `labeller_B.csv`. Do not open the other file, `data/tasks/`,
   `scripts/propose_answers.py`, `docs/rounds.md` or any result, and do not discuss your choices until both are done.
2. Each row is an object category found in the 8 test houses (325 in all). Each column is a task, for example
   "find a place to rest".
3. Put **Y** in a cell if a typical person would use that object, as it stands, for that purpose. Judge from the
   category name alone (you will not see the object). Leave the cell **empty** for no. Put **?** only if you
   cannot decide.
4. Most cells are empty. A row can have Y in several columns, or in none.
5. Save the file under the same name and return it.

## Fixed before labelling (do not change after the sheets come back)

- Answer key = categories **both** labellers mark Y. Sensitivity check: categories **either** marks Y. "?" counts as no.
- Agreement reported per task as Cohen's kappa (A vs B), and each labeller vs our old key.
- All 396 existing episodes (7 houses x 3 variants: paper, ours, ours + LLM words) are re-scored with the new key; the
  claim "LLM words help" stands only if the paired gain stays positive with McNemar p < 0.05 under the both-Y key.
- Labeller names and dates go in `labelling/labellers.txt` (not in this repository's results).
