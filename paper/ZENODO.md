# Zenodo backup: how to publish

Zenodo needs no endorsement and no review, and it gives a DOI straight away. Use it as the
backup if arXiv stalls, or as an addition. Two records are useful, and you do them in this order.

> A published Zenodo record cannot be deleted. You can upload a new version, but the first
> version, its files and its DOI stay public. Check everything before pressing Publish.

## 1. The paper itself (manual upload, about 5 minutes)

1. Sign in at zenodo.org (the "Log in with GitHub" option works) and choose **New upload**.
2. **Files:** upload the final PDF (the `main.pdf` on the `paper-pdf` branch, or `paper/main.pdf`
   after this change is merged).
3. **Resource type:** Publication, then **Preprint**.
4. **Title:** Reference-Free Reliability Scores Cannot See Corrupted Evidence: A Controlled Test for Numerical Retrieval-Augmented QA in Finance
5. **Authors:** Gandi, Aaron Prakash. Affiliation: Ulster University. Add your ORCID if you have one.
6. **Description:** paste the abstract from `main.tex`, replacing the `\...{}` macros with their values
   in `generated/numbers.tex` and `generated/numbers_evidence.tex` (the same step `ARXIV.md` describes).
7. **Licence:** Creative Commons Attribution 4.0 (CC BY 4.0) is the usual choice for a paper. It is your
   decision, and it cannot be taken back once published.
8. **Keywords:** retrieval-augmented generation; financial question answering; reliability scores;
   evidence corruption; FinQA; TAT-QA.
9. **Related works:** add `https://github.com/aaronsunny007/Financial-NRF` with the relation
   "is supplemented by". Later, when the arXiv paper exists, add its arXiv id with the relation
   "is identical to".
10. **Publish.** Copy the DOI.

## 2. The code archive (GitHub release, about 2 minutes)

The file `.zenodo.json` in the repository root holds the metadata for this record.

1. At zenodo.org -> your account -> GitHub, switch on `aaronsunny007/Financial-NRF`.
2. On GitHub, create a release from `master` with tag `v1.0-paper`. Zenodo archives the release
   automatically within a few minutes and issues its own DOI. Only releases made after you switch
   the repository on are archived, so the existing `dissertation-docs-v1` release will not be.
3. The Zenodo page shows a DOI badge you can add to the README.

## 3. After you have the DOIs

- Put the paper DOI in the README and, if you like, in `CITATION.cff` under `preferred-citation`.
- `CITATION.cff` still has the old dissertation abstract (it mentions `r = -0.10`). Update it to
  describe the paper before you rely on GitHub's "Cite this repository" button.
- If the paper reaches arXiv, add the arXiv id to the Zenodo record as a related identifier.
- Posting to Zenodo and to arXiv is fine. They are separate records. Say in each one that the other exists.
