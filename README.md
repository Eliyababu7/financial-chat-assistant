# Financial Chat Assistant

A Python document Q&A prototype for finance-related FAQs. The original local experiment used Streamlit, LangChain RetrievalQA, Chroma, OpenAI embeddings and GPT-4o, with a separate Tavily search. **The original application files are not published here.** The runnable walkthrough below is a separate AI-assisted follow-up. It does not call an LLM or reproduce the original app's answers.

## Worked example

**Public document:** [U.S. SEC: EDGAR Application Programming Interfaces](https://www.sec.gov/search-filings/edgar-application-programming-interfaces). Three short passages are indexed below, with the public-access sentence quoted directly and the other two paraphrased. This is a fixed snapshot, not a live feed or financial advice.

The demo ranks passages by matching non-stopword terms. It returns the top passage verbatim as an extractive answer if the score is at least two and no other passage ties; otherwise it abstains. These are the actual outputs from the code below:

| Question | Retrieved passage | Answer | What happened |
| --- | --- | --- | --- |
| Do these public APIs require authentication or API keys? | `public-access` (6 matching terms) | “These APIs do not require any authentication or API keys to access.” | The source directly supports the answer. |
| What is Apple's current share price? | No passage (best score 0) | “The supplied passages do not support an answer.” | The demo abstains. |
| How do I rotate authentication keys for these APIs? | `public-access` (4 matching terms) | “These APIs do not require any authentication or API keys to access.” | **Partial failure:** a related passage was returned, but it does not provide instructions for rotating keys. A high retrieval score is not proof that a passage answers the question. |

The original prototype indexed the whole FAQ file as one document. That offers no good way to isolate the supporting sentence, and its code has no explicit evidence gate before calling the model. The examples above test the local extraction rule only, not GPT-4o, Chroma, Tavily or the original UI. A next test would add paraphrases and near misses to check whether an answerability check reduces false matches without discarding valid answers.

### Reproduce locally

Save this block as `worked_example.py` and run `python worked_example.py`. It uses only the Python standard library and needs no API keys or network access.

```python
import re

PASSAGES = {
    "public-access": "These APIs do not require any authentication or API keys to access.",
    "filing-history": "Filing history is available by entity using its 10-digit CIK.",
    "bulk-data": "Bulk JSON downloads are rebuilt nightly.",
}
STOP = set("a an are by do does for how i is it of or the to what which at".split())


def terms(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP


def run(question):
    query = terms(question)
    ranked = sorted(
        ((len(query & terms(p)), key, p) for key, p in PASSAGES.items()),
        key=lambda row: (-row[0], row[1]),
    )
    score, key, passage = ranked[0]
    if score < 2 or score == ranked[1][0]:
        return score, None, "The supplied passages do not support an answer."
    return score, key, passage


for question in (
    "Do these public APIs require authentication or API keys?",
    "What is Apple's current share price?",
    "How do I rotate authentication keys for these APIs?",
):
    print(question)
    print(run(question))
```
