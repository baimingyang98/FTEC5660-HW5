# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

[Open the public-desk experiment in Colab](https://colab.research.google.com/github/baimingyang98/FTEC5660-HW5/blob/main/FTEC5660-HW5-Colab.ipynb). Add `DEEPSEEK_API_KEY` as a Colab secret and run the notebook to generate the report and submission files.

### Task 2 · Method

```mermaid
flowchart LR
    I[Initial analyst instructions] --> B[Measure baseline on check]
    B --> L[Score current instructions on learn]
    L --> E[Sample mistakes by question type]
    H[Compare formula hypotheses on learn] --> O[Optimizer proposes one formula per type]
    E --> O
    O --> F[Validate formula syntax and learn support]
    F --> C[Score candidate on all check questions]
    C --> D{Strictly higher check accuracy?}
    D -->|Yes| K[Keep candidate]
    D -->|No| P[Retain incumbent]
    K --> L
    P --> E
    K --> T[When stopped, score test once]
    P --> T
```

The loop first scores the plain instructions on the full check set. For each round, it takes up to two mistakes per question type from the current version's learn results, includes the table and both answers, and gives those examples to the optimizer alongside ranked arithmetic hypotheses scored on extractable learn questions. The optimizer proposes a formula per type and is prompted to distinguish signs, scaling, percentage points, and annualization. A proposed formula must pass syntax validation and match at least as many extractable learn answers as the strongest preset hypothesis for its type. The loop evaluates the complete candidate on check and keeps it only if it answers more questions correctly. It stops after five rounds, two consecutive rejections, a perfect check score, a repeated candidate, or the time or call guard. For an unambiguous table lookup, the analyst computes the chosen formula with the course calculator. Otherwise it asks the course model for a numeric formula grounded in the report and uses its numeric answer if the expression cannot be evaluated.

<!-- HW5_EXPERIMENT_START -->
### Public desk experiment

The Colab notebook runs the unchanged course runner with a DeepSeek key and fills this section from the resulting artifacts.
<!-- HW5_EXPERIMENT_END -->

### Task 3 · Reflection

In financial analysis, I would give an AI agent responsibility for producing a traceable calculation and keep responsibility for deciding what the calculation means. Before running the agent, I would write down the question, the units, and which decisions require my approval. I would ask the agent to show the cells and formula behind each answer so that I could verify the work or redo it independently.

I would also protect time to think before consulting the agent. For an unfamiliar table, I would solve one representative question by hand, then compare my reasoning with the agent's. If we disagree, I would check each operand, the denominator, and the sign. I would keep a short record of why we chose an interpretation. This habit would help me notice when a fluent answer conceals a weak assumption, including an assumption I introduced myself.

I would make consequential automation easy to interrupt and reverse. An agent could draft a research note and flag low-confidence results. A named reviewer would decide whether the evidence warrants publishing it and could restore the previous version. I would measure success partly by how readily a colleague could understand, challenge, and reproduce the analysis without the agent.

Building this kind of agent gives me a way to practice revising my own beliefs. I would state what evidence would change my mind, look for a case where my preferred rule fails, and judge the result against a standard I set beforehand. I would use the same habit when reviewing a colleague's work. A correction should identify the specific decision to revisit and give the other person enough information to make that decision themselves.
