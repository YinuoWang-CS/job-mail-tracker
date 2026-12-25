# Job Application Email Tracker (job-mail-tracker)

English | [中文](README.zh-CN.md)

After sending many applications, there is too much email to follow. Which company replied? Which one wants you to take a test? Which one has already said no?

This tool reads your exported mailbox and builds an application table: which stage each application has reached, which channel gets more replies, and which ones have gone quiet.

- It runs entirely on your own computer. No email is sent anywhere.
- It reads both Chinese and English emails.
- When it is confident, it records the result. When it is not, it asks you to confirm with a click. It never guesses silently.

![Review page](docs/images/review.png)

*The review page: the email on the left (the highlighted sentence is the one the model weighed most), and the category and application choices on the right. The interface is in Chinese.*

## Results

| What is tested | My method | Simple method |
|---|---|---|
| 5 demo mailboxes from start to end: the status of 181 applications | 247 emails recorded automatically, all correct; after a person confirms 141 more, all 181 statuses are correct | 75 correct (keyword rules + exactly the same company name) |
| Different spellings of the same company (real listed company names) | Recognises 78.6% automatically; 98.3% of its answers are correct | Recognises 20.9% (after removing punctuation, Inc, Ltd) |
| Which kind of email it is (the four test sets below) | Handles 4,982 automatically and gets 4,975 right | |

The people, companies and emails in the demo mailboxes are made up and tidier than real ones. With real mail, more will need a person to confirm.

### Four test sets

The model sorts emails into 6 kinds: applied, written test or assessment, interview, offer, rejected, other. None of the four test sets was used for training or tuning.

| Test set | All emails | Handled automatically (confident) | Of those, correct |
|---|---|---|---|
| A: 144 emails written for this test, half Chinese and half English, avoiding stock phrases | 75.7% correct (95% range 68% to 82%) | 47 | 43 |
| B: 54 real recruiting emails (53 rejections), published by a job seeker | 51 correct | 45 | 44 |
| C: 5,000 real ordinary emails | 24 false alarms | 4,801 | 4,799 |
| D: 130 test emails written by the authors of 9 open-source projects | 93.8% correct (95% range 88% to 97%) | 89 | 89 |

Compared with other methods:

| Method | A accuracy | B correct | C false alarms | D accuracy |
|---|---|---|---|---|
| Keyword rules only | 33.3% | 38 / 54 | 408 | 87.7% |
| TF-IDF + logistic regression | 62.5% | 52 / 54 | 0 | 95.4% |
| Sentence embeddings, whole email only | 75.7% | 49 / 54 | 30 | 94.6% |
| Sentence embeddings, sentence by sentence only | 70.8% | 50 / 54 | 80 | 80.8% |
| **Sentence embeddings, average of both (final)** | **75.7%** | **51 / 54** | **24** | **93.8%** |

How to read this table: B, C and D use fairly fixed wording, so looking at words is enough and TF-IDF does well. A deliberately says things differently (for example, "we won't be taking things further this time"), and there sentence embeddings are much better. "Whole email only" is close to the final version; the advantage of the final version is that it can tell you which sentence it relied on.

## How to use

You need Python 3.12 or 3.13.

```bash
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/get_model.py            # download the sentence embedding model (82 MB, 118 MB unpacked), only once

python -m jobmail demo                 # build a demo database
python -m jobmail web                  # open http://127.0.0.1:8000
```

The web pages and command line messages are in Chinese.

With your own email:

1. Open [Google Takeout](https://takeout.google.com), select only Gmail and export. You get an `.mbox` file.
2. Prepare a CSV of your applications (optional). The first row holds the column names: `company, role, date applied, channel, url, notes`. Chinese column names also work.
3. Import, then open the web page to confirm:

```bash
python -m jobmail --db my.db table applications.csv
python -m jobmail --db my.db mail mail.mbox
python -m jobmail --db my.db web
```

You can import the same file many times; duplicates are skipped. For other commands, see `python -m jobmail --help`.

![Funnel page](docs/images/funnel.png)

*The funnel page: how far applications got, how long replies take, and which channel gets more replies.*

## How it works

```mermaid
flowchart LR
  A[Mailbox files<br>mbox / eml] --> B[Cleaning<br>remove signatures, quotes, footers]
  B --> C[Step 1<br>is it about an application?]
  C -->|no| X[Ignore]
  C -->|yes| D[Step 2<br>what kind of update?]
  D --> E[Find company and role<br>several places vote]
  E --> F[Match to the application table<br>spellings, Chinese and English]
  F -->|confident| G[(Event table<br>append only)]
  F -->|not sure| H[Ask a person]
  H --> G
  H -->|new spelling of a company| F
  G --> I[Status, funnel, analysis<br>all computed with SQL]
```

| Question | Approach | Why |
|---|---|---|
| How to understand what an email means | Multilingual sentence embeddings (multilingual-e5-small) + logistic regression | The large model is not trained; only a tiny last layer (29 KB) is. 569 practice emails are enough, no graphics card is needed, and a short email takes about 20 ms |
| Only one sentence matters in a long email | Read the whole email once and each sentence once, then average the two | With the whole email only, polite phrases hide the point; with single sentences only, there are too many false alarms |
| Few emails are about applications, many are ordinary | Two steps: first "is it?", then "which kind?" | The two questions differ in difficulty and amount of data, so training them separately is easier |
| When to act automatically | Cross-validation finds a threshold so that the automatic part is at least 97% correct | A wrong record is worse than one more question |
| Company names have many spellings | Remove suffixes → find candidates by rare words → score with logistic regression. Chinese and English names are linked by a table of 237 companies | Comparing strings directly recognises only one in five |
| Email can arrive late, twice, or be recorded wrongly | Store only "what happened"; status is computed by SQL views | A late "we received your application" does not move "interview" back, and undo keeps the history |

## Three versions

| | Approach | A accuracy | B correct | C false alarms |
|---|---|---|---|---|
| Version 1 | 7,200 practice emails built from templates + TF-IDF | 31.3% | 40 | 18 |
| Version 2 | 480 practice emails written one by one + sentence embeddings | 80.6% | 45 | 99 |
| Version 3 | 89 more added: long and polite ones, and ones that are easy to confuse | 75.7% | 51 | 24 |

- **Why version 1 failed:** the templates had only a few dozen ways of saying things. Cross-validation said 93% correct, but on wording it had not seen it got only 31%, and it was still very confident. Lesson: when practice questions are too similar to exam questions, do not trust the score.
- **Version 3 scores lower on A, so why keep it?** The difference is 7 emails, within the margin of error. B and C are real mail and matter more: more rejections are recognised, and false alarms dropped from 99 to 24.
- After version 2 was tested, I looked at the wrong answers with odd numbers in B to learn which practice emails to add. So only 27 of the 54 emails in B were truly unseen, and version 3 got 24 of them right. Of the 9 that version 2 got wrong, 3 were problems in the data itself (1 was really "application received" and 2 were not decoded), which I corrected later.

## Limitations

- The practice emails were written for this project and are not real. A and the practice emails have the same author, so B, C and D are more trustworthy.
- The confident part covers only about half of application emails; the rest need one click. Confirmed emails are saved, and once enough have built up you can retrain: `python -m jobmail train`.
- There is no public data of real Chinese recruiting emails, so Chinese was tested only in A and D (80.6% on A, 85.7% on D).
- Finding the company name: 96/120 on A, 49/54 on B, 85/94 on D. The first run on A got only 60/120; I then improved the rules using the practice emails (without looking at the wrong answers in A). When an email does not name the company, 6 of 15 guesses were wrong; these are sent to a person to confirm.
- Finding the role name: 41/59 on A, 40/44 on B.

## Run the tests yourself

```bash
pip install -r requirements-dev.txt
python scripts/get_data.py             # download public data, about 29 MB
python -m pytest                       # 139 tests
python benchmarks/company_benchmark.py
python benchmarks/email_benchmark.py   # add --train to retrain first
python benchmarks/extract_benchmark.py
python benchmarks/end_to_end.py
```

Results are saved in `results/`.

## Files

```
jobmail/            the program
  mailbox.py        reads mbox and eml
  text.py           cleaning, sentence splitting
  encoder.py        sentence embeddings (onnxruntime, no PyTorch needed)
  classifier.py     the two-step classification model
  train.py          training and finding the threshold
  extract.py        finds company and role
  company.py        company name matching
  linker.py         which application an email belongs to
  tracker.py        the overall flow
  schema.sql        tables, views, triggers
  analytics.sql     funnel and other analysis
  web.py            web pages
data/practice/      569 practice emails
benchmarks/         tests
```

## Credits

- The idea comes from [viviannnl/job-tracker](https://github.com/viviannnl/job-tracker) (organising job emails automatically). I wrote my own code and used none of theirs.
- Sentence embedding model: [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT).
- List of listed companies: [FinanceDatabase](https://github.com/JerBouma/FinanceDatabase) (MIT).
- Ordinary email: [the public Enron email](https://github.com/MWiechmann/enron_spam_data). Real rejection letters: [HvyD/Rejection-Letter-Analysis](https://github.com/HvyD/Rejection-Letter-Analysis). Both are downloaded only when the script runs and are not in this repository.
- Test set D comes from 9 open-source projects under the MIT license, and every email states its source: `benchmarks/data/external_emails.jsonl`.

License: MIT
