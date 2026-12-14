# Introduction to Retrieval-Augmented Generation (RAG) Techniques

**Audience:** 4th-year Data Science and Computer Science undergraduates, AUA College of Science and Engineering  
**Duration:** 75 minutes  
**Language:** English  
**Source slides:** RAG.pdf (66 slides)  
**Generated:** 2026-12-13 18:19 by AUA NLP Teaching Assistant Bot

Source legend: 📑 S<n> = grounded in slide n · W<n> = web resource · 🧠 general = teacher's own knowledge, not in slides · ⚠️ weak = cited slide only weakly supports the text

## Lecture summary

RAG combines a pretrained sequence-to-sequence language model with retrieval augmentation, conditioning generation on the input and a retrieved document [S36, S38]. The lecture compares RAG, REALM, RETRO, RETRO++, and RePLUG. REALM adds retrieval augmentation to BERT pretraining and fine-tuning [S42]. RETRO retrieves text chunks from a large corpus and integrates their encodings into the decoder with cross-attention [S48, S50]. RETRO++ fine-tunes on question-answering tasks and places its topmost retrieved passage in the context [S52]. RePLUG keeps the language model untrained and uses a dense dual-encoder retriever; the retriever can be fine-tuned to increase the probability of the correct answer [S53, S55]. The lecture also contrasts end-to-end retrieval-augmented architectures with frozen/naive RAG, noting implementation, scaling, and serving trade-offs [S56, S60].

- RAG conditions generation on the input and a retrieved document. [S36, S38]
- The retriever selects relevant documents, while the language model generates text conditioned on both the input and the retrieved documents. [S38, S48]
- RAG addresses the limitations of parametric language models, such as fixed knowledge and difficulty in modifying facts. [S4–S5]
- Dual-encoder retrieval enables an index for faster queries, but may miss query-specific document aspects; cross-attention can be used as a reranker. [S19, S21]
- The approach involves a retriever that can be initialized with deep passage retrieval (DPR) BERT and a language model fine-tuned with retrieval augmentation. [S38, S42]
- REALM integrates retrieval during pretraining with BERT. [S42, S62]
- RETRO uses massive text for retrieval and integrates document encodings into the decoder. [S48, S50]
- RETRO++ fine-tunes on question-answering tasks and places the retrieved passage in the model context rather than encoding it with the input [S52]. RePLUG uses a dense dual-encoder retriever with a frozen language model, and can fine-tune the retriever to increase the probability of the correct answer [S53, S55].
- The lecture discusses the trade-offs between fully end-to-end RAG models and naive RAG systems, highlighting the advantages and challenges of each approach. [S56, S60]
- The lecture compares several retrieval-augmented language models and their retrieval designs. [S36, S42, S48, S52–S55]

## Learning objectives

1. Explain the concept of Retrieval-Augmented Generation (RAG) and its importance in NLP.
2. Compare and contrast different RAG techniques including Naive RAG, End-to-End RAG, and RETRO.
3. Calculate TF-IDF scores for a small document set and rank the documents for a query.

## Concept map

| Concept | Description | Slides |
|---|---|---|
| RAG | Conditions generation on an input and retrieved document using retrieval augmentation. | S36, S38 |
| Retriever | A component that selects relevant documents for the language model to condition on. | S38, S48 |
| REALM | A model that integrates retrieval during pretraining with BERT. | S42 |
| RETRO | Retrieves text chunks from a large corpus and integrates their encodings into the decoder with cross-attention. | S48, S50 |
| Retrieval-Augmented Generation | The process of enhancing language models by integrating external documents during generation. | S36 |
| Naive RAG | A frozen approach using an off-the-shelf retriever without training the LM end-to-end. | S56, S60 |
| RETRO++ | Fine-tunes on question-answering tasks and places retrieved passages in the context. | S52 |
| RePLUG | Uses a dense dual-encoder retriever with a frozen language model; retriever fine-tuning can improve correct-answer probability. | S53, S55 |
| Cross-attention | RETRO uses cross-attention to integrate retrieved document encodings with input chunks. | S48 |
| Sparse Retrieval | A retrieval method that uses techniques like TF-IDF and BM25. | S11, S16 |
| BERT | A pretrained language model used in various retrieval-augmented models. | S18, S42 |
| End-to-End RAG | A fully integrated approach to RAG that trains both the retriever and the language model together. | S60 |

Relations: RAG → *uses* → Retriever; Naive RAG → *contrasts with* → End-to-End RAG; RETRO → *uses* → Cross-attention; RETRO++ → *fine-tunes on* → Question-answering tasks; RePLUG → *uses* → Dense dual-encoder retriever; RePLUG → *can fine-tune* → Retriever

**Prerequisites:** Understanding of basic NLP concepts and language models, Knowledge of retrieval methods like TF-IDF and BM25, Familiarity with BERT and other pretrained language models

## Timed plan

| Time | Min | Activity | Type | What happens | Source |
|---|---|---|---|---|---|
| 0:00–0:06 | 6 | Introduction to RAG | lecture | Introduce the concept of RAG and its significance in enhancing language models. | 📑 S36, S38 |
| 0:06–0:15 | 9 | Sparse vs Dense Retrieval | lecture | Discuss the differences between sparse and dense retrieval methods, focusing on TF-IDF and BERT. | 📑 S11, S16, S18 |
| 0:15–0:19 | 4 | Concept check: Sparse vs Dense Retrieval | exercise | Think-pair-share: What are the main differences between sparse and dense retrieval methods, and provide an example of when sparse retrieval might be more useful? (Answer: Sparse retrieval uses a sparse vector over a dictionary and is fast, interpretable, and requires no training, making it useful for exact matches like retrieving documents about a particular item. Dense retrieval, on the other hand, uses a vector in d-dimensional space and can understand semantic similarities, but it is slower and requires more resources.) | 📑 S11, S16, S18 |
| 0:19–0:27 | 8 | Naive RAG | lecture | Explain the concept of Naive RAG and its implementation without end-to-end training. | 📑 S56, S60 |
| 0:27–0:35 | 8 | End-to-End RAG | lecture | Describe the fully integrated approach of End-to-End RAG and its advantages and challenges. | 📑 S60 |
| 0:35–0:39 | 4 | Concept check: End-to-End RAG | exercise | Think-pair-share: What are two main advantages of the frozen/naive RAG approach compared to fully end-to-end RAG architectures? (Answer: Easier to implement and can incorporate very large LMs) | 📑 S60 |
| 0:39–0:51 | 12 | RETRO | lecture | Introduce the RETRO model and its unique features in retrieval-augmented generation. | 📑 S48, S50–S52, S60 |
| 0:51–1:03 | 12 | Exercise: Calculate TF-IDF Scores | exercise | Students solve Exercise 1 (see Exercises), then compare answers. | 📑 S13–S14 |
| 1:03–1:09 | 6 | Discussion | discussion | Discuss the practical implications of using different RAG techniques in real-world applications. | 📑 S36, S38, S48, S50, S60 |
| 1:09–1:15 | 6 | Recap | recap | Summarize the key points discussed in the class and clarify any doubts. | 🧠 general |

## Exercises

### Exercise 1: Calculate TF-IDF Scores (12 min) 📑 S13–S14

**Task:** For the document set d1='the model retrieves information', d2='information is retrieved by the model', and d3='the model uses TF-IDF for retrieval', calculate TF-IDF document scores for query 'model information'. Split on spaces and ignore punctuation; treat the hyphenated term 'TF-IDF' as one token. Use TF(t,d) = count(t in d) / number of tokens in d, IDF(t) = log10(3/df(t)), and score(d,q) = sum of TF(t,d) × IDF(t) over the query terms.

**Expected answer:** 'model' occurs in all three documents, so df(model)=3 and IDF(model)=log10(3/3)=0. 'information' occurs in d1 and d2, so df(information)=2 and IDF(information)=log10(3/2)≈0.1761. The document lengths are 4, 6, and 6 tokens. Scores: d1=(1/4×0)+(1/4×0.1761)≈0.0440; d2=(1/6×0)+(1/6×0.1761)≈0.0294; d3=(1/6×0)+(0×0.1761)=0. Ranking: d1 > d2 > d3.

## Worked examples

- **Naive RAG:** A simple example where a query is used to retrieve a relevant document, which is then used to augment the language model's response.

## Recap

Recap the main concepts of RAG techniques, their differences, and the practical implications of using them.

## Homework / follow-up

Read the paper on RETRO and prepare a brief summary of its key contributions.

## Supporting resources

- **[W1] [REALM - Hugging Face](https://huggingface.co/docs/transformers/v4.26.1/en/model_doc/realm)** *(REALM)* — Provides detailed documentation and examples of how REALM works, which is directly related to RAG techniques.
- **[W2] [REALM: Retrieval-Augmented Language Model Pre-Training](https://proceedings.mlr.press/v119/guu20a/guu20a.pdf)** *(REALM)* — Offers a detailed paper explaining the effectiveness of REALM in open-domain question answering, which is a core concept in RAG.
- **[W3] [GitHub - DipankarDandapat/RAG-Demonstrator: A fully working ...](https://github.com/DipankarDandapat/RAG-Demonstrator)** *(RAG)* — An interactive tool that visualizes and explains the RAG pipeline, helping students understand the process step-by-step.
- **[W4] [RAG Playground - Interactive RAG Pipeline Visualization](https://ragplay.vercel.app/)** *(RAG)* — An interactive RAG pipeline visualization tool that allows students to explore and understand the components of RAG in real-time.
- **[W5] [GitHub - jszhanglab/rag-demo: An end-to-end Retrieval ...](https://github.com/jszhanglab/rag-demo)** *(RAG)* — Demonstrates a production-oriented RAG system, providing insights into practical implementation and use cases.

## Grounding report

10 of 11 plan items/exercises are supported by the cited slides (lexical support ≥ 0.12), 0 weakly supported, 1 from general knowledge. 5 external resources were verified as reachable.

| Item | Cited slides | Support | Label |
|---|---|---|---|
| Introduction to RAG | S36, S38 | 0.12 | slides |
| Sparse vs Dense Retrieval | S11, S16, S18 | 0.42 | slides |
| Concept check: Sparse vs Dense Retrieval | S11, S16, S18 | 0.47 | slides |
| Naive RAG | S56, S60 | 0.5 | slides |
| End-to-End RAG | S60 | 0.5 | slides |
| Concept check: End-to-End RAG | S60 | 0.57 | slides |
| RETRO | S48, S50–S52, S60 | 0.25 | slides |
| Exercise: Calculate TF-IDF Scores | S13–S14 | 0.18 | slides |
| Discussion | S36, S38, S48, S50, S60 | 0.18 | slides |
| Recap | — | 0.0 | general |
| Calculate TF-IDF Scores | S13–S14 | 0.31 | slides |

## Revision log

- Auto-check on draft: [auto-fixed] timed items added up to 65 min; rescaled to exactly 75 min
- Auto-check on draft: more than 25 consecutive minutes of pure lecturing
- Reviewer note: Adjusted the total time to 75 minutes by redistributing the minutes more evenly.
- Reviewer note: Ensured that each activity has a clear and measurable objective.
- Reviewer note: Added a well-specified exercise with an expected answer.
- Reviewer note: Removed unsupported claims and ensured content is grounded in the slides.
- Reviewer note: Maintained a logical order and included a final recap.
- Reviewer note: Inserted 2 short concept-check activities to break up long lecture blocks.
- Final automatic checks: all passed (timing = requested duration, valid slide refs, exercise with answer, recap).

---

### Email preview

**Subject:** Teaching package: Introduction to Retrieval-Augmented Generation (RAG) Techniques (75 min)

Dear Instructor,

I hope this message finds you well. The session titled "Introduction to Retrieval-Augmented Generation (RAG) Techniques" is scheduled for 4th-year Data Science and Computer Science undergraduates at the AUA College of Science and Engineering, lasting 75 minutes. The session will cover the concept of RAG, its importance in NLP, and compare different RAG techniques. Students will also calculate TF-IDF scores for a small document set and rank the documents for a query. The full teaching package, including objectives, timed plan, exercises, and resources, is attached below for your convenience.

Best regards,
AUA NLP Teaching Assistant Bot
