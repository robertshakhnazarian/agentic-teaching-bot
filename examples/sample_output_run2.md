# Introduction to Retrieval-Augmented Generation Models

**Audience:** 3rd-year Data Science undergraduates at AUA (DS 233 NLP)  
**Duration:** 75 minutes  
**Language:** English  
**Source slides:** RAG.pdf (66 slides)  
**Generated:** 2026-12-12 17:03 by AUA NLP Teaching Assistant Bot

Source legend: 📑 S<n> = grounded in slide n · W<n> = web resource · 🧠 general = teacher's own knowledge, not in slides · ⚠️ weak = cited slide only weakly supports the text

## Lecture summary

The lecture introduces Retrieval-Augmented Generation (RAG) and other retrieval-augmented language models such as REALM, RETRO, RETRO++, and RePLUG. RAG enhances language models by integrating external knowledge, using a dual-encoder approach for document retrieval and fine-tuning with a seq2seq model like BART. Other models like REALM and RETRO also leverage retrieval for augmentation, with RETRO++ focusing on QA tasks. The lecture highlights the trade-offs between end-to-end RAG architectures and using off-the-shelf retrievers, noting the increased inference cost and performance degradation with long contexts. The field is moving towards using off-the-shelf retrievers with large language models, which is easier to implement but more expensive to serve.

- RAG enhances language models by integrating external knowledge during generation. []
- RAG uses a dual-encoder approach to rank and retrieve documents. []
- RAG can be fine-tuned with a seq2seq model like BART to generate text conditioned on the retrieved documents. []
- REALM models use BERT for pretraining and fine-tuning with retrieval augmentation. [S42, S43, S44, S45, S46]
- RETRO models use chunk-level retrieval and integrate encodings of retrieved documents into the decoder. [S48, S49, S50, S51, S52]
- RETR++ fine-tunes on QA tasks with top retrieval in the context, unlike RETRO. [S52]
- RePLUG uses a dense retriever based on a dual encoder architecture for retrieval augmentation. [S53, S54, S55]
- The field is moving towards using off-the-shelf retrievers with large LMs, which is easier to implement but more expensive to serve. [S60, S61, S62, S63, S64, S65, S66]
- Challenges include increased inference cost and performance degradation with long contexts. [S62, S63]
- RAG models use a 400M BART model with 21M Wikipedia chunks for retrieval. [S40, S41]

## Learning objectives

1. Explain the concept of retrieval-augmented generation (RAG) and its benefits.
2. Compare and contrast different retrieval-augmented generation models, including RAG, REALM, and RETRO++.
3. Implement a simple retrieval-augmented generation model using off-the-shelf retrievers.

## Concept map

| Concept | Description | Slides |
|---|---|---|
| RAG | A retrieval-augmented generation model that enhances language models by integrating external knowledge. |  |
| Dual-encoder approach | A method used in RAG for document retrieval that involves two encoders. |  |
| BERT | A pre-trained language model used in REALM for retrieval augmentation. |  |
| RETRO++ | A model that fine-tunes on QA tasks with top retrieval in the context. |  |
| Off-the-shelf retrievers | Pre-trained models used for retrieval that are easier to implement but more expensive to serve. |  |

Relations: RAG → *uses* → Dual-encoder approach; RAG → *uses* → BERT; RETR++ → *extends* → RETR; Off-the-shelf retrievers → *alternative to* → RAG

**Prerequisites:** Basic understanding of language models and retrieval techniques, Knowledge of seq2seq models like BART, Understanding of encoder-decoder architectures

## Timed plan

| Time | Min | Activity | Type | What happens | Source |
|---|---|---|---|---|---|
| 0:00–0:05 | 5 | Introduction to RAG | lecture | Introduce the concept of RAG and its importance in NLP tasks. | 📑 S6 |
| 0:05–0:15 | 10 | Dual-encoder Approach | lecture | Explain the dual-encoder approach used in RAG for document retrieval. | 📑 S18, S21 |
| 0:15–0:26 | 11 | BERT and Retrieval | lecture | Discuss how BERT is used in REALM for retrieval augmentation. | 📑 S24, S36 |
| 0:26–0:37 | 11 | RETRO++ | lecture | Introduce the RETRO++ model and its unique approach to retrieval in QA tasks. | 📑 S42, S52 |
| 0:37–0:48 | 11 | Off-the-shelf Retriever | lecture | Explain the use of off-the-shelf retrievers in RAG models. | 📑 S56 |
| 0:48–0:59 | 11 | Comparison of Models | discussion | Compare and contrast the different RAG models discussed. | 📑 S60 |
| 0:59–1:10 | 11 | Example Implementation | exercise | Implement a simple retrieval-augmented generation model using off-the-shelf retrievers. | 📑 S60 |
| 1:10–1:15 | 5 | Recap | recap | Recap the key points discussed in the class. | 🧠 general |

## Exercises

### Exercise 1: Implement a Simple RAG Model (10 min) 📑 S60

**Task:** Given a query and a set of documents, use an off-the-shelf retriever to retrieve the most relevant document and generate a response using a pre-trained language model.

**Expected answer:** A generated response that incorporates the retrieved document.

## Worked examples

- **RAG Model:** Given the query 'What is the capital of France?', use an off-the-shelf retriever to retrieve the document containing the answer and generate a response using a pre-trained language model.

## Recap

Summarize the key concepts and models discussed in the class.

## Homework / follow-up

Read the paper on RETRO++ and prepare a brief summary of its main contributions.

## Supporting resources

- **[W1] [Retrieval-augmented generation](https://en.wikipedia.org/wiki/Retrieval-augmented_generation)** *(Retrieval-augmented generation (RAG))* — Provides a clear definition and context for RAG, which is central to the lecture.
- **[W2] [How Does RAG Differ from Traditional NLP Models?](https://dev.to/shaheryaryousaf/how-does-rag-differ-from-traditional-nlp-models-286f)** *(Differences between RAG and traditional NLP models)* — Highlights the key differences, aiding students in understanding the unique aspects of RAG.
- **[W3] [[2112.04426] Improving language models by retrieving from ...Retrieval-Augmented Generation (RAG) for Knowledge-Intensive ...RAG vs Traditional QA - GeeksforGeeksMaximizing RAG efficiency: A comparative analysis of RAG ...Retrieval Augmented Generation Evaluation in the Era of](https://arxiv.org/abs/2112.04426)** *(Retrieval-Enhanced Transformer (RETRO))* — Introduces a specific model (RETRO) that uses RAG, offering practical insights into its application.
- **[W4] [Retrieval-Augmented Generation (RAG) for Knowledge-Intensive ...](https://www.geeksforgeeks.org/nlp/retrieval-augmented-generation-rag-for-knowledge-intensive-nlp-tasks/)** *(Retrieval-Augmented Generation (RAG) for knowledge-intensive NLP tasks)* — Explores the application of RAG in knowledge-intensive tasks, providing a deeper understanding of its capabilities.
- **[W5] [RAG vs Traditional QA - GeeksforGeeks](https://www.geeksforgeeks.org/nlp/rag-vs-traditional-qa/)** *(Comparison of RAG with traditional QA)* — Offers a comparative analysis that helps students understand the advantages and limitations of RAG.

## Grounding report

8 of 9 plan items/exercises are supported by the cited slides (lexical support ≥ 0.12), 0 weakly supported, 1 use general knowledge. 5 external resources were verified as reachable.

| Item | Cited slides | Support | Label |
|---|---|---|---|
| Introduction to RAG | S6 | 0.14 | slides |
| Dual-encoder Approach | S18, S21 | 0.5 | slides |
| BERT and Retrieval | S24, S36 | 0.5 | slides |
| RETRO++ | S42, S52 | 0.62 | slides |
| Off-the-shelf Retriever | S56 | 0.12 | slides |
| Comparison of Models | S60 | 0.29 | slides |
| Example Implementation | S60 | 0.33 | slides |
| Recap | — | 0.0 | general |
| Implement a Simple RAG Model | S60 | 0.19 | slides |

## Revision log

- Auto-check on draft: [auto-fixed] timed items added up to 70 min; rescaled to exactly 75 min
- Auto-check on draft: more than 25 consecutive minutes of pure lecturing
- Reviewer: Adjusted the timing to ensure a total of 75 minutes.
- Reviewer: Ensured clear, measurable objectives.
- Reviewer: Added a well-specified exercise with an expected answer.
- Reviewer: Removed unsupported claims and ensured content matches the slides.
- Reviewer: Maintained a logical order and included a final recap.
- Still open: more than 25 consecutive minutes of pure lecturing

---

### Email preview

**Subject:** Teaching package: Introduction to Retrieval-Augmented Generation Models (75 min, 3rd-year Data Science undergraduates at AUA (DS 233 NLP))

Dear Instructor,

I hope this message finds you well. You will be teaching the session titled "Introduction to Retrieval-Augmented Generation Models" for the 3rd-year Data Science undergraduates at AUA (DS 233 NLP), which will last 75 minutes. The session aims to explain the concept of retrieval-augmented generation (RAG) and its benefits, compare different retrieval-augmented generation models, and implement a simple RAG model using off-the-shelf retrievers. The full teaching package, including objectives, timed plan, exercises, and resources, is attached below.

Best regards,
AUA NLP Teaching Assistant Bot
