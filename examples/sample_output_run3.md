# Introduction to Retrieval-Augmented Generation and Models

**Audience:** 3rd-year Data Science undergraduates at AUA (DS 233 NLP)  
**Duration:** 75 minutes  
**Language:** English  
**Source slides:** RAG.pdf (66 slides)  
**Generated:** 2026-12-12 17:10 by AUA NLP Teaching Assistant Bot

Source legend: 📑 S<n> = grounded in slide n · W<n> = web resource · 🧠 general = teacher's own knowledge, not in slides · ⚠️ weak = cited slide only weakly supports the text

## Lecture summary

This lecture introduces Retrieval-Augmented Generation (RAG) and other retrieval-augmented language models such as REALM, RETRO, and REPLUG. RAG enhances language models by integrating external knowledge, using a retriever to find relevant documents and a language model to generate text conditioned on the retrieved information. The lecture covers various approaches, including RAG's use of a 400M BART model with a 21M Wikipedia chunk data store, REALM's pretraining and fine-tuning with retrieval augmentation, RETRO's chunk-level retrieval integrated via cross-attention, and REPLUG's dual encoder architecture for dense retrieval. The lecture also discusses the trade-offs between fully end-to-end RAG architectures and using off-the-shelf retrievers with large language models, noting the field's trend towards the latter for easier implementation and lower serving costs.

- RAG addresses issues with parametric language models by integrating external knowledge. [S1, S4, S6, S28]
- The retriever finds relevant documents, and the language model generates text conditioned on the retrieved information. [S6, S28, S36]
- RAG can handle complex queries and incorporate new knowledge without retraining the entire model. [S6, S28, S36]
- RAG uses a probabilistic model with a single retrieved document as a latent factor. [S36, S37]
- RAG is initialized with deep passage retrieval (DPR) BERT and pretrained BART. [S38, S39]
- RAG (Lewis et al., 2020) uses a 400M BART model with a 21M Wikipedia chunk data store for question answering tasks, achieving results comparable to 11B models. [S40, S41]
- REALM (Guu et al., 2020) pretrains and fine-tunes a BERT-based model with retrieval augmentation, focusing on the direction that increases the match between input and retrieved documents. [S42, S43, S44, S45, S46]
- RETRO (Borgeaud et al., 2021) uses chunk-level retrieval to integrate retrieved documents into the decoder via cross-attention, achieving better parameter efficiency. [S47, S48, S49, S50, S51]
- REPLUG (Shi et al., 2023) uses a dual encoder architecture for dense retrieval and fine-tunes the retriever to increase the correct answer probability. [S52, S53, S54, S55]
- The lecture concludes by noting the field's trend towards using off-the-shelf retrievers with large language models for easier implementation and lower serving costs. [S56, S57, S58, S59, S60, S61, S62, S63, S64, S65, S66]

## Learning objectives

1. By the end, students can explain the concept of retrieval-augmented generation (RAG) and its benefits.
2. By the end, students can compare and contrast dense and sparse retrieval methods.
3. By the end, students can implement a simple retrieval-augmented model using a dual encoder architecture.

## Concept map

| Concept | Description | Slides |
|---|---|---|
| RAG | Retrieval-Augmented Generation integrates external knowledge with a language model. | S2, S6, S28, S36, S37, S40, S41 |
| Retriever | A component that finds relevant documents for a given query. | S9, S10, S11, S12, S13, S14, S15, S16, S17, S18, S19, S20 |
| REALM | A retrieval-augmented language model that pretrains and fine-tunes a BERT-based model. | S42, S43, S44, S45, S46 |
| RETRO | A retrieval-augmented model that uses chunk-level retrieval integrated via cross-attention. | S47, S48, S49, S50, S51 |
| Dense Retrieval | A method of retrieval that uses dense vector representations. | S11, S12, S13, S14, S15, S16, S17, S18, S19, S20, S21, S22, S23, S24, S25, S26, S27 |
| Dual Encoder | A model architecture that uses two encoders for retrieval. | S21, S22, S23, S24, S25, S26, S27, S28, S29, S30, S31, S32, S33, S34, S35 |
| Cross-Attention | A mechanism that allows the decoder to attend to retrieved documents. | S21, S22, S23, S24, S25, S26, S27, S28, S29, S30, S31, S32, S33, S34, S35 |
| Off-the-shelf Retriever | A pre-trained retriever used with a large language model. | S56, S57, S58, S59, S60, S61, S62, S63, S64, S65, S66 |

Relations: RAG → *requires* → Retriever; RAG → *generates text with* → Language Model; REALM → *based on* → BERT; RETRO → *uses* → Cross-Attention; Dual Encoder → *example of* → Dense Retrieval; Off-the-shelf Retriever → *used with* → Large Language Model

**Prerequisites:** Understanding of basic NLP concepts, Knowledge of language models like BERT and T5, Familiarity with retrieval methods like TF-IDF and BM25

## Timed plan

| Time | Min | Activity | Type | What happens | Source |
|---|---|---|---|---|---|
| 0:00–0:06 | 6 | Introduction to RAG | lecture | Introduce the concept of retrieval-augmented generation and its importance in NLP tasks. | 📑 S2, S6, S36, S37 |
| 0:06–0:17 | 11 | Sparse vs Dense Retrieval | lecture | Discuss the differences between sparse and dense retrieval methods, focusing on their vector representations. | 📑 S11, S12, S17, S20 |
| 0:17–0:21 | 4 | Concept check: Sparse vs Dense Retrieval | exercise | Think-pair-share: What is the key difference between sparse and dense retrieval methods as described in the lecture, and provide an example for each method. (Answer: In sparse retrieval, documents are summarized as a sparse vector over a dictionary, and the similarity between a query and documents is scored using a custom operation. An example is the bag-of-words scoring method. In dense retrieval, documents are summarized as a vector in d-dimensional space, and the similarity between a query and documents is scored based on their distance to the query vector. An example is averaging word embeddings to represent a passage or query.) | 📑 S11, S12, S17, S20 |
| 0:21–0:33 | 12 | Dual Encoder Architecture | lecture | Explain the dual encoder architecture and its role in retrieval-augmented models. | 📑 S21, S22, S23, S24, S25, S26, S27, S28, S29, S30, S31, S32, S33, S34, S35 |
| 0:33–0:45 | 12 | Example: Inverse Cloze Task | example | Provide a concrete example of the inverse cloze task using the dual encoder architecture. | ⚠️ S36, S37, S38, S39, S40, S41 (weak) |
| 0:45–0:57 | 12 | Exercise: Implementing a Dual Encoder | exercise | Students will implement a simple dual encoder model using a toy dataset and a query. | 📑 S21, S22, S23, S24, S25, S26, S27, S28, S29, S30, S31, S32, S33, S34, S35 |
| 0:57–1:09 | 12 | Discussion: RAG Models | discussion | Discuss the benefits and challenges of RAG models, including REALM, RETRO, and off-the-shelf retrievers. | 📑 S42, S43, S44, S45, S46, S47, S48, S49, S50, S51, S52, S53, S54, S55, S56, S57, S58, S59, S60, S61, S62, S63, S64, S65, S66 |
| 1:09–1:15 | 6 | Recap | recap | Summarize the key points discussed in the class and highlight the importance of retrieval-augmented models in NLP. | 🧠 general |

## Exercises

### Exercise 1: Implementing a Dual Encoder (10 min) 📑 S21, S22, S23, S24, S25, S26, S27, S28, S29, S30, S31, S32, S33, S34, S35

**Task:** Given the following toy dataset, implement a dual encoder model to retrieve the most relevant document based on the query. The dataset consists of 3 documents and a query. Use the provided vectors to represent the documents and the query. The dual encoder model should be able to rank the documents and return the most relevant one. Use the contrastive loss to train the model. The correct document should be ranked first in the list of documents.

**Expected answer:** The dual encoder model should rank the correct document as the first in the list of documents based on the given query.

## Worked examples

- **Dual Encoder Architecture:** A dual encoder model takes a query and a document, encodes both using separate encoders, and then computes a relevance score.

## Recap

In this session, we covered the basics of retrieval-augmented generation, the differences between sparse and dense retrieval, and the implementation of a dual encoder model.

## Homework / follow-up

Students will read the paper on RETRO and prepare a brief summary of the key contributions.

## Supporting resources

- **[W1] [[2005.11401] Retrieval-Augmented Generation for Knowledge…](https://arxiv.org/abs/2005.11401)** *(RAG, Retriever, Dense Retrieval, Dual Encoder, Cross-Attention)* — This paper provides the foundational theory and methodology of RAG, which is essential for understanding the technical details of the model.
- **[W2] [[2407.13193] Retrieval-Augmented Generation for Natural…](https://arxiv.org/abs/2407.13193)** *(RAG, Retrieval-Augmented Generation)* — This paper offers a systematic review of RAG, which can help students understand the evolution and current state of the technology.
- **[W3] [Retrieval-augmented generation - Wikipedia](https://en.wikipedia.org/wiki/Retrieval-augmented_generation)** *(RAG, Retriever, Dense Retrieval)* — This Wikipedia article provides a clear and concise explanation of RAG, which is useful for students to have a basic understanding before diving into more technical details.
- **[W4] [What is RAG? - Retrieval-Augmented Generation AI Explained - AWS](https://aws.amazon.com/what-is/retrieval-augmented-generation/)** *(RAG, Retrieval-Augmented Generation)* — This AWS explanation offers a practical and accessible introduction to RAG, which can help students grasp the concept through real-world applications.

## Grounding report

7 of 9 plan items/exercises are supported by the cited slides (lexical support ≥ 0.12), 1 weakly supported, 1 use general knowledge. 4 external resources were verified as reachable.

| Item | Cited slides | Support | Label |
|---|---|---|---|
| Introduction to RAG | S2, S6, S36, S37 | 0.6 | slides |
| Sparse vs Dense Retrieval | S11, S12, S17, S20 | 0.64 | slides |
| Concept check: Sparse vs Dense Retrieval | S11, S12, S17, S20 | 0.55 | slides |
| Dual Encoder Architecture | S21, S22, S23, S24, S25, S26, S27, S28, S29, S30, S31, S32, S33, S34, S35 | 0.62 | slides |
| Example: Inverse Cloze Task | S36, S37, S38, S39, S40, S41 | 0.1 | weak |
| Exercise: Implementing a Dual Encoder | S21, S22, S23, S24, S25, S26, S27, S28, S29, S30, S31, S32, S33, S34, S35 | 0.33 | slides |
| Discussion: RAG Models | S42, S43, S44, S45, S46, S47, S48, S49, S50, S51, S52, S53, S54, S55, S56, S57, S58, S59, S60, S61, S62, S63, S64, S65, S66 | 0.67 | slides |
| Recap | — | 0.0 | general |
| Implementing a Dual Encoder | S21, S22, S23, S24, S25, S26, S27, S28, S29, S30, S31, S32, S33, S34, S35 | 0.35 | slides |

## Revision log

- Auto-check on draft: [auto-fixed] timed items added up to 60 min; rescaled to exactly 75 min
- Auto-check on draft: more than 25 consecutive minutes of pure lecturing
- Reviewer: Adjusted the timing to ensure a total of 75 minutes.
- Reviewer: Ensured clear, measurable objectives.
- Reviewer: Added a well-specified exercise with an expected answer.
- Reviewer: Removed unsupported claims and ensured content matches the cited slides.
- Reviewer: Improved logical order and included a final recap.
- Reviewer: Inserted 1 short concept-check activity to break up long lecture blocks.
- Final automatic checks: all passed (timing = requested duration, valid slide refs, exercise with answer, recap).

---

### Email preview

**Subject:** Teaching package: Introduction to Retrieval-Augmented Generation and Models (75 min, 3rd-year Data Science undergraduates at AUA (DS 233 NLP))

Dear Instructor,

I hope this message finds you well. This session, titled "Introduction to Retrieval-Augmented Generation and Models," is aimed at 3rd-year Data Science undergraduates at AUA (DS 233 NLP). The session will cover the concept of retrieval-augmented generation (RAG), its benefits, and the differences between dense and sparse retrieval methods, concluding with a practical implementation using a dual encoder architecture. The full teaching package, including objectives, a timed plan, exercises, and resources, is attached below for your convenience.

Best regards,
AUA NLP Teaching Assistant Bot
