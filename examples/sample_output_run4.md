# Introduction to Retrieval-Augmented Generation (RAG) Techniques

**Audience:** 3rd-year Data Science undergraduates at AUA (DS 233 NLP)  
**Duration:** 75 minutes  
**Language:** English  
**Source slides:** RAG.pdf (66 slides)  
**Generated:** 2026-12-12 19:34 by AUA NLP Teaching Assistant Bot

Source legend: 📑 S<n> = grounded in slide n · W<n> = web resource · 🧠 general = teacher's own knowledge, not in slides · ⚠️ weak = cited slide only weakly supports the text

## Lecture summary

Retrieval-Augmented Generation (RAG) is a technique that enhances language models by integrating external knowledge during generation, addressing the limitations of parametric models. RAG uses a retriever to fetch relevant documents, which are then used by a language model to generate more accurate and contextually rich outputs. Sparse retrieval is fast and interpretable but lacks semantic understanding, while dense retrieval provides better semantic understanding. RAG can be adapted to various language model architectures, including BERT, T5, and decoder-only models. The lecture also covers other retrieval-augmented language models such as REALM, RETRO, and RETRO++, each with unique approaches to integrating retrieval with language models. REALM pretrains and fine-tunes with retrieval, using a probabilistic model with a single retrieved document as a latent factor. RETRO retrieves from trillions of tokens, integrating encodings of retrieved documents into the decoder via cross-attention. RETRO++ fine-tunes on QA tasks but places the topmost retrieval in the context, rather than handling it by the encoder. The field is shifting towards simpler RAG systems that use off-the-shelf retrievers for easier implementation and scalability.

- RAG enhances language models by integrating external knowledge during generation. [S6, S32]
- Sparse retrieval is fast and interpretable but lacks semantic understanding. [S10, S16]
- Dense retrieval uses embeddings to represent passages and queries, providing better semantic understanding. [S17, S19]
- RAG uses a retriever to fetch relevant documents, which are then used by a language model to generate more accurate and contextually rich outputs. [S20, S53]
- RAG can be adapted to various language model architectures, including BERT, T5, and decoder-only models. [S28, S31]
- RAG uses a 400M BART model with a 21M Wikipedia chunk data store for question answering tasks. [S40–S41]
- REALM pretrains and fine-tunes with retrieval augmentation, using a probabilistic model with a single retrieved document as a latent factor. [S42–S44]
- RETRO retrieves from trillions of tokens, integrating encodings of retrieved documents into the decoder via cross-attention. [S48–S51]
- RETRO++ fine-tunes on QA tasks but places the topmost retrieval in the context, rather than handling it by the encoder. [S52]
- The field is shifting towards simpler RAG systems that use off-the-shelf retrievers for easier implementation and scalability. [S56, S60]

## Learning objectives

1. By the end, students can explain the key differences between sparse and dense retrieval methods.
2. By the end, students can compare and contrast different RAG systems, including RETRO and RETRO++.
3. By the end, students can implement a simple RAG system using a k-NN language model.

## Concept map

| Concept | Description | Slides |
|---|---|---|
| RAG | A technique that enhances language models by integrating external knowledge during generation. | S6, S20, S32, S53 |
| Sparse Retrieval | A method that is fast and interpretable but lacks semantic understanding. | S10, S16–S17, S19–S20, S53 |
| Dense Retrieval | A method that uses embeddings to represent passages and queries, providing better semantic understanding. | S17, S19–S20, S53 |
| REALM | A retrieval-augmented language model that pretrains and fine-tunes with retrieval, using a probabilistic model with a single retrieved document as a latent factor. | S42–S44, S53 |
| RETRO | A retrieval-augmented language model that retrieves from trillions of tokens, integrating encodings of retrieved documents into the decoder via cross-attention. | S48–S51, S53 |
| RETRO++ | A retrieval-augmented language model that fine-tunes on QA tasks but places the topmost retrieval in the context, rather than handling it by the encoder. | S52–S53 |
| BERT | A transformer-based model used for various NLP tasks, including as a retriever. | S18, S29, S53 |
| Decoder-only Models | A type of language model architecture used in RAG systems. | S28, S31, S53 |
| k-NN LM | A retrieval-augmented language model that uses k-nearest neighbors for retrieval. | S32, S53 |
| Off-the-shelf Retrievers | Simpler RAG systems that use pre-existing retrieval methods for easier implementation and scalability. | S53, S56, S60 |

Relations: RAG → *uses* → Sparse Retrieval; RAG → *uses* → Dense Retrieval; Sparse Retrieval → *example of* → TF-IDF; Sparse Retrieval → *example of* → BM25; Dense Retrieval → *uses* → BERT; REALM → *uses* → BERT; RETRO → *uses* → BERT; RETRO++ → *uses* → BERT; RETRO → *uses* → Cross-attention; RETRO++ → *uses* → Cross-attention; k-NN LM → *uses* → k-NN; Off-the-shelf Retrievers → *example of* → Sparse Retrieval; Off-the-shelf Retrievers → *example of* → Dense Retrieval

**Prerequisites:** Basic understanding of language models and retrieval methods, Knowledge of NLP tasks and techniques

## Timed plan

| Time | Min | Activity | Type | What happens | Source |
|---|---|---|---|---|---|
| 0:00–0:06 | 6 | Introduction to RAG | lecture | Introduce the concept of RAG and its importance in NLP. | 📑 S6, S53 |
| 0:06–0:14 | 8 | Sparse vs Dense Retrieval | lecture | Discuss the pros and cons of sparse and dense retrieval methods. | 📑 S10, S16–S17, S19–S20, S53 |
| 0:14–0:18 | 4 | Concept check: Sparse vs Dense Retrieval | exercise | Think-pair-share: What are two key differences between sparse and dense retrieval methods as discussed in the lecture? (Answer: Two key differences are that sparse retrieval is fast and interpretable but has no semantic understanding, while dense retrieval can capture semantic meaning but is slower and requires training.) | 📑 S10, S16–S17, S19–S20, S53 |
| 0:18–0:30 | 12 | Introduction to k-NN LM | lecture | Explain the k-NN language model and its application in RAG systems. | 📑 S32, S53 |
| 0:30–0:45 | 15 | Example: Implementing k-NN LM | exercise | Students will work in pairs to implement a k-NN language model using a toy dataset. | 📑 S32, S53 |
| 0:45–0:57 | 12 | Introduction to RETRO and RETRO++ | lecture | Discuss the architecture and benefits of RETRO and RETRO++. | 📑 S48–S53 |
| 0:57–1:09 | 12 | Discussion: Advantages and Disadvantages | discussion | Compare and discuss the advantages and disadvantages of different RAG systems. | ⚠️ S53 (weak) |
| 1:09–1:15 | 6 | Recap of Key Concepts | recap | Summarize the main points covered in the class. | 🧠 general |

## Exercises

### Exercise 1: Implementing k-NN LM (15 min) ⚠️ S32, S53 (weak)

**Task:** Given the following toy dataset of 3 documents and a query, implement a k-NN language model to retrieve the most relevant document. Documents: d1='The dissolution process of NaCl in water is a key chemical reaction.', d2='The process of NaCl dissolving in water is important for many industrial applications.', d3='Water and NaCl do not dissolve in each other under normal conditions.' Query: 'What is the dissolution process of NaCl in water?'. Use k=1 to find the most relevant document.

**Expected answer:** Document 2 is the most relevant to the query.

## Worked examples

- **Sparse vs Dense Retrieval:** Given a query about intermolecular forces in NaCl dissolution, a sparse retriever might retrieve multiple documents, while a dense retriever would use embeddings to find the most relevant document.

## Recap

Recap the key differences between sparse and dense retrieval, the implementation of k-NN LM, and the advantages and disadvantages of different RAG systems.

## Homework / follow-up

Read the paper on RETRO++ and prepare a short summary of its main contributions.

## Supporting resources

- **[W1] [5 · Dense Retrieval — From Bi-Encoders to Late Interaction](https://www.avishekanand.com/assets/teaching/ir/05_dense_retrieval/)** *(Dense Retrieval)* — Provides a clear explanation of dense retrieval, which is a key component of RAG techniques.
- **[W2] [REALM: Retrieval-Augmented Language Model Pre-Training](https://arxiv.org/html/2002.08909)** *(REALM)* — Offers a detailed explanation of REALM, a specific RAG technique that enhances language models with retrieval capabilities.
- **[W3] [REALM (Retrieval-Augmented Language Model): What It Is, How ...](https://www.teachfloor.com/blog/realm)** *(REALM (Retrieval-Augmented Language Model))* — Gives an overview of REALM, including its application and comparison to RAG techniques, which is useful for understanding the broader context.
- **[W4] [[2002.08909] REALM: Retrieval-Augmented Language Model Pre…](https://arxiv.org/abs/2002.08909)** *(REALM: Retrieval-Augmented Language Model Pre-Training)* — Provides the original paper on REALM, which is essential for a deep understanding of the technical details and methodology.

## Grounding report

6 of 9 plan items/exercises are supported by the cited slides (lexical support ≥ 0.12), 2 weakly supported, 1 use general knowledge. 4 external resources were verified as reachable.

| Item | Cited slides | Support | Label |
|---|---|---|---|
| Introduction to RAG | S6, S53 | 0.17 | slides |
| Sparse vs Dense Retrieval | S10, S16–S17, S19–S20, S53 | 0.75 | slides |
| Concept check: Sparse vs Dense Retrieval | S10, S16–S17, S19–S20, S53 | 0.34 | slides |
| Introduction to k-NN LM | S32, S53 | 0.33 | slides |
| Example: Implementing k-NN LM | S32, S53 | 0.23 | slides |
| Introduction to RETRO and RETRO++ | S48–S53 | 0.4 | slides |
| Discussion: Advantages and Disadvantages | S53 | 0.0 | weak |
| Recap of Key Concepts | — | 0.0 | general |
| Implementing k-NN LM | S32, S53 | 0.11 | weak |

## Revision log

- Auto-check on draft: [auto-fixed] timed items added up to 65 min; rescaled to exactly 75 min
- Auto-check on draft: more than 25 consecutive minutes of pure lecturing
- Reviewer: Adjusted the timing to ensure it fits within the 75-minute session.
- Reviewer: Ensured clear, measurable objectives.
- Reviewer: Added a well-specified exercise with an expected answer.
- Reviewer: Removed unsupported claims and ensured content matches the slides.
- Reviewer: Maintained a logical order and included a final recap.
- Reviewer: Inserted 1 short concept-check activity to break up long lecture blocks.
- Final automatic checks: all passed (timing = requested duration, valid slide refs, exercise with answer, recap).

---

### Email preview

**Subject:** Teaching package: Introduction to Retrieval-Augmented Generation (RAG) Techniques (75 min, 3rd-year Data Science undergraduates at AUA (DS 233 NLP))

Dear Instructor,

I hope this message finds you well. This session, titled "Introduction to Retrieval-Augmented Generation (RAG) Techniques," is aimed at 3rd-year Data Science undergraduates at AUA (DS 233 NLP) and will last 75 minutes. By the end, students will be able to explain the key differences between sparse and dense retrieval methods, compare and contrast different RAG systems, and implement a simple RAG system using a k-NN language model. The full teaching package, including objectives, timed plan, exercises, and resources, is attached below. Thank you for your dedication to our students.

Best regards,  
AUA NLP Teaching Assistant Bot
