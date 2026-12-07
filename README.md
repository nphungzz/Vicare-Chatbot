# Vietnamese Medical RAG – Retrieval Evaluation

A Vietnamese medical question-answering RAG prototype built with **LangChain, FAISS, BM25, BGE-M3, Cross-Encoder reranking, and Ollama**. The project focuses on improving retrieval quality and preparing relevant medical context for a local LLM.

## Project overview

The system retrieves relevant medical documents for a Vietnamese question, reranks candidate documents, prepares the final context, and passes it to a local language model to generate an answer.

### Pipeline

1. **Dataset preparation**
   - Dataset: `tarudesu/ViHealthQA`
   - Build a document corpus from the dataset's train, validation, and test splits.
   - Remove email addresses and Vietnamese phone numbers from document content.
   - Remove duplicate answer texts.
   - Preserve document metadata such as `doc_id` and source.

2. **Chunking**
   - `RecursiveCharacterTextSplitter`
   - Chunk size: `900` characters
   - Chunk overlap: `180` characters
   - Preserve `doc_id` and assign a `chunk_id` to each chunk.

3. **Indexing and retrieval**
   - Dense embedding model: `BAAI/bge-m3`
   - Vector index: FAISS
   - Sparse retrieval: BM25
   - Hybrid retrieval combines BM25 and FAISS.
   - Candidate retrieval uses up to 15 documents from each retriever.

4. **Reranking**
   - Cross-Encoder: `BAAI/bge-reranker-v2-m3`
   - Rerank candidate documents and select the top 5.

5. **Context preparation**
   - Apply LangChain `LongContextReorder` to mitigate the Lost-in-the-Middle effect.
   - Format retrieved medical information and its source into the context passed to the LLM.

6. **Answer generation**
   - Local LLM through Ollama: `qwen3:4b-instruct`
   - Temperature: `0`
   - The prompt instructs the model to answer only from the provided context, avoid unsupported medical claims, and cite available sources.

## Evaluation results

The notebook evaluates the retrieval pipeline on **20 validation examples** with `k=5`.

### Stage 2 – Hybrid Retrieval (before reranking)

| Metric | Result |
|---|---:|
| Recall@5 / Hit Rate@5 | 55.00% |
| MRR@5 | 0.5100 |

### Stage 3 – Cross-Encoder Reranking

| Metric | Before reranking | After reranking | Change |
|---|---:|---:|---:|
| Recall@5 / Hit Rate@5 | 55.00% | **60.00%** | **+5.00 percentage points** |
| MRR@5 | 0.5100 | **0.5417** | **+0.0317** |

The Cross-Encoder reranking stage improves Recall@5 from 55% to 60% and MRR@5 from 0.5100 to 0.5417 on this evaluation run.

### Stage 4 – Context Preparation

| Metric | Result |
|---|---:|
| Context contains Gold Document | **60.00%** |
| Average context length | 3,092 characters |
| Approximate average context size | 773 tokens |
| Average latency (Stages 2–4) | 49,660.3 ms/question |

The final context contains the gold document in 60% of evaluated questions. The average latency across retrieval, reranking, and context preparation is approximately **49.7 seconds per question** in the recorded run.

### Baseline comparison

An additional baseline comparison supplied for this project reports:

| System | Recall@5 |
|---|---:|
| Baseline | 50.00% |
| Proposed system | **60.00%** |
| Absolute improvement | **+10 percentage points** |
| Relative improvement | **+20%** |

The baseline comparison above is separate from the notebook's internal Stage 2 → Stage 3 comparison (55% → 60%). Keep these comparisons distinct when presenting results.

> **Evaluation scope:** The notebook sets `EVAL_SAMPLES = 20`. These results are from a small evaluation sample and should be treated as preliminary. Report the sample count alongside the metrics.

## Tech stack

- Python
- LangChain
- FAISS
- BM25 (`rank_bm25`)
- Hugging Face Sentence Transformers
- `BAAI/bge-m3`
- `BAAI/bge-reranker-v2-m3`
- Ollama
- `qwen3:4b-instruct`
- Hugging Face Datasets
- NumPy and Pandas

## Run the notebook

The notebook was developed for Google Colab with GPU support and an Ollama server.

1. Open `RAG_ragas_eval (1).ipynb` in Google Colab.
2. Run the dependency installation cells.
3. Install and start Ollama.
4. Pull the language model:

   ```bash
   ollama pull qwen3:4b-instruct
   ```

5. Run the notebook cells in order to load the dataset, build chunks and indexes, initialize retrievers and reranker, and evaluate the pipeline.

The embedding configuration uses CUDA:

```python
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cuda"},
    encode_kwargs={
        "normalize_embeddings": True,
        "batch_size": 64
    }
)
```

For CPU-only execution, change `"cuda"` to `"cpu"`.

## Repository structure

```text
.
├── RAG_ragas_eval (1).ipynb   # Main RAG experiment and evaluation notebook
└── README.md                 # Project documentation
```

## Limitations and next steps

- **Small evaluation set:** the current run evaluates only 20 examples. Evaluate on a larger held-out set for more reliable estimates.
- **Potential data leakage:** the notebook constructs the retrieval corpus from train, validation, and test splits, while evaluation questions are taken from the validation set. Therefore, validation gold documents may already be present in the retrieval corpus. For a leakage-free benchmark, build the corpus from the training split only and evaluate on held-out validation or test questions.
- **Latency:** the recorded average latency for Stages 2–4 is about 49.7 seconds per question. Profile retrieval, Cross-Encoder scoring, and context formatting separately to identify bottlenecks.
- **Ragas metrics:** although the notebook/file name refers to Ragas, the displayed evaluation routine currently computes custom retrieval metrics (Recall@5, MRR@5, context hit rate, context length, and latency). It does not show a Ragas evaluation call for answer-level metrics.

Potential next experiments:
- Compare BM25-only, dense-only, hybrid retrieval, and hybrid retrieval with reranking under the same evaluation setup.
- Report Recall@1, Recall@3, Recall@5, MRR@5, and latency.
- Evaluate answer quality and faithfulness with Ragas metrics such as Faithfulness, Answer Relevancy, and Context Precision/Recall.
- Re-run experiments with a larger evaluation set and a leakage-free corpus.

---

**Disclaimer:** This is an experimental information-retrieval and question-answering project, not a medical diagnosis system. Its outputs should not replace advice from qualified healthcare professionals.
