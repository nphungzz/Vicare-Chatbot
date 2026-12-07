# Vietnamese Medical RAG – Retrieval Evaluation

A Vietnamese medical question-answering RAG prototype built with **LangChain, Ollama, FAISS, BM25, BGE-M3, and Cross-Encoder reranking**. The project focuses on improving retrieval quality and preparing relevant medical context for a local LLM.

## Key result

| Metric | Baseline | Proposed pipeline | Improvement |
|---|---:|---:|---:|
| Recall@5 | 50% | **60%** | **+10 percentage points** |

The proposed pipeline improves Recall@5 from 50% to 60% on the reported evaluation, meaning the relevant reference document is retrieved in the top 5 results more often.

> Relative improvement: 20% compared with the 50% baseline. This is different from the absolute gain of 10 percentage points.

## Project overview

The system retrieves relevant medical answers for a Vietnamese question, reranks the candidates, prepares the context, and passes it to a local language model to generate an answer.

### Retrieval pipeline

1. **Dataset preparation**
   - Load the `tarudesu/ViHealthQA` dataset.
   - Use answer texts as the document corpus.
   - Remove email addresses and Vietnamese phone numbers from document content.
   - Deduplicate identical answer texts.
   - Split documents into chunks while preserving document metadata.

2. **Chunking**
   - `RecursiveCharacterTextSplitter`
   - Chunk size: `900` characters
   - Chunk overlap: `180` characters
   - Preserve `doc_id` and assign a `chunk_id` to each chunk.

3. **Embedding and indexing**
   - Embedding model: `BAAI/bge-m3`
   - Dense retrieval: FAISS
   - Sparse retrieval: BM25
   - Retrieve up to 15 candidates from each retriever.

4. **Hybrid retrieval**
   - Combine BM25 and FAISS using `EnsembleRetriever`.
   - Ensemble weights: BM25 `0.4`, FAISS `0.6`.

5. **Reranking**
   - Cross-Encoder: `BAAI/bge-reranker-v2-m3`
   - Rerank retrieved candidates and keep the top 5.

6. **Context preparation**
   - Apply `LongContextReorder` to reduce the Lost-in-the-Middle effect.
   - Format retrieved medical information and its source into the LLM context.

7. **Answer generation**
   - Local LLM served by Ollama: `qwen3:4b-instruct`
   - Temperature: `0`
   - The prompt instructs the model to answer only from the supplied context, avoid unsupported medical claims, and cite available sources.

## Evaluation

The notebook implements custom retrieval evaluation functions, including:

- **Recall@5 / Hit Rate@5:** whether the relevant gold document appears in the top 5 retrieved documents.
- **MRR@5:** rewards retrieving the relevant document at a higher rank.
- **Context hit rate:** whether the final reordered context contains the gold document.
- **Average context length:** measures the size of the context passed to the LLM.
- **Retrieval latency:** measures the time spent in retrieval, reranking, and context preparation.

### Recall@5 comparison

| System | Recall@5 |
|---|---:|
| Baseline | 50% |
| Proposed | **60%** |

The absolute gain is **10 percentage points**, equivalent to a **20% relative improvement** over the baseline.

*The percentages above are the results supplied for this project. Add the exact baseline configuration, evaluation sample count, and full evaluation output when reporting the experiment formally.*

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
- Ragas (installed in the environment; the current notebook's displayed evaluation code uses custom Recall/MRR/latency calculations rather than invoking Ragas metrics directly)

## Run the notebook

The notebook was developed for Google Colab with GPU support and a local Ollama server.

1. Open `RAG_ragas_eval.ipynb` in Google Colab.
2. Run the dependency installation cell.
3. Install and start Ollama.
4. Pull the required model:

   ```bash
   ollama pull qwen3:4b-instruct
   ```

5. Run the notebook cells in order to load the dataset, build the document corpus and indexes, initialize the retrievers and reranker, and evaluate the pipeline.

The embedding configuration in the notebook uses CUDA:

```python
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True, "batch_size": 64}
)
```

If running without a GPU, change `"cuda"` to `"cpu"`.

## Repository structure

```text
.
├── RAG_ragas_eval.ipynb   # Main experiment and evaluation notebook
└── README.md              # Project documentation
```

## Important evaluation note

In the current notebook, the document corpus is constructed from the `train`, `validation`, and `test` splits, while evaluation questions are taken from `validation`. This means validation answer documents can already exist in the retrieval corpus during validation evaluation.

For a leakage-free evaluation, build the retrieval corpus from the **training split only**, then evaluate against held-out validation or test questions and their corresponding gold documents. Re-run both baseline and proposed systems with the same corpus, evaluation questions, and `k=5` before treating the comparison as a final benchmark.

Also, the notebook currently sets `EVAL_SAMPLES = 20`; report the actual sample count used to obtain the 50% and 60% results. A small sample can make Recall@5 fluctuate substantially.

## Future improvements

- Re-run evaluation with a leakage-free corpus and a larger held-out evaluation set.
- Report Recall@1, Recall@3, Recall@5, MRR@5, and retrieval latency together.
- Evaluate answer quality and faithfulness with Ragas metrics such as Faithfulness, Answer Relevancy, and Context Precision/Recall.
- Compare dense-only, BM25-only, hybrid retrieval, and hybrid retrieval with reranking under the same evaluation setup.

---

**Disclaimer:** This is an experimental information-retrieval and question-answering project, not a medical diagnosis system. Its outputs should not replace advice from qualified healthcare professionals.
