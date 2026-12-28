# GitContext 🔍
### Understand Any Codebase. Explore Beyond the Code.

GitContext is an AI-powered GitHub Code Intelligence Platform that helps developers understand unfamiliar codebases through natural-language questions.

Simply provide a public GitHub repository URL, and GitContext analyses its source code, builds a searchable knowledge base, explores code relationships, and answers questions using relevant code evidence.

## ✨ Features

- **Dynamic Repository Analysis:** Analyse any supported public GitHub repository by entering its URL.
- **Syntax-Aware Code Chunking:** Uses Python AST to preserve functions and classes during code segmentation.
- **Hybrid Search:** Combines semantic search with BM25 keyword retrieval.
- **Reranking:** Reorders retrieved code chunks to improve relevance.
- **AI-Powered Q&A:** Ask natural-language questions about the repository.
- **Source Citations:** Answers include relevant file paths and line references.
- **Git History Intelligence:** Explore commits, authors, dates, and changed files.
- **Architecture Visualisation:** Explore statically detected Python module dependencies.
- **Change Impact Analysis:** Identify potentially affected files through dependency relationships.
- **Retrieval Evaluation:** Evaluate retrieval performance using Hit@K and Mean Reciprocal Rank (MRR).
- **Interactive Interface:** Explore the repository through a Gradio-based web interface.

## 🏗️ Architecture

```text
           GitHub Repository URL
                    |
                    v
             Repository Loader
                    |
                    v
              Source Files
                    |
                    v
          Syntax-Aware Chunking
                    |
                    v
          Local Embedding Model
                    |
                    v
             FAISS Vector Index
                    |
                    v
             Hybrid Retrieval
            (FAISS + BM25)
                    |
                    v
                 Reranker
                    |
                    v
          Relevant Code Context
                    |
                    v
             Gemini LLM
                    |
                    v
       Grounded Answer + Citations
```

Additional analysis modules provide Git history insights, Python dependency graphs, architecture visualisation, and change impact reports.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Frontend | Gradio |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| Keyword Search | BM25 |
| Reranking | Cross-Encoder |
| LLM | Google Gemini API |
| Code Analysis | Python AST |
| Git Integration | GitPython |
| Graph Analysis | NetworkX |
| Visualisation | Plotly |
| Development | Google Colab |

## 🚀 Getting Started

### Requirements

- Python environment or Google Colab
- Gemini API key
- Internet connection
- A public GitHub repository URL to analyse

### Run using Google Colab

1. Open the project notebook.
2. Install the required dependencies.
3. Add your Gemini API key to Colab Secrets using the name `GEMINI_API_KEY`.
4. Run the notebook cells in order.
5. Launch the Gradio interface.
6. Paste a public GitHub repository URL.
7. Start exploring the codebase!

## 💡 Example Questions

- Explain the architecture of this repository.
- Where is authentication implemented?
- How does data flow through the application?
- Which files define the main functionality?
- What happens when a particular function is called?
- Which modules depend on this file?

## 📊 Evaluation

GitContext includes a retrieval evaluation framework using:

- Hit@K
- Mean Reciprocal Rank (MRR)

These metrics help assess whether relevant repository files are retrieved for a given question. Answer correctness and citation accuracy require additional evaluation.

## ⚠️ Current Limitations

- Currently supports public GitHub repositories.
- Python receives AST-aware chunking and static dependency analysis; other supported file types receive general text chunking.
- Static dependency analysis may not capture dynamic imports or runtime relationships.
- Change impact analysis provides potential dependencies, not guaranteed predictions.
- The current Colab and Gradio share-link deployment is temporary.

## 🔐 Security

- Repository code is analysed as text and is not executed.
- Gemini API credentials should be stored securely in environment secrets.
- Private repository authentication is not currently supported.

## 🔮 Future Improvements

- Incremental indexing and embedding caching.
- Support for additional programming-language ASTs.
- More advanced function-level dependency and call-graph analysis.
- Improved answer and citation evaluation.
- Persistent multi-user repository storage.
- Permanent cloud deployment and custom domain support.

## 👨‍💻 Project

**GitContext — AI-Powered GitHub Code Intelligence**

Built to make understanding unfamiliar codebases easier through AI-powered retrieval, code analysis, and natural-language interaction.

---

*GitContext is an evolving project. More capabilities and improvements are in development.*
