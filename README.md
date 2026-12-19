# Ridima Jain

I like building ML pipelines from scratch and understanding why they work before I reach for a library.

Portfolio: [logitghost.github.io](https://logitghost.github.io)

## Projects

**Neural Probabilistic Language Model**
Character-level model in PyTorch following Bengio et al. (2003), trained on ~32K names. Test cross-entropy of 2.15 vs 3.30 for random guessing, and it generates believable new names. Part of working through Karpathy's Zero to Hero series.

**RAG Document Retrieval Pipeline**
PDF Q&A over my own course notes: PyMuPDF + LangChain for ingestion, MiniLM embeddings, ChromaDB for storage, top-k retrieval with score thresholding.

**Employee Attrition Prediction**
Merged 5 HR data sources for ~4.4K employees and built features from in/out-time logs (avg work hours, late ratio, attendance rate). Average work hours turned out to be the strongest predictor. Random Forest in a leakage-safe sklearn pipeline hit 97% accuracy and 0.99 ROC-AUC, and attrition recall went from 25% to 83% against the baseline.

**Stellar Classification (Kaggle Playground)**
577K+ astronomical records, classifying Galaxy / Quasar / Star. Engineered color indices and spherical coordinate features, then compared a class-balanced LightGBM against logistic regression. LightGBM got 96% accuracy and 0.95 macro F1.

## Hackathons

- **Hackman X 2026 :** built the retrieval and API layers of RouteMesh, a router that sends each prompt to a small or large local LLM (Qwen2.5 1.5B / 3B) depending on predicted difficulty.
- **UIDAI Data Hackathon 2026:** analysed anonymised Aadhaar enrolment and update data. Full writeup in a Kaggle notebook.

## Stack

Python, PyTorch, scikit-learn, LightGBM, pandas, NumPy, LangChain, ChromaDB, Sentence-Transformers, Git
