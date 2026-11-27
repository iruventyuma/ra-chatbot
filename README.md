# 🩺 Rheumatoid Arthritis AI Assistant

**An AI-powered multilingual chatbot for Rheumatoid Arthritis analysis using Deep Learning, Retrieval-Augmented Generation (RAG), and Explainable AI.**

## 📌 About the Project

The Rheumatoid Arthritis AI Assistant is an intelligent decision-support application designed to assist in understanding RA through hand X-ray analysis, symptom assessment, similar-case retrieval, and medical question answering.

It combines computer vision, hybrid information retrieval, and Generative AI to provide interactive responses in English, Hindi, and Telugu.

## ✨ Key Features

- **X-ray Analysis:** Processes hand X-ray images and retrieves similar cases.
- **ViT Classification:** Experimental RA classification using Vision Transformers.
- **Explainable AI:** Grad-CAM visualizations for model predictions.
- **ACR/EULAR Assessment:** Guided symptom collection and rule-based scoring.
- **Hybrid RAG:** Combines FAISS and BM25 retrieval with Reciprocal Rank Fusion.
- **Gemini Integration:** Generates context-grounded conversational responses.
- **Multilingual Support:** English, Hindi, and Telugu.
- **Interactive Interface:** Chat-based application built using Streamlit.

## 🏗️ System Architecture

```mermaid
flowchart TD
 A[User] --> B[Streamlit Interface]
 B --> C[X-ray Analysis]
 B --> D[Symptom Assessment]
 B --> E[Medical Questions]
 C --> F[ViT and FAISS Retrieval]
 D --> G[ACR/EULAR Scoring]
 E --> H[Hybrid RAG: FAISS + BM25]
 F --> I[Results and Explanations]
 G --> J[Gemini]
 H --> J
 I --> K[User Response]
 J --> K
```

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Language | Python |
| Frontend | Streamlit |
| Deep Learning | PyTorch, Transformers |
| Computer Vision | PIL, OpenCV |
| Classification | Vision Transformer |
| Explainability | Grad-CAM |
| Vector Search | FAISS |
| Retrieval | BM25, RRF |
| Generative AI | Gemini API |
| Embeddings | Sentence Transformers |

## 📊 Dataset

**RAM-H1200-v1**

[Hugging Face Dataset](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1)

Used for research involving hand X-ray analysis, joint localization, bone erosion, and joint space narrowing.

The dataset is not included in this repository and must be downloaded separately.

## ⚙️ Installation

**1. Clone the repository**

```bash
git clone https://github.com/iruventyuma/ra-chatbot.git
cd ra-chatbot
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
.\venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure Gemini API**

Create a `.env` file:

```env
GEMINI_API_KEY=your_api_key
```

**5. Build retrieval indices**

```bash
python scripts/build_indices.py
```

**6. Run the application**

```bash
streamlit run app.py
```

## 🧪 Evaluation

The project includes evaluation scripts for:

- Accuracy, Precision, Recall, F1-score and ROC-AUC.
- Classification baseline comparison.
- Patient-level split verification.
- Retrieval grounding.
- Multilingual consistency.

## 🔮 Future Enhancements

- BE and JSN model integration.
- Improved medical knowledge retrieval.
- Expanded dataset validation.
- Enhanced explainability.
- Comprehensive clinical evaluation.

## ⚠️ Disclaimer

This project is developed for academic research and educational purposes. It is an experimental AI-assisted decision-support system and must not be used as a substitute for professional medical diagnosis or treatment.

## 👩‍💻 Author

**Uma Iruventy**

B.Tech – Computer Science and Engineering (AI & ML)  
Vardhaman College of Engineering

[GitHub Profile](https://github.com/iruventyuma)

---

⭐ If you find this project interesting, consider starring the repository!
