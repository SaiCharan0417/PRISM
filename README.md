# PRISM – Handwriting-Based Dyslexia Screening

PRISM is an experimental AI-powered handwriting screening platform built using a **5-Fold ConvNeXt-Tiny Ensemble with Attention-Based Multiple Instance Learning (Attention MIL)**.

It analyzes handwriting samples, generates an ensemble screening score, and provides visual explanations using Explainable AI techniques.

> **Disclaimer:** PRISM is an experimental screening tool, not a diagnostic system. Its results should not replace professional assessment.

## ✨ Key Features

- **5-Fold Ensemble Learning:** Combines independently trained ConvNeXt-Tiny models.
- **Attention-Based MIL:** Identifies informative regions across handwriting patches.
- **Uncertainty Estimation:** Measures prediction variation across model folds.
- **Explainable AI:** Uses Grad-CAM and Integrated Gradients.
- **Screening Reports:** Generates downloadable PDF reports.
- **User Authentication:** Supabase authentication and user-specific data access.
- **Screening History:** Allows users to save and review previous results.

## 🧠 Model Architecture

PRISM uses a page-level handwriting analysis pipeline:

1. **Preprocessing:** Converts handwriting images into standardized 512 × 512 representations.
2. **Patch Extraction:** Divides each image into nine overlapping 224 × 224 patches using a stride of 112.
3. **Feature Extraction:** ConvNeXt-Tiny extracts visual features from each patch.
4. **Attention MIL:** Assigns importance weights to patch features and combines them into a page-level representation.
5. **Ensemble Prediction:** Five independently trained fold models generate predictions, which are aggregated through mean probability averaging.
6. **Explainability:** Grad-CAM and Integrated Gradients visualize regions influencing the model output.

The screening threshold is **0.50**. The system also calculates prediction variation across available fold models. If some checkpoints are unavailable, fewer than five models may contribute.

## 🔄 Application Workflow

**User Login → Handwriting Upload → Image Validation → Preprocessing → Patch Extraction → Ensemble Prediction → Explainability → Results → History / PDF Report**

The frontend communicates with a FastAPI backend, while Supabase handles authentication and user-specific screening records.

## 🛠️ Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, TypeScript, CSS, Vite |
| Backend | Python, FastAPI |
| Deep Learning | PyTorch, TorchVision |
| Model | ConvNeXt-Tiny, Attention MIL |
| Image Processing | OpenCV, Pillow, NumPy |
| Explainable AI | Grad-CAM, Integrated Gradients |
| Database & Auth | Supabase, PostgreSQL |
| PDF Reports | ReportLab |
| Training | Google Colab |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
PRISM/
├── colab/          # Model training notebooks
├── frontend/       # Web application
├── src/            # FastAPI backend and AI pipeline
├── supabase/       # Database schema and policies
├── tests/          # Backend tests
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10+
- Node.js
- Git
- Supabase project
- Trained model checkpoints

### 1. Clone the repository

```bash
git clone https://github.com/SaiCharan0417/PRISM.git
cd PRISM
```

### 2. Install backend dependencies

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Configure the backend with your Supabase credentials:

```env
SUPABASE_URL=your-supabase-url
SUPABASE_PUBLISHABLE_KEY=your-publishable-key
```

Apply the database schema from `supabase/schema.sql`.

### 4. Add model checkpoints

Place the trained checkpoints in:

```text
outputs/checkpoints/
├── convnext_fold0_best.pt
├── convnext_fold1_best.pt
├── convnext_fold2_best.pt
├── convnext_fold3_best.pt
└── convnext_fold4_best.pt
```

Model weights are distributed separately and are not included in the repository. Refer to `colab/README.md` for training instructions.

### 5. Start the backend

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

API documentation: `http://127.0.0.1:8000/docs`

### 6. Start the frontend

```bash
cd frontend
npm ci
npm run dev
```

Configure the frontend environment variables in its `.env` file:

```env
VITE_API_URL=http://127.0.0.1:8000
VITE_SUPABASE_URL=your-supabase-url
VITE_SUPABASE_ANON_KEY=your-public-anon-key
```

## 🔗 Backend API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Backend health check |
| GET | `/docs` | Interactive API documentation |
| POST | `/api/v1/screen` | Handwriting screening |
| POST | `/api/v1/report` | PDF report generation |
| POST | `/api/v1/screen-letters-ig` | Character-level attribution analysis |
| POST | `/predict` | Legacy compatibility endpoint |

Protected POST endpoints require a valid Supabase bearer token.

## 📊 Model Training

The Google Colab notebook in `colab/` contains the model training workflow:

- Dataset preparation and preprocessing
- Five-fold cross-validation
- ConvNeXt-Tiny feature extraction
- Attention MIL training
- Model evaluation and ablation experiments
- Explainability analysis
- Checkpoint generation

See [`colab/README.md`](colab/README.md) for details.

## 🧪 Testing

Backend:

```bash
python -m pytest -q
```

Frontend:

```bash
npm run lint
npm test
npm run build
```

## 🔐 Security and Privacy

- Supabase authentication protects user-specific endpoints.
- Row-Level Security (RLS) restricts access to individual users' records.
- Screening history is saved only when users choose to save results.
- Original handwriting images are not retained by default.
- Never expose Supabase service-role credentials in frontend code.

## 🚀 Future Scope

- Expand and diversify handwriting datasets.
- Improve generalization across writing styles.
- Explore additional deep learning architectures.
- Enhance explainability and visualization.
- Conduct broader validation with qualified professionals.

## 👨‍💻 Project

**PRISM – An Ensemble ConvNeXt-Based Framework for Handwriting-Based Dyslexia Screening**

Developed as an academic project under the NGIT Project School initiative.

**Repository:** [SaiCharan0417/PRISM](https://github.com/SaiCharan0417/PRISM)

⭐ If you find this project interesting, consider starring the repository!
