# PRISM – An Ensemble ConvNeXt-Based Framework for Handwriting-Based Dyslexia Screening

**PRISM** is an experimental AI-powered handwriting screening platform that analyzes handwritten samples using a **5-Fold ConvNeXt-Tiny Ensemble with Attention-Based Multiple Instance Learning (Attention MIL)**.

The system combines deep learning, ensemble prediction, and explainable AI techniques to identify handwriting patterns associated with potential dyslexia-related indicators.

Unlike a conventional single-model classification system, PRISM uses multiple independently trained models to generate an ensemble screening score, estimate prediction variability, and visualize handwriting regions that contribute to the model's output.

> **Important:** PRISM is an experimental screening tool intended to support professional review. It is not a diagnostic system and cannot replace formal assessment by qualified professionals.

---

## ✨ Key Features

- **5-Fold Deep Learning Ensemble:** Combines five independently trained ConvNeXt-Tiny models for more robust screening predictions.
- **Attention-Based MIL:** Analyzes multiple handwriting patches and learns which regions contribute more significantly to the final prediction.
- **Ensemble Uncertainty Estimation:** Measures prediction variation across the available model folds.
- **Explainable AI:** Uses Grad-CAM and Integrated Gradients to visualize model-relevant handwriting regions and stroke-level attribution.
- **Interactive Web Application:** Provides a complete interface for authentication, handwriting uploads, screening, results, and history management.
- **PDF Report Generation:** Generates downloadable screening reports containing prediction details and visual explanations.
- **Secure Authentication:** Integrates Supabase authentication and user-specific data access policies.
- **Page-Level Analysis:** Processes complete handwriting samples rather than relying exclusively on isolated character images.

---

## 🧠 System Architecture

PRISM follows a modular architecture consisting of four major layers:

1. **Presentation Layer:** Handles user interaction, authentication, handwriting uploads, and result visualization.
2. **Backend API Layer:** Manages requests, validates user sessions, and communicates with the inference engine.
3. **AI Processing Layer:** Performs image preprocessing, patch extraction, feature extraction, attention pooling, and ensemble prediction.
4. **Data and Reporting Layer:** Handles user profiles, screening history, optional image storage, and PDF report generation.

### High-Level Architecture

```mermaid
flowchart TB
    U["User / Professional"]

    subgraph FRONTEND["Presentation Layer"]
        UI["PRISM Web Application<br/>HTML • CSS • JavaScript"]
        AUTH["Supabase Authentication"]
        UPLOAD["Handwriting Upload"]
        RESULT["Results & Visualization"]
    end

    subgraph BACKEND["Backend Layer"]
        API["FastAPI REST API"]
        VALIDATE["Image Validation"]
        ENGINE["Screening Engine"]
    end

    subgraph AI["AI Processing Layer"]
        PRE["Image Preprocessing<br/>Grayscale • Normalization • Resize"]
        PATCH["Overlapping Patch Extraction"]
        
        subgraph ENSEMBLE["5-Fold ConvNeXt-Tiny Ensemble"]
            F0["Fold 1<br/>ConvNeXt + Attention MIL + Head"]
            F1["Fold 2<br/>ConvNeXt + Attention MIL + Head"]
            F2["Fold 3<br/>ConvNeXt + Attention MIL + Head"]
            F3["Fold 4<br/>ConvNeXt + Attention MIL + Head"]
            F4["Fold 5<br/>ConvNeXt + Attention MIL + Head"]
        end

        AGG["Ensemble Aggregation"]
        EXPLAIN["Grad-CAM & Integrated Gradients"]
    end

    subgraph DATA["Data & Reporting Layer"]
        DB["Supabase PostgreSQL"]
        PDF["ReportLab PDF Generator"]
    end

    U --> UI
    UI --> AUTH
    UI --> UPLOAD
    UPLOAD --> API
    API --> VALIDATE
    VALIDATE --> ENGINE
    ENGINE --> PRE
    PRE --> PATCH
    PATCH --> F0
    PATCH --> F1
    PATCH --> F2
    PATCH --> F3
    PATCH --> F4

    F0 --> AGG
    F1 --> AGG
    F2 --> AGG
    F3 --> AGG
    F4 --> AGG

    AGG --> EXPLAIN
    EXPLAIN --> API
    API --> RESULT
    RESULT --> UI
    API <--> DB
    API --> PDF
    PDF --> UI
```

---

## 🔬 Deep Learning Architecture

The core of PRISM is a five-fold ensemble architecture built around ConvNeXt-Tiny and Attention-Based Multiple Instance Learning.

### 1. Image Preprocessing

The uploaded handwriting specimen passes through a preprocessing pipeline before entering the neural network.

The major preprocessing operations include:

- Conversion of the input image into grayscale.
- Background inversion when white ink on a dark background is detected.
- Removal of horizontal ruling lines.
- Aspect-ratio-preserving resizing with padding to **512 × 512 pixels**.
- Mean and standard deviation-based normalization.

This produces a standardized representation of the handwriting sample.

### 2. Patch Extraction

Instead of processing the entire page as a single feature representation, PRISM divides the normalized handwriting image into overlapping patches.

- Input image: 512 × 512 pixels.
- Patch size: 224 × 224 pixels.
- Patch stride: 112 pixels.
- Number of patches: 9 for the standard 512 × 512 input.

Overlapping patches allow the model to examine different handwriting regions while retaining spatial coverage.

### 3. ConvNeXt-Tiny Feature Extraction

Each patch is independently passed through a ConvNeXt-Tiny feature extractor.

The feature extractor converts the visual information in each handwriting patch into a high-dimensional feature representation.

These representations capture visual characteristics of handwriting, which are subsequently processed by the attention mechanism.

### 4. Attention-Based Multiple Instance Learning (Attention MIL)

Attention MIL operates on the feature vectors generated from the nine patches.

It learns an attention weight for each patch, assigning different importance to different handwriting regions.

The attention mechanism consists of:

- A linear projection layer.
- A Tanh activation function.
- An attention scoring layer.
- Softmax-based attention normalization.

The weighted patch features are combined into a single page-level feature embedding.

This allows the network to focus more strongly on informative handwriting regions rather than treating every patch equally.

### 5. Five-Fold Ensemble Learning

PRISM uses five independently trained models generated through a five-fold cross-validation training strategy.

Each fold contains its own:

- ConvNeXt-Tiny feature extractor.
- Attention MIL module.
- Final classification head.

All five models independently process the same preprocessed handwriting sample.

Their individual prediction probabilities are aggregated using mean-based ensemble averaging.

The ensemble score is calculated as:

\[
P_{\text{ensemble}} =
\frac{1}{5}\sum_{i=1}^{5}P_i
\]

Where:

- \(P_i\) represents the prediction probability from the individual fold.
- \(P_{\text{ensemble}}\) represents the final ensemble probability.

The screening threshold is 0.50.

- Score ≥ 0.50: Elevated screening signal.
- Score < 0.50: No elevated screening signal detected.

The system also calculates the standard deviation, minimum, and maximum of the available fold predictions to represent model disagreement.

**Note:** The inference engine uses the available successfully loaded checkpoints. Therefore, the actual number of contributing models can be fewer than five if some checkpoints are unavailable.

---

## 🔍 Explainable AI (XAI)

PRISM incorporates two explainability techniques to make the model's behavior more interpretable.

### 1. Grad-CAM (Gradient-weighted Class Activation Mapping)

Grad-CAM generates a visual heatmap highlighting handwriting regions that contribute positively to the ensemble screening score.

It helps users understand which image regions are influential in the model's prediction.

The implementation combines gradient-based contributions from the loaded ensemble models.

### 2. Integrated Gradients

Integrated Gradients provides pixel-level attribution by comparing the input handwriting image against a baseline representing blank paper.

PRISM uses a multi-step gradient approximation to estimate the contribution of individual pixels.

The resulting attribution is combined with handwriting stroke segmentation to visualize regions associated with the model's output.

These explanations describe model behavior, not clinically established handwriting abnormalities.

---

## 🔄 Complete Application Workflow

The application follows the workflow below:

**Step 1 – User Authentication**

Users sign in or create an account through Supabase Authentication.

**Step 2 – Handwriting Upload**

The user uploads a handwriting specimen through the PRISM web interface.

**Step 3 – Request Validation**

The frontend sends the image to the FastAPI backend with the authenticated user's bearer token.

The backend validates the session and uploaded image.

**Step 4 – Image Preprocessing**

The image is converted into a standardized 512 × 512 representation.

**Step 5 – Patch Extraction**

The processed image is divided into nine overlapping patches.

**Step 6 – Parallel Model Evaluation**

Each of the five independently trained ConvNeXt-Tiny + Attention MIL models evaluates the handwriting sample.

**Step 7 – Ensemble Prediction**

The individual predictions are aggregated to calculate the final screening score and fold disagreement.

**Step 8 – Explainability Generation**

Grad-CAM and Integrated Gradients generate visual explanations of the model's output.

**Step 9 – Result Visualization**

The frontend displays the screening classification, risk score, uncertainty information, and available visual explanations.

**Step 10 – History and Report Generation**

Users can explicitly save screening results and optionally retain original images or overlays. They can also generate and download a PDF screening report.

---

## 🛠️ Technology Stack

| Component | Technologies |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Frontend Build Tool | Vite |
| Backend | Python, FastAPI |
| Deep Learning | PyTorch, TorchVision |
| Feature Extraction | ConvNeXt-Tiny |
| Attention Mechanism | Attention-Based MIL |
| Image Processing | OpenCV, Pillow, NumPy |
| Explainable AI | Grad-CAM, Integrated Gradients |
| Database | Supabase PostgreSQL |
| Authentication | Supabase Auth |
| PDF Generation | ReportLab |
| Model Training | Google Colab |
| Version Control | Git, GitHub |

---

## 📂 Project Structure

```text
PRISM/
│
├── colab/
│   ├── Dyslexia_Screening_Colab.ipynb
│   ├── build_notebook.py
│   ├── run_comparative_ablation.py
│   └── README.md
│
├── frontend-new/
│   ├── src/
│   ├── public/
│   ├── e2e/
│   ├── index.html
│   ├── package.json
│   └── README.md
│
├── frontend/
│   └── Legacy React frontend
│
├── src/
│   ├── api.py
│   ├── auth.py
│   ├── config.py
│   ├── model_page.py
│   ├── screening_engine.py
│   ├── preprocess.py
│   ├── explain_ig.py
│   └── report_generator.py
│
├── supabase/
│   ├── schema.sql
│   └── tests/
│
├── tests/
│
├── requirements.txt
├── AGENTS.md
└── README.md
```

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Node.js 22.12 or later.
- Git.
- A Supabase project.
- Compatible PyTorch and TorchVision installations.
- Trained model checkpoints.

### 1. Clone the Repository

```bash
git clone https://github.com/SaiCharan0417/PRISM.git
cd PRISM
```

### 2. Install Backend Dependencies

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### 3. Configure Supabase

Create a Supabase project and configure the following environment variables.

**PowerShell:**

```powershell
$env:SUPABASE_URL = "https://your-project.supabase.co"
$env:SUPABASE_PUBLISHABLE_KEY = "your-publishable-key"
```

Apply the database schema from:

```text
supabase/schema.sql
```

For an existing database, review the supplied migrations and policies before applying the schema.

### 4. Configure Model Checkpoints

The trained model checkpoints are supplied separately and are not included in the repository.

Place the available checkpoints inside:

```text
outputs/
└── checkpoints/
    ├── convnext_fold0_best.pt
    ├── convnext_fold1_best.pt
    ├── convnext_fold2_best.pt
    ├── convnext_fold3_best.pt
    └── convnext_fold4_best.pt
```

Refer to `colab/README.md` for the model training and checkpoint generation process.

### 5. Start the Backend

From the repository root:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload --reload-dir src
```

Backend API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Start the Frontend

Open another terminal:

```bash
cd frontend-new
npm ci
```

Create the environment file:

```bash
Copy-Item .env.example .env
```

Configure the frontend environment variables:

```env
VITE_API_URL=http://127.0.0.1:8000
VITE_SUPABASE_URL=https://your-project.supabase.co
VITE_SUPABASE_ANON_KEY=your-public-anon-key
```

Start the development server:

```bash
npm run dev
```

Open:

```text
http://127.0.0.1:5173
```

---

## 🔗 Backend API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks backend and compute device status. |
| GET | `/docs` | Opens interactive API documentation. |
| POST | `/api/v1/screen` | Performs handwriting screening and returns model results and available visual explanations. |
| POST | `/api/v1/report` | Generates a downloadable PDF screening report. |
| POST | `/api/v1/screen-letters-ig` | Performs character segmentation and stroke attribution research analysis. |
| POST | `/predict` | Legacy frontend compatibility endpoint. |

All POST endpoints require a valid Supabase bearer token.

---

## 📊 Model Training

The model training workflow is implemented in the Google Colab notebook available in the `colab/` directory.

The training process includes:

1. Dataset preparation and preprocessing.
2. Grouped five-fold cross-validation.
3. Training and evaluation of individual model configurations.
4. ConvNeXt-Tiny feature extraction with Attention MIL.
5. Comparative model evaluation and ablation experiments.
6. Integrated Gradients and Grad-CAM visualization.
7. Exporting the trained fold checkpoints.

The resulting checkpoints are used by the FastAPI inference engine.

Refer to the [Colab Training Guide](colab/README.md) for detailed instructions.

---

## 🧪 Testing and Verification

### Backend Tests

From the repository root:

```bash
python -m pytest -q
```

### Frontend Tests

From `frontend-new/`:

```bash
npm run lint
npm test
npm run build
npm run test:e2e
npm run test:production
```

The test suite includes synthetic image/model tests, PDF and attribution regression checks, and frontend workflow verification.

---

## 🔐 Security and Data Privacy

PRISM uses Supabase authentication to protect screening and report endpoints.

- Authenticated API requests are validated against Supabase Auth.
- Screening records are scoped to individual user accounts through Row-Level Security (RLS).
- Screening history is saved only when users explicitly choose to save a result.
- Original handwriting images and overlays are not retained by default.
- Supabase service-role credentials must never be exposed in frontend environment variables.
- The repository does not include raw handwriting datasets or trained model weights.

---

## 🚀 Future Scope

Potential directions for further development include:

- Expanding handwriting datasets for broader evaluation.
- Exploring additional handwriting characteristics and feature representations.
- Improving model generalization across different writing styles.
- Evaluating additional deep learning architectures.
- Enhancing explainability and visualization capabilities.
- Conducting more extensive validation with qualified domain professionals.

---

## ⚠️ Disclaimer

PRISM is an experimental research and screening platform designed to explore handwriting-based indicators associated with dyslexia.

The predictions, scores, and visualizations are generated by machine learning models and should not be interpreted as medical or educational diagnoses.

A qualified professional must conduct formal assessments before any diagnostic or intervention-related decisions.

---

## 👨‍💻 Project

**PRISM – An Ensemble ConvNeXt Framework for Handwriting-Based Dyslexia Screening**

Developed as an academic project under the NGIT Project School initiative.

**Repository:** [SaiCharan0417/PRISM](https://github.com/SaiCharan0417/PRISM)

---

⭐ If you find this project interesting, consider giving the repository a star!
