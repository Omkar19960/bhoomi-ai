# BHOOMI AI

**From Crop Images to Explainable AI Decisions**

BHOOMI AI is a plant-disease detection project built around a selected
PlantVillage dataset subset, a custom CNN, EfficientNetB0, and planned
explainable AI and advisory features.

> **Current repository status:** Phase 1 is implemented, the training
> experiment is available in a notebook, and saved `.keras` model files exist.
> No reusable prediction API, independent evaluation pipeline, Grad-CAM module,
> or production frontend integration is implemented yet.

## Problem statement

Early identification of crop disease can help farmers, agricultural advisors,
and researchers reduce crop loss and make more informed decisions. This project
explores whether leaf images can be classified into crop-disease categories
and whether model explanations can identify the image regions influencing a
prediction.

## Project objectives

- Classify selected PlantVillage leaf images into 18 crop-disease classes.
- Compare a custom CNN with transfer-learning EfficientNetB0.
- Reproduce and document the notebook-reported model metrics.
- Add explainable Grad-CAM visualizations.
- Build a reusable preprocessing and prediction pipeline.
- Extend the existing FastAPI and Streamlit foundation for model inference.

## Key features

### Implemented

- FastAPI application with `/`, `/health`, Swagger UI, and system routing.
- Pydantic environment settings.
- SQLAlchemy database/session foundation.
- Streamlit overview dashboard with feature-status placeholders.
- Dataset preparation and split CSV files.
- Custom CNN and EfficientNetB0 training notebook.
- Saved custom CNN and EfficientNetB0 model artifacts.
- Notebook Grad-CAM demonstrations.
- Phase 1 API tests.

### Partially implemented

- CNN and EfficientNet model training in a Jupyter notebook.
- Grad-CAM code that is not yet reusable or independently validated.
- Dataset split and class mapping derived in the notebook.

### Planned

- Independent model loading and evaluation.
- Reusable prediction pipeline.
- FastAPI image, model-information, and Grad-CAM endpoints.
- Streamlit image upload and explanation interface.
- Saved classification reports and confusion matrices.
- Uncertainty estimation.
- Marathi, Hindi, and English advisory support.
- Retrieval-augmented generative AI.

## Technology stack

- Python 3.11 target for deep-learning verification
- TensorFlow/Keras for model training and future inference
- EfficientNetB0
- NumPy, Pandas, Pillow, Scikit-learn
- FastAPI and Uvicorn
- Streamlit
- SQLAlchemy and PostgreSQL-compatible Psycopg
- Pydantic Settings
- Pytest and HTTPX
- Docker and Docker Compose

TensorFlow and the deep-learning inference stack are not installed in the
existing `.venv` and are not yet included in `requirements.txt`. The proposed
Python 3.11 TensorFlow/OpenCV/NumPy environment must be approved and verified
before it is used.

## Dataset

The project contains the PlantVillage dataset under:

[datasets/PlantVillage-Dataset-master/](datasets/PlantVillage-Dataset-master/)

Verified dataset facts:

- Original PlantVillage classes: 38
- Original color dataset images: 54,305
- Selected images: 29,254
- Selected classification classes: 18
- Supported crops: corn, potato, soybean, and tomato
- Image dimensions: `256 × 256`
- Main verified format: JPEG/RGB
- No missing paths or unreadable test images were found in the split verification
- Train rows: 20,477
- Validation rows: 4,388
- Test rows: 4,389

Split files:

- [train.csv](datasets/processed/train.csv)
- [validation.csv](datasets/processed/validation.csv)
- [test.csv](datasets/processed/test.csv)

The same 18 labels appear in all three splits. The split CSVs contain absolute
Windows paths in the current workspace and should be regenerated or
path-normalized before publishing or moving the project to another machine.

## Supported crops and classes

| Index | Class |
|---:|---|
| 0 | Corn — Cercospora leaf spot |
| 1 | Corn — Common rust |
| 2 | Corn — Northern leaf blight |
| 3 | Corn — healthy |
| 4 | Potato — Early blight |
| 5 | Potato — Late blight |
| 6 | Potato — healthy |
| 7 | Soybean — healthy |
| 8 | Tomato — Bacterial spot |
| 9 | Tomato — Early blight |
| 10 | Tomato — Late blight |
| 11 | Tomato — Leaf mold |
| 12 | Tomato — Septoria leaf spot |
| 13 | Tomato — Spider mites |
| 14 | Tomato — Target spot |
| 15 | Tomato — Yellow leaf curl virus |
| 16 | Tomato — Mosaic virus |
| 17 | Tomato — healthy |

The selected dataset is imbalanced. Soybean healthy, tomato yellow leaf curl
virus, and other high-frequency classes have significantly more samples than
classes such as potato healthy and tomato mosaic virus.

## Dataset preprocessing

The notebook uses:

- 256 × 256 input dimensions
- Three RGB channels
- Batched image loading through `ImageDataGenerator`
- No test augmentation
- `shuffle=False` for test evaluation
- Categorical class encoding

Preprocessing is model-specific:

- Custom CNN: `rescale=1./255`, producing a 0–1 input range.
- EfficientNetB0: no manual rescaling in the training generator. EfficientNetB0
  was trained on 0–255 input values and must not use the CNN-scaled test
  generator directly.

The notebook recorded a later EfficientNetB0 accuracy of 6.54% alongside a
92.37% CNN result. The notebook also separately reported EfficientNetB0 test
accuracy of 97.86% under a dedicated EfficientNet generator. The discrepancy
has not been independently reproduced and remains unresolved.

## Deep learning architectures

### Custom CNN

Notebook variables:

- `model`
- `cnn_model.keras`
- `cnn_improved.keras`

Saved architecture:

- Input: `(256, 256, 3)`
- Conv2D 32 → MaxPool
- Conv2D 64 → MaxPool
- Conv2D 128 → MaxPool
- Flatten
- Dense 128, ReLU
- Dropout 0.5
- Dense 18, Softmax
- Parameters: 14,841,298
- Grad-CAM layer: `conv2d_2`

Training configuration:

- Optimizer: Adam
- Learning rate: approximately `0.001`
- Loss: categorical cross-entropy
- Metric: accuracy
- Initial training: 10 epochs
- Improved training: 20 epochs
- Early stopping monitored validation loss with patience 3

### EfficientNetB0

Notebook variables:

- `base_model`
- `eff_model`

Saved architecture:

- EfficientNetB0 with ImageNet weights and top removed
- Input: `(256, 256, 3)`
- Base model frozen
- Global average pooling
- Dense 128, ReLU
- Dropout 0.5
- Dense 18, Softmax
- Total parameters: 4,215,861
- Trainable parameters: 166,290
- Frozen parameters: 4,049,571
- Grad-CAM layer: `top_activation`

Training configuration:

- Optimizer: Adam
- Learning rate: approximately `0.001`
- Loss: categorical cross-entropy
- Metric: accuracy
- 10 epochs
- Early stopping monitored validation loss with patience 3

## Training methodology

The [training and evaluation notebook](notebooks/01_dataset_exploration.ipynb)
creates train, validation, and test generators, trains the CNN and EfficientNet
models, saves `.keras` artifacts, and contains preliminary classification,
confusion-matrix, and Grad-CAM code.

The notebook's training history should be treated as historical experimental
output. It has not been independently reproduced in a compatible Python 3.11
environment.

## Evaluation metrics

The intended evaluation set includes:

- Accuracy
- Loss
- Precision
- Recall
- F1-score
- Macro average
- Weighted average
- Classification report
- Confusion matrix
- Model comparison chart

A reusable evaluation implementation and saved reports are not yet present.

## Model comparison

| Model | Notebook-reported test accuracy | Notebook-reported test loss |
|---|---:|---:|
| Custom CNN, improved | Approximately 92.37% | Approximately 0.2642 |
| EfficientNetB0 | Approximately 97.86% | Approximately 0.0681 |

These values are **not independently verified**. A later notebook comparison
reported 92.37% for CNN and 6.54% for EfficientNetB0. Because the
preprocessing mismatch is not yet resolved, the EfficientNet result should not
be published as verified model performance until isolated evaluation is
completed.

Both saved model files have an 18-unit softmax output. TensorFlow/Keras model
loading and isolated test evaluation have not been completed in the current
environment.

## Grad-CAM explainability

A notebook-level demonstration exists for:

- CNN layer `conv2d_2`
- EfficientNetB0 layer `top_activation`
- Original image
- Heatmap
- Heatmap overlay
- Predicted class and confidence

This is **not** yet a reusable module or API feature. No saved Grad-CAM output
has been validated outside the notebook.

## Project architecture

```mermaid
flowchart LR
    A[Leaf image] --> B[Prediction pipeline - planned]
    B --> C[Custom CNN]
    B --> D[EfficientNetB0]
    C --> E[FastAPI - system routes only]
    D --> E
    E --> F[Streamlit - overview only]
    B --> G[Grad-CAM - notebook only]
```

## Folder structure

```text
bhoomi-ai/
├── backend/              # FastAPI application and system routes
├── config/               # Pydantic settings
├── datasets/             # Dataset and split data; large data excluded from Git
├── deep_learning/        # Reserved for prediction/model modules
├── docs/                 # Project documentation
├── evaluation/           # Reserved for evaluation implementation/reports
├── experiments/          # Reserved for experiment artifacts
├── frontend/             # Streamlit overview dashboard
├── genai/                # Reserved for future advisory/RAG integration
├── logs/                 # Runtime logs
├── models/               # Saved .keras models and future registry
├── notebooks/            # Dataset and model training notebook
├── outputs/              # Reserved for reports and visualizations
├── tests/                # Phase 1 API tests
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Installation

The existing `requirements.txt` describes the Phase 1 application. TensorFlow
model verification uses a separate Python 3.11 environment and must not be
installed into the existing `.venv`.

Python 3.11 is recommended for the future deep-learning environment.

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Do not activate or modify the existing `.venv`.

## Environment setup

Create configuration in `.env` from `.env.example`. `.env` is ignored and must
not contain real credentials.

Supported local database default:

```text
DATABASE_URL=sqlite:///./bhoomi_ai.db
```

For PostgreSQL, use a local or approved PostgreSQL connection string in `.env`.
Do not commit the credentialed URL.

## Running the project

FastAPI:

```powershell
uvicorn backend.main:app --reload
```

- API: http://127.0.0.1:8000/
- Health: http://127.0.0.1:8000/health
- Swagger: http://127.0.0.1:8000/docs

Streamlit:

```powershell
streamlit run frontend/dashboard.py
```

- Dashboard: http://localhost:8501

Docker is optional and requires Docker Desktop:

```powershell
docker compose up --build
```

## Making predictions

Prediction is not currently available through the application. The existing
dashboard does not upload images, the backend has no prediction endpoint, and
no reusable prediction module exists.

Until implementation is completed, the saved models should not be presented as
an operational web prediction service.

## Dataset and model distribution

The complete PlantVillage dataset is not committed to this repository. Obtain
it separately from the official PlantVillage or PlantVillage-Dataset sources
linked above, preserve the selected class folders, and place it under
`datasets/PlantVillage-Dataset-master/`.

The split CSV files currently use machine-specific absolute Windows paths.
Before training or publishing, regenerate those CSV files with project-relative
paths or normalize `Image_Path` during data loading.

The `.keras` model files are intentionally excluded from normal Git tracking
because `cnn_model.keras` and `cnn_improved.keras` are approximately 169.89 MB
each. They exceed GitHub's 100 MB individual-file limit.

Recommended distribution options:

- Publish approved model artifacts as GitHub Releases.
- Use Git LFS for model versioning if Git LFS is explicitly adopted later.
- Document checksums and the required model filename for every release.

Do not download, retrain, or replace an existing model unless the model
version, preprocessing requirements, and evaluation results are documented.

## Screenshots

Screenshots are intentionally not included until the frontend is
application-integrated and a verified image workflow is available.

## Limitations

- TensorFlow/Keras are not installed in the existing environment.
- Saved model weights have not been independently loaded and evaluated.
- EfficientNet preprocessing/evaluation discrepancy remains unresolved.
- The 18-class dataset is imbalanced.
- The split CSVs contain machine-specific absolute paths.
- No reusable Grad-CAM module exists.
- No backend/model integration exists.
- No prediction or frontend upload workflow exists.
- GenAI/RAG and multilingual support are not implemented.
- Model results are not operationally verified until independent evaluation.

## Future improvements

- Verify both `.keras` models in a separate Python 3.11 environment.
- Implement model-specific preprocessing and isolated evaluation.
- Add precision, recall, F1, macro, weighted, and confusion-matrix reports.
- Add reusable Grad-CAM for both architectures.
- Add FastAPI prediction and explanation endpoints.
- Add Streamlit image upload and result visualization.
- Add uncertainty estimation.
- Track experiments with MLflow.
- Add PostgreSQL migrations.
- Add Marathi, Hindi, and English advisory features.
- Add retrieval-augmented agricultural guidance.
- Add Dockerized TensorFlow inference with CPU-only dependencies.

## Dataset attribution and references

- PlantVillage: https://plantvillage.psu.edu/
- PlantVillage GitHub dataset: https://github.com/spMohanty/PlantVillage-Dataset
- TensorFlow/Keras: https://www.tensorflow.org/
- EfficientNet: https://arxiv.org/abs/1905.11946

Refer to the [dataset attribution file](datasets/PlantVillage-Dataset-master/PlantVillage-Dataset-master/CITATION.cff)
where applicable. The PlantVillage dataset should not be reproduced in full in
this repository.

## License

No repository license is currently selected. An MIT license is recommended for
the project code if the repository owner confirms the choice, but this should
be verified against dataset and upstream license requirements before
publication.

## Tests

Current tests cover the existing Phase 1 API only:

```powershell
python -m pytest
```

Deep-learning model, preprocessing, prediction, and Grad-CAM tests are not yet
implemented.