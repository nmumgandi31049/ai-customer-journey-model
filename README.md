# AI-Powered Customer Journey Optimization Agent

This repository contains a working AI model project for predicting purchase intent / customer friction using e-commerce session behavior.

## Included
- `train_model.py` - trains the model and saves artifacts
- `app.py` - FastAPI app for inference
- `demo_cli.py` - simple local prediction demo
- `requirements.txt` - dependencies
- `sample_request.json` - example inference payload

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate   # Mac/Linux
# .venv\Scripts\activate   # Windows
pip install -r requirements.txt
python train_model.py
uvicorn app:app --reload
