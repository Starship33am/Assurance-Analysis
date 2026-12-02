FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/srv/app/partie1_ml
WORKDIR /srv/app
COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt \
    && useradd --system --no-create-home api
COPY partie1_ml/feature_eng.py partie1_ml/model.joblib ./partie1_ml/
COPY partie3_mlops/__init__.py partie3_mlops/app.py ./partie3_mlops/
USER api
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "partie3_mlops.app:app", "--host", "0.0.0.0", "--port", "8000"]
