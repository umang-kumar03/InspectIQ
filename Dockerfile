FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt pip install --no-cache-dir -r requirements.txt && useradd -m -u 10001 inspector
COPY --chown=inspector:inspector app.py ./
COPY --chown=inspector:inspector src/inspectiq/__init__.py src/inspectiq/inference.py ./src/inspectiq/
COPY --chown=inspector:inspector .streamlit/config.toml ./.streamlit/
USER inspector
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true"]
