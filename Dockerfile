FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY gateway ./gateway
RUN pip install --no-cache-dir .
COPY config ./config
USER nobody
EXPOSE 8000
CMD ["uvicorn", "gateway.app:from_env", "--factory", "--host", "0.0.0.0", "--port", "8000"]
