FROM node:24-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-fund --no-audit
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 DATABASE_URL=sqlite:////data/kyb.db
COPY backend/requirements.txt ./
# Without the line that installs this project itself: the code is copied below.
RUN sed -i '/^-e /d' requirements.txt && pip install --no-cache-dir -r requirements.txt
COPY backend/ ./backend/
COPY --from=frontend /build/dist ./frontend/dist
RUN useradd --uid 1000 app && mkdir -p /data evals/feedback_cases && chown app /data evals/feedback_cases
USER app
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=20s --start-interval=1s CMD \
  ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/openapi.json')"]
CMD ["uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
