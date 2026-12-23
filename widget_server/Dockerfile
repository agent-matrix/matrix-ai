FROM python:3.12-slim
WORKDIR /service
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 1000 widget
COPY --chown=widget:widget server.py index_docs.py sources.json ./
USER widget
ENV PYTHONDONTWRITEBYTECODE=1 KB_PATH=/home/widget/public.db
RUN MK_VECTOR_PROVIDER=sqlite python index_docs.py
EXPOSE 7860
CMD ["uvicorn","server:app","--host","0.0.0.0","--port","7860","--no-proxy-headers"]
