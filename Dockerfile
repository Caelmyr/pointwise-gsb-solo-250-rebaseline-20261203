FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 EMITTERLEDGER_DATA=/data OPENBLAS_NUM_THREADS=1
WORKDIR /opt/emitterledger
COPY requirements.lock .
COPY .wheelhouse /opt/wheels
RUN if find /opt/wheels -name '*.whl' | grep -q .; then pip install --no-index --find-links=/opt/wheels -r requirements.lock; else pip install --no-cache-dir -r requirements.lock; fi
COPY emitterledger ./emitterledger
COPY static ./static
RUN mkdir -p /data
EXPOSE 8080
HEALTHCHECK --interval=6s --timeout=3s --start-period=4s CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=2)"]
CMD ["python","-m","emitterledger.web"]
