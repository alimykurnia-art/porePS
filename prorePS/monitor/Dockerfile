FROM python:3.10-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    redis

COPY monitor.py /app/

CMD ["python", "monitor.py"]
