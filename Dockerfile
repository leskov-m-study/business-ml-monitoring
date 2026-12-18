FROM python:3.12-slim
WORKDIR /app
ENV DO_NOT_TRACK=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY experiment.py monitor.py dashboard.py dashboard.html ./
CMD ["python", "monitor.py", "run"]
