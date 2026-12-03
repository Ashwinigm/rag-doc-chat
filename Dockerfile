FROM python:3.12-slim

WORKDIR /code
# CPU-only torch keeps the image small (the default wheel bundles CUDA, several GB).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
