FROM python:3.11-slim

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r idc/requirements.txt

EXPOSE 7860

CMD ["uvicorn", "idc.app.main:app", "--host", "0.0.0.0", "--port", "7860"]