# Use a slim Python base image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Set work directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
# Using CPU-only pytorch for smaller image size
COPY idc/requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy only necessary files
COPY idc/ ./idc/

# Create a non-root user and switch to it
RUN useradd -m isdc_user && chown -R isdc_user:isdc_user /app
USER isdc_user

# Expose port (standard for Hugging Face Spaces)
EXPOSE 7860

# Run the dashboard
CMD ["streamlit", "run", "idc/app/dashboard.py", "--server.port=7860", "--server.address=0.0.0.0"]