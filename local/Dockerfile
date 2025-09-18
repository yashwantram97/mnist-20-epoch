# Use a standard Python base image
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Copy the requirements file
COPY requirements.txt .

# Upgrade pip and install dependencies without using pip's cache
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy your application code
COPY main.py .
COPY ../mnist_model.pt ./mnist_model.pt

# Expose the port that the app runs on
EXPOSE 8000

# Set the command to run your app with uvicorn
CMD ["python", "main.py"]