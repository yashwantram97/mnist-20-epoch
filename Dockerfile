# Use a public AWS base image for Python
FROM public.ecr.aws/lambda/python:3.12

# Copy the requirements file
COPY requirements.txt .

# Upgrade pip and install dependencies without using pip's cache
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy your application code
COPY main.py .
COPY saved_models/mnist_model.pt .

# Set the command to run your app.
CMD [ "main.handler" ]