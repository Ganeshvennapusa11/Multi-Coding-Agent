# Dockerfile for LangGraph Agent Sandbox
# =====================================
# Build with: docker build -t python-sandbox:3.11 .
# Then configure DOCKER_IMAGE=python-sandbox:3.11 in your .env

FROM python:3.11-slim

# Pre-install testing packages
RUN pip install --no-cache-dir pytest pytest-json-report

# Optional: pre-install common libraries for coder agent convenience
RUN pip install --no-cache-dir numpy pandas scipy

WORKDIR /code
