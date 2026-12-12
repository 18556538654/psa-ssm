FROM python:3.11.14-slim
WORKDIR study
COPY requirements.txt pyproject.toml ./
COPY code ./code
COPY design ./design
RUN pip install --no-cache-dir .
CMD ["python", "-m", "surveillance", "--help"]
