# The AgentCore Runtime entrypoint on port 8080. Data is mounted at /app/data; AWS credentials come from
# the environment or, on AgentCore, from the runtime's role.
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY fraud_agent ./fraud_agent
COPY guidelines ./guidelines
RUN pip install --no-cache-dir -e .
ENV DATA_DIR=/app/data
USER 1000
EXPOSE 8080
CMD ["python", "-m", "fraud_agent.app"]
