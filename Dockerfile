FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY doctypekit ./doctypekit
# Choose the extras your profile needs, e.g. --build-arg EXTRAS=api,pdf,aws
ARG EXTRAS=api,pdf
RUN pip install --no-cache-dir ".[${EXTRAS}]"
COPY doctypekit.toml ./
COPY doctypes ./doctypes
RUN useradd --create-home dtk && mkdir -p /app/.doctypekit /app/inbox \
    && chown dtk /app/.doctypekit /app/inbox
USER dtk
EXPOSE 8000
# API by default. It refuses to start on 0.0.0.0 unless DTK_API_TOKEN is set.
# Run the worker with: docker run <image> dtk worker
CMD ["dtk", "serve", "--host", "0.0.0.0"]
