# specrag in a container. The image holds only the code: the spec data, the search index and
# the embedding model are mounted (see README, "Docker"), and the answer model stays in Ollama
# on the host machine.
FROM python:3.12-slim

# The CPU build of torch is far smaller than the default (CUDA) one, and a container without a
# GPU does not need it.
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

# Run as a normal user, not root. /data holds chunks and the index; /hf-cache holds the
# embedding model that is downloaded once.
RUN useradd --create-home specrag && mkdir /data /hf-cache && chown specrag /data /hf-cache
USER specrag
ENV HF_HOME=/hf-cache
VOLUME ["/data", "/hf-cache"]

EXPOSE 8000
ENTRYPOINT ["specrag"]
# Listening on 0.0.0.0 inside the container is needed for `docker run -p`; the port is only
# reachable from outside if you publish it.
CMD ["serve", "38.300", "--version", "j50", "--host", "0.0.0.0", "--data-dir", "/data", "--ollama-url", "http://host.docker.internal:11434"]
