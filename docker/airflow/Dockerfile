# The Spark image of the cluster (docker/Dockerfile.spark), for its Java
FROM apache/spark:4.0.2-python3@sha256:87e5d6062e955a045b68376bbf97487d5057ecd8f4f896fb0590339981645de3 AS spark

# -python3.12: the tag without it is on 3.13, and the driver must match the Spark workers
FROM apache/airflow:3.4.1-python3.12@sha256:b988b8debfe3aa993395fb5d276547e50c0e4dd38f53ecac457cb38586b8e3e7

# Host docker socket GID - override if your system differs (check: stat -c '%g' /var/run/docker.sock)
ARG DOCKER_GID=970

USER root

# Docker CE CLI + buildx + compose from Docker's official repo.
# The docker.io Debian package ships a legacy builder that fails on
# permission-restricted files in the build context.
RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y ca-certificates curl && \
    install -m 0755 -d /etc/apt/keyrings && \
    curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc && \
    chmod a+r /etc/apt/keyrings/docker.asc && \
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
      https://download.docker.com/linux/debian $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
      > /etc/apt/sources.list.d/docker.list && \
    apt-get update && \
    apt-get install -y rclone docker-ce-cli docker-buildx-plugin docker-compose-plugin && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# The driver runs on the same Java 17 as the cluster; Debian 13 has no openjdk-17
COPY --from=spark /opt/java/openjdk /opt/java/openjdk
ENV JAVA_HOME=/opt/java/openjdk

RUN mkdir -p /tmp/.ivy2/cache /tmp/.ivy2/jars && chown -R airflow:root /tmp/.ivy2

# Match the host's docker socket GID so airflow can use the mounted socket
RUN groupadd -g ${DOCKER_GID} hostdocker 2>/dev/null || true && \
    usermod -aG ${DOCKER_GID} airflow

USER airflow
COPY requirements.txt .
RUN pip install --no-cache-dir --no-deps --require-hashes -r requirements.txt && pip check
