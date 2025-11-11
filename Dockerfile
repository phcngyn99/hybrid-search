FROM postgres:18

# Install dependencies to build pgvector
RUN apt-get update && \
    apt-get install -y git build-essential postgresql-server-dev-18 && \
    rm -rf /var/lib/apt/lists/*

# Clone and install pgvector
RUN git clone https://github.com/pgvector/pgvector.git /pgvector && \
    cd /pgvector && \
    make && make install

# Clean up
RUN rm -rf /pgvector
