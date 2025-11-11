\connect vectordb;

CREATE TABLE items (
    id SERIAL PRIMARY KEY,
    name TEXT,
    category TEXT,
    embedding VECTOR(384)
);

CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops);

