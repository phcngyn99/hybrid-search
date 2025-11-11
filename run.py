from sentence_transformers import SentenceTransformer
from faker import Faker
import psycopg2
import random
import argparse
import json
import time
import ast 
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

model = SentenceTransformer("all-MiniLM-L6-v2")
fake = Faker()

conn = psycopg2.connect(
    dbname="vectordb",
    user="postgres",
    password="postgres",
    host="localhost",
    port=55432,
)
cur = conn.cursor()

categories = ["car", "bike", "food", "tech", "animal", "tool", "clothing"]


def visualize_embeddings(sample_size=1000):
    """Fetch random sample of embeddings and visualize clusters by category."""
    print(f"\nFetching up to {sample_size} random records for visualization...")
    cur.execute(
        f"SELECT name, category, embedding FROM items ORDER BY random() LIMIT {sample_size};"
    )
    rows = cur.fetchall()

    if not rows:
        print("No records found in database.")
        return


    names, categories, embeddings_raw = zip(*rows)
    embeddings = [ast.literal_eval(e) if isinstance(e, str) else e for e in embeddings_raw]
    df = pd.DataFrame(embeddings)


    print("Reducing dimensions (PCA → t-SNE)...")
    pca = PCA(n_components=min(50, df.shape[1])).fit_transform(df)
    tsne = TSNE(
        n_components=2, perplexity=25, random_state=42, init="pca"
    ).fit_transform(pca)

    # Plot clusters
    plt.figure(figsize=(10, 8))
    unique_cats = sorted(set(categories))
    for cat in unique_cats:
        idx = [i for i, c in enumerate(categories) if c == cat]
        plt.scatter(tsne[idx, 0], tsne[idx, 1], label=cat, alpha=0.6, s=30)

    plt.title("t-SNE Visualization of Embeddings by Category")
    plt.legend()
    plt.tight_layout()
    plt.savefig("embeddings_tsne.png", dpi=300)
    print("Saved visualization as embeddings_tsne.png")


def generate_items(n=100):
    """Generate random fake items with categories."""
    items = []
    for _ in range(n):
        category = random.choice(categories)
        if category == "car":
            name = (
                fake.color_name()
                + " "
                + random.choice(["Car", "Truck", "Van", "Convertible"])
            )
        elif category == "bike":
            name = random.choice(["Mountain Bike", "Road Bike", "Electric Scooter"])
        elif category == "food":
            name = random.choice(["Pizza", "Burger", "Pasta", "Taco", "Sushi", "Salad"])
        elif category == "tech":
            name = random.choice(
                ["Laptop", "Smartphone", "Tablet", "Headphones", "Camera"]
            )
        elif category == "animal":
            name = random.choice(["Cat", "Dog", "Hamster", "Rabbit", "Parrot", "Horse"])
        elif category == "tool":
            name = random.choice(["Hammer", "Wrench", "Screwdriver", "Drill", "Saw"])
        elif category == "clothing":
            name = (
                fake.color_name()
                + " "
                + random.choice(["Jacket", "T-shirt", "Shoes", "Hat"])
            )
        items.append((name, category))
    return items


def insert(items):
    """Insert generated items into the database with embeddings."""
    for name, category in items:
        emb = model.encode(name).tolist()
        vector_str = "[" + ",".join(map(str, emb)) + "]"
        cur.execute(
            "INSERT INTO items (name, category, embedding) VALUES (%s, %s, %s::vector)",
            (name, category, vector_str),
        )
        print(f"Inserted item: {name} [{category}]")
    conn.commit()


def search(query_text, category_filter=None, limit=3):
    """Search using vector similarity and measure elapsed time."""
    start_time = time.perf_counter()

    query_emb = model.encode(query_text).tolist()
    vector_str = "[" + ",".join(map(str, query_emb)) + "]"

    if category_filter:
        cur.execute(
            """
            SELECT name, category
            FROM items
            WHERE category = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (category_filter, vector_str, limit),
        )
    else:
        cur.execute(
            """
            SELECT name, category
            FROM items
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (vector_str, limit),
        )

    results = cur.fetchall()
    end_time = time.perf_counter()  # ⏱️ stop timer
    elapsed = end_time - start_time

    if not results:
        print("No matching results found.")
        return

    print(f"\nSearch completed in {elapsed:.4f} seconds:")
    for r in results:
        print(f"→ {r[0]} [{r[1]}]")


def run_demo():
    """Insert small dataset and run demo searches with timing."""
    num_item = 100
    items = generate_items(num_item)
    insert(items)
    print(f"\nInserted {num_item} random items into the database for demo.\n")

    print('Demo search for "fast red vehicle" in category "car":')
    search("fast red vehicle", category_filter="car")
    print('\nDemo search for "healthy lunch meal" in category "food":')
    search("healthy lunch meal", category_filter="food")
    print('\nDemo search for "cute pet" in category "animal":')
    search("cute pet", category_filter="animal")
    print('\nDemo search for "powerful computing device" in category "tech":')
    search("powerful computing device", category_filter="tech")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Demo hybrid search items in the vector database."
    )
    parser.add_argument("--query", type=str, help="The search query text.")
    parser.add_argument(
        "--category", type=str, default=None, help="Optional category filter."
    )
    parser.add_argument(
        "--insert",
        type=int,
        default=0,
        help="Number of random items to insert before searching.",
    )
    parser.add_argument("--demo", action="store_true", help="Run demo searches.")
    parser.add_argument(
        "--viz", action="store_true", help="Visualize embeddings in 2D space."
    )

    args = parser.parse_args()

    try:
        if args.demo:
            run_demo()

        elif args.insert > 0:
            num_item = args.insert
            items = generate_items(num_item)
            insert(items)
            print(f"\nInserted {num_item} random items into the database.")

        elif args.query:
            print(f'\nSearch results for query: "{args.query}"')
            search(args.query, category_filter=args.category)
        elif args.viz:
            visualize_embeddings()
        else:
            parser.print_help()

    finally:
        cur.close()
        conn.close()
