import hnswlib
import numpy as np

# ---- config ----
DIM = 512        # embedding size
NUM_VECTORS = 10 # example size

# ---- create index ----
index = hnswlib.Index(space="cosine", dim=DIM)
index.init_index(max_elements=NUM_VECTORS, ef_construction=100, M=16)
index.set_ef(10)

# ---- dummy embeddings (pretend these came from InsightFace) ----
embeddings = np.random.rand(NUM_VECTORS, DIM).astype("float32")
ids = np.arange(NUM_VECTORS)

# ---- add to index ----
index.add_items(embeddings, ids)

# ---- query ----
query = embeddings[0].reshape(1, -1)  # search using first vector

labels, distances = index.knn_query(query, k=3)

print("Matched IDs:", labels[0])
print("Distances:", distances[0])
print("Similarities:", 1 - distances[0])
