import insightface
from insightface.app import FaceAnalysis
import cv2, os, hnswlib, time
import matplotlib.pyplot as plt
import numpy as np


def log_time(label, start):
    elapsed = time.perf_counter() - start
    print(f"[TIME] {label}: {elapsed:.4f} seconds")

t0 = time.perf_counter()
app = FaceAnalysis(providers=['CUDAExecutionProvider'])
app.prepare(ctx_id=0)
log_time("FaceAnalysis model load", t0)

DIM = 512

def get_embedding(img_path):
    img = cv2.imread(img_path)

    if img is None: 
        return None
    face = app.get(img)

    if len(face) == 0:
        return None
    log_time(f"Embedding extracted ({os.path.basename(img_path)})", t0)
    return face[0].embedding


# def cos_similarity(a, b):
#     return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def show_reference_and_results(ref_path, results):
    plt.figure(figsize=(15, 8))

    # Reference
    ref = cv2.imread(ref_path)
    ref = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
    plt.subplot(2, 4, 1)
    plt.imshow(ref)
    plt.title("REFERENCE")
    plt.axis("off")

    # Matches
    for i, (path, score) in enumerate(results[:7]):
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.subplot(2, 4, i + 2)
        plt.imshow(img)

        if score == 1.0:
            plt.title("Refernce Spotted")

        else:
            plt.title(f"{score:.4f}")

        plt.axis("off")
    plt.tight_layout()
    plt.show()


def hnsw_index(data_dir: str):
    embeddings = []
    paths = []

    for file in os.listdir(data_dir):
        img_path = os.path.join(data_dir, file)
        emb = get_embedding(img_path)

        if emb is None:
            continue

        embeddings.append(emb)
        paths.append(img_path)

    embeddings = np.array(embeddings).astype("float32")

    index = hnswlib.Index(space="cosine", dim=DIM)
    index.init_index(max_elements=len(embeddings), ef_construction=100, M=16)
    index.add_items(embeddings, np.arange(len(embeddings)))
    index.set_ef(20)
    log_time("HNSW index build", t0)
    return index, paths


def hnsw_search(ind, image_path, ref_embedding, top_k: int, threshold: float):
    ref_embedding = ref_embedding.reshape(1, -1)

    labels, distance = ind.knn_query(ref_embedding, top_k)

    res = []

    for idx, dist in zip(labels[0], distance[0]):
        similarity = 1 - dist
        if similarity >= threshold:
            res.append((image_path[idx] ,similarity))
    log_time("HNSW search", t0)
    return res

ref_path = 'ref_img.jpg'
ref_embedding = get_embedding(ref_path)
log_time("Reference embedding", t0)


if ref_embedding is None:
    print("No faces were detected!")
    exit()


data_dir = 'data'

pipeline_start = time.perf_counter()

ind, image_path = hnsw_index(data_dir)

top_matches = hnsw_search(
    ind,
    image_path,
    ref_embedding,
    top_k=9,
    threshold=0.40
)

print("<-------Starting------->")

show_reference_and_results(ref_path, top_matches)

log_time("TOTAL PIPELINE", pipeline_start)

