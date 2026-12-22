from __future__ import annotations
from typing import List
import numpy as np
from collections import defaultdict

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import networkx as nx
import community as community_louvain  

from sentence_transformers import SentenceTransformer
from ..models.ollama_client import LlamaOllamaClient
from .. import prompts

def graph_guided_kmeans_grouped_rules_louvain(
    rules: List[str],
    encoder: SentenceTransformer,
    top_k: int = 2,
    kmeans_n_init: int = 10,
    random_state: int = 42,
    subcluster_ratio: float = 0.1,
):
    """HAMG clustering: Louvain communities + within-community KMeans."""
    embeddings = encoder.encode(rules, convert_to_tensor=True, show_progress_bar=True)
    embeddings_np = embeddings.cpu().numpy()

    sim_matrix = cosine_similarity(embeddings_np)
    G = nx.Graph()
    G.add_nodes_from(range(len(embeddings_np)))
    for i in range(len(embeddings_np)):
        top_indices = np.argsort(sim_matrix[i])[::-1][1 : top_k + 1]
        for j in top_indices:
            G.add_edge(i, j, weight=sim_matrix[i][j])

    partition = community_louvain.best_partition(G, weight="weight")
    init_labels = np.array([partition[i] for i in range(len(embeddings_np))])

    final_labels = np.zeros(len(embeddings_np), dtype=int)
    cluster_id = 0
    for community_id in sorted(set(init_labels)):
        indices = np.where(init_labels == community_id)[0]
        sub_embeddings = embeddings_np[indices]

        if subcluster_ratio is not None and len(indices) > 1:
            K_m = max(1, int(len(indices) * subcluster_ratio))
        else:
            K_m = 1

        if K_m > 1:
            kmeans = KMeans(
                n_clusters=K_m,
                init="k-means++",
                n_init=kmeans_n_init,
                random_state=random_state,
            )
            kmeans.fit(sub_embeddings)
            for idx, sub_label in zip(indices, kmeans.labels_):
                final_labels[idx] = cluster_id + sub_label
            cluster_id += K_m
        else:
            final_labels[indices] = cluster_id
            cluster_id += 1

    cluster_dict = defaultdict(list)
    for idx, label in enumerate(final_labels):
        cluster_dict[label].append(rules[idx])

    clustered_rules = list(cluster_dict.values())
    return clustered_rules

def induce_meta_rules(
    clustered_rules: List[List[str]],
    client: LlamaOllamaClient,
    temperature: float = 0.1,
):
    meta_rules = []
    for rules in clustered_rules:
        rules_text = "\n".join(rules)
        tmp = prompts.META_RULE_SYNTHESIS_USER_TEMPLATE.format(rules=rules_text)
        resp = client.chat(tmp, system_prompt=prompts.META_RULE_SYNTHESIS_SYSTEM, temperature=temperature, stream=False)
        meta_rules.append(resp.message.content)
    return meta_rules
