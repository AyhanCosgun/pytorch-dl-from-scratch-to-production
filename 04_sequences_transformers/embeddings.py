import torch
import torch.nn as nn
import torch.nn.functional as F


def get_cosine_similarity(embedding,
                          token_id_1, token_id_2):
    """
    Returns the cosine similarity between the embeddings
    w.r.t. the given embedding
    of the given two token ids."""

    vector1 = embedding.weight[token_id_1]
    vector2 = embedding.weight[token_id_2]

    similarity = F.cosine_similarity(vector1, vector2, dim=0)
    return similarity.item()


def main():
    """Embed a sequence of token ids into vectors of a chosen dimension,
    prints the shape of the result and the cosine similarity
    between the embeddings of any two token ids"""

    torch.manual_seed(42)

    vocab_size = 9
    embedding_dim = 16

    embedding = nn.Embedding(
        num_embeddings=vocab_size,
        embedding_dim=embedding_dim
    )

    token_ids = torch.tensor([8, 2, 7, 6, 8, 5])

    embedded = embedding(token_ids)

    print(f"Embedded sequence shape: {embedded.shape}")

    # torch.set_printoptions(precision=1, sci_mode=False)
    # print(f"embedded: {embedded}")

    similarity = get_cosine_similarity(embedding, 2, 3)

    print(f"Cosine similarity between token 2 and token 3: {similarity:.4f}")


if __name__ == "__main__":
    main()
