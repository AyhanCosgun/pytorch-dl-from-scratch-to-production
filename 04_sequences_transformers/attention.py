import torch
import torch.nn as nn
import importlib.util
from pathlib import Path

_tokenizer_spec = importlib.util.spec_from_file_location(
    "dl_tokenizer", Path(__file__).with_name("tokenize.py")
)
_tokenizer = importlib.util.module_from_spec(_tokenizer_spec)
_tokenizer_spec.loader.exec_module(_tokenizer)
build_vocabulary = _tokenizer.build_vocabulary
encode = _tokenizer.encode


def scaled_dot_product_self_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:

    """
    Computes scaled dot-product self-attention

    Args:
        Q: query \"Which info do I need?\", shape (B, L_q, d_q).
        K: key \"What can match the query?\", shape (B, L_k, d_k).
        V: value \"What info to take?\", shape (B, L_v, d_v).

    Returns:
        A tuple of (output, attention_weights):
        output: shape (B, L_q, d_v) - new representation of the input sequence
        attention_weights: shape (B, L_q, L_k) - shows the importance per token

    """

    d_q = Q.size(-1)
    d_k = K.size(-1)

    if d_q != d_k:
        raise ValueError(f"Query and Key must have the same dimension, but got\
                         d_q={d_q} and d_k={d_k}")

    L_k = K.size(-2)
    L_v = V.size(-2)

    if L_k != L_v:
        raise ValueError(f"Key and Value must have the same sequence length,\
                         but got L_k={L_k} and L_v={L_v}")

    d = d_k

    scores = torch.matmul(Q, K.transpose(-2, -1))
    # print(f"Scores: {scores}")

    scaled_scores = scores / torch.sqrt(torch.tensor(d, dtype=torch.float32))
    # print(f"Scaled scores: {scaled_scores}")

    attention_weights = torch.softmax(scaled_scores, dim=-1)
    # print(f"Attention weights: {attention_weights}")

    output = torch.matmul(attention_weights, V)

    return output, attention_weights


class SelfAttention(nn.Module):
    """
    Implements a self-attention mechanism.
    """
    def __init__(self, d_model, d_k, d_v):
        """
        Initializes the SelfAttention module.
        Args:
            d_model: dimension of the input features
            d_k: dimension of the query and key vectors
            d_v: dimension of the value vectors
        """

        super().__init__()

        self.query_projection = nn.Linear(d_model, d_k)
        self.key_projection = nn.Linear(d_model, d_k)
        self.value_projection = nn.Linear(d_model, d_v)

    def forward(self, X):
        """
        Defines the forward pass of the SelfAttention module.
        """

        Q = self.query_projection(X)
        K = self.key_projection(X)
        V = self.value_projection(X)

        output, attention_weights = scaled_dot_product_self_attention(Q, K, V)

        return output, attention_weights


def create_token_representation(
        sentence: str, embedding_dim: int) -> torch.Tensor:

    """
    Creates a representation of the given sentence using an embedding layer.
    """
    corpus = [
            "the cat sat on the mat",
            "the dog sat on the log",
            ]

    vocabulary = build_vocabulary(corpus)
    vocab_size = len(vocabulary)

    encoded = encode(vocabulary, sentence)
    # print(f"Encoded sentence: {encoded}")

    embedding = nn.Embedding(
        num_embeddings=vocab_size,
        embedding_dim=embedding_dim
    )

    embedded = embedding(torch.tensor(encoded))
    # print(f"Embedded input sentence: {embedded}")

    return embedded


def main():
    """
    Using a toy sequence of length 3 with dimension 4,
    prints the shape of the attention weights,
    verifies that each row sums to 1
    and prints the output shape.
    """

    torch.manual_seed(42)

    # torch.set_printoptions(precision=2, sci_mode=False)

    embedding_dim = 4

    sentence = "the cat sat"

    X = create_token_representation(sentence, embedding_dim)

    self_attention = SelfAttention(
        d_model=embedding_dim, d_k=embedding_dim, d_v=embedding_dim)
    output, attention_weights = self_attention(X)

    print(f"Attention weights shape: {attention_weights.shape}")

    # Verify that each row sums to 1
    row_sums = attention_weights.sum(dim=-1)
    print(f"Row sums: {row_sums}")

    print(f"Output shape: {output.shape}")
    # print(f"Output:\n{output}")


if __name__ == "__main__":
    main()
