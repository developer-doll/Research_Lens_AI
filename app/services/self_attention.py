
import math

import torch


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
):
    """
    Calculate scaled dot-product attention.

    Expected shapes:
        query: (sequence_length, head_dimension)
        key:   (sequence_length, head_dimension)
        value: (sequence_length, head_dimension)
    """
    head_dimension = query.shape[-1]

    scores = query @ key.T
    scores = scores / math.sqrt(head_dimension)

    attention_weights = torch.softmax(scores, dim=-1)

    output = attention_weights @ value

    return output, attention_weights


if __name__ == "__main__":
    torch.manual_seed(42)

    # Three tokens, represented by two-dimensional vectors.
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ]
    )

    # Simplified example: Q = K = V = embeddings.
    output, weights = scaled_dot_product_attention(
        query=embeddings,
        key=embeddings,
        value=embeddings,
    )

    print("Input embeddings:")
    print(embeddings)

    print("\nAttention weights:")
    print(weights)

    print("\nContextual outputs:")
    print(output)
