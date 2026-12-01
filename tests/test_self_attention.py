
import torch

from app.services.self_attention import scaled_dot_product_attention


def test_attention_weights_sum_to_one():
    embeddings = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    )

    output, weights = scaled_dot_product_attention(
        embeddings, embeddings, embeddings
    )

    assert weights.shape == (3, 3)
    assert output.shape == (3, 2)
    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(3),
        atol=1e-6,
    )


def test_attention_output_is_finite():
    embeddings = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    )

    output, weights = scaled_dot_product_attention(
        embeddings, embeddings, embeddings
    )

    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()
    assert (weights >= 0).all()
