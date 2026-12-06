"""gru_mono: GRU encoder, loss = sum_k softplus(a_k) * phi_k(h): >= 0, non-decreasing, 0 at the check-up, by construction.

Variant of the recurrent family (see recurrent.py): only ENCODER, TARGET and MONO differ.
Final submission, trained on all cells:
    python -m src.models.gru_mono      -> submissions/gru_mono/
"""
if __package__ == "src.models":
    from src.models import recurrent
else:  # copied into a submission folder: recurrent.py sits next to this file
    import recurrent


class Model(recurrent.Model):
    ENCODER, TARGET, MONO = "gru", "delta", "mono"


if __name__ == "__main__":
    recurrent.main(Model)
