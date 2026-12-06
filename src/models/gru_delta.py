"""gru_delta: GRU encoder, the head predicts the loss since the last check-up: SoH = S_K - loss.

Variant of the recurrent family (see recurrent.py): only ENCODER, TARGET and MONO differ.
Final submission, trained on all cells:
    python -m src.models.gru_delta      -> submissions/gru_delta/
"""
if __package__ == "src.models":
    from src.models import recurrent
else:  # copied into a submission folder: recurrent.py sits next to this file
    import recurrent


class Model(recurrent.Model):
    ENCODER, TARGET, MONO = "gru", "delta", "none"


if __name__ == "__main__":
    recurrent.main(Model)
