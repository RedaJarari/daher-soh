"""gru_abs: GRU encoder, the head predicts the SoH itself (S_K is only an input).

Variant of the recurrent family (see recurrent.py): only ENCODER, TARGET and MONO differ.
Final submission, trained on all cells:
    python -m src.models.gru_abs      -> submissions/gru_abs/
"""
if __package__ == "src.models":
    from src.models import recurrent
else:  # copied into a submission folder: recurrent.py sits next to this file
    import recurrent


class Model(recurrent.Model):
    ENCODER, TARGET, MONO = "gru", "abs", "none"


if __name__ == "__main__":
    recurrent.main(Model)
