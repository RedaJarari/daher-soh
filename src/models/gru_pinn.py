"""gru_pinn: gru_delta + physics-informed penalties: d loss / dh >= 0 on random horizons, loss(h=0) = 0.

Variant of the recurrent family (see recurrent.py): only ENCODER, TARGET and MONO differ.
Final submission, trained on all cells:
    python -m src.models.gru_pinn      -> submissions/gru_pinn/
"""
if __package__ == "src.models":
    from src.models import recurrent
else:  # copied into a submission folder: recurrent.py sits next to this file
    import recurrent


class Model(recurrent.Model):
    ENCODER, TARGET, MONO = "gru", "delta", "pinn"


if __name__ == "__main__":
    recurrent.main(Model)
