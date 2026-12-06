"""gru_clip: gru_delta's training; at prediction the loss is made >= 0 and non-decreasing in target EFC.

Variant of the recurrent family (see recurrent.py): only ENCODER, TARGET and MONO differ.
Final submission, trained on all cells:
    python -m src.models.gru_clip      -> submissions/gru_clip/
"""
if __package__ == "src.models":
    from src.models import recurrent
else:  # copied into a submission folder: recurrent.py sits next to this file
    import recurrent


class Model(recurrent.Model):
    ENCODER, TARGET, MONO = "gru", "delta", "clip"


if __name__ == "__main__":
    recurrent.main(Model)
