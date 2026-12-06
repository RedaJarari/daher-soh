"""xlstm_delta: gru_delta with the xLSTM encoder of xlstm_blocks.py.

Variant of the recurrent family (see recurrent.py): only ENCODER, TARGET and MONO differ.
Final submission, trained on all cells:
    python -m src.models.xlstm_delta      -> submissions/xlstm_delta/
"""
if __package__ == "src.models":
    from src.models import recurrent
else:  # copied into a submission folder: recurrent.py sits next to this file
    import recurrent


class Model(recurrent.Model):
    ENCODER, TARGET, MONO = "xlstm", "delta", "none"


if __name__ == "__main__":
    recurrent.main(Model)
