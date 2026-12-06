"""xlstm_pinn: gru_pinn with the xLSTM encoder of xlstm_blocks.py (completes the encoder x constraint table).

Variant of the recurrent family (see recurrent.py): only ENCODER, TARGET and MONO differ.
Final submission, trained on all cells:
    python -m src.models.xlstm_pinn      -> submissions/xlstm_pinn/
"""
if __package__ == "src.models":
    from src.models import recurrent
else:  # copied into a submission folder: recurrent.py sits next to this file
    import recurrent


class Model(recurrent.Model):
    ENCODER, TARGET, MONO = "xlstm", "delta", "pinn"


if __name__ == "__main__":
    recurrent.main(Model)
