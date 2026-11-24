"""Matched reconstruction-only control using the current DOCL backbone and R49."""
from model.training import PARAMETERS as DOCL_PARAMETERS, train

PARAMETERS = dict(DOCL_PARAMETERS, order_weight=0.0, margin_coefficient=0.0)


def train_ddae(*args):
    return train(*args, **PARAMETERS)
