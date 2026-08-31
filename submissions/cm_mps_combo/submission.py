from submissions.cm_tail_ema.submission import Submission as TailCM


class Submission(TailCM):
    def __init__(self, params):
        super().__init__(
            params,
            lr_floor=0.004,
            qk_tail=2.0,
            lam_end=0.001,
            ema_decay=0.90,
        )
