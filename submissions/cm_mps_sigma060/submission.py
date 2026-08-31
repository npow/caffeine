from submissions.cm_tail_ema.submission import Submission as TailCM


class Submission(TailCM):
    def __init__(self, params):
        super().__init__(params, lognorm_sigma=0.60)
