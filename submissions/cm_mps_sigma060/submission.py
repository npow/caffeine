from submissions.cm_tail_ema.submission import Submission as TailCM


class Submission(TailCM):
    def __init__(self, params):
        super().__init__(params, qk_tail=2.0, qk_tail_start=325)
