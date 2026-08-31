from submissions.cm_balance_common import BalancedCM


class Submission(BalancedCM):
    def __init__(self, params):
        super().__init__(params, balance_step=300, qk_tail=2.0, qk_tail_start=275)
