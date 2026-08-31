from submissions.cm_balance_common import BalancedCM
class Submission(BalancedCM):
    def __init__(self, params): super().__init__(params, balance_step=270, balance_qk=False)
