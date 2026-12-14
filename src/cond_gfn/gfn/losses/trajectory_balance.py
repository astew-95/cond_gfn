"""Original squared log-space trajectory-balance residual."""


def trajectory_balance(trajectory, terminal_log_reward):
    residual = (trajectory.log_normalizer + trajectory.forward_log_prob - trajectory.backward_log_prob - terminal_log_reward)
    return residual.square().mean()
