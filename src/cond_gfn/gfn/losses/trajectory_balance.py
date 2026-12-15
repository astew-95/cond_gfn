"""Original squared log-space trajectory-balance residual."""


def trajectory_balance(trajectory, terminal_log_reward, normalize=False):
    residual = (trajectory.log_normalizer + trajectory.forward_log_prob - trajectory.backward_log_prob - terminal_log_reward)
    if normalize:
        num_sites = trajectory.terminal_states.shape[-1]
        loss = (residual / num_sites).square().mean() # normalize by the number of sites, used to compare grid sizes.
    else:
        loss=residual.square().mean() # Average Squared residuals
    return loss
