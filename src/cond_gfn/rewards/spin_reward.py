"""The original periodic Ising log reward."""

def log_reward(spins, fields, couplings, model_type="ising"):
    """
    Spin Reward function

    Ising: 
        NxN Ising grid with periodic boundaries in both directions.
    
    Spin Ring:
        Return [batch]: sum(fields * spins) + coupling * ring interactions.
    
    """
    if model_type=="ising":
        try:
            grid = spins.reshape(spins.shape[0], int(spins.shape[-1] ** 0.5), int(spins.shape[-1] ** 0.5))
        except:
            raise SyntaxError(f"Unable to reshape ising spins of shape {spins.shape} into an NxN grid")
        neighbor_products = grid * ( grid.roll(-1, dims=-1) + grid.roll(-1, dims=-2)) # counts neighbors across rolling edges 
        field_reward = (fields * spins).sum(-1)
        interaction_reward = couplings * neighbor_products.sum(dim=(-2, -1))
        return field_reward + interaction_reward
    else:
        return ((fields * spins).sum(-1)
                + couplings * (spins * spins.roll(-1, -1)).sum(-1))
