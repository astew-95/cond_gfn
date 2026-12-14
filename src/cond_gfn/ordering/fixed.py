"""Replace this strategy to change site selection without editing the model."""


def assignment_order(num_sites):
    """A fixed sequence gives every partial state one legal predecessor."""
    return tuple(range(num_sites))
