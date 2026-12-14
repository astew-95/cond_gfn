"""Evaluate one saved backbone checkpoint on its original held-out contexts."""
from cond_gfn.run import main


if __name__ == "__main__":
    main("evaluate")
