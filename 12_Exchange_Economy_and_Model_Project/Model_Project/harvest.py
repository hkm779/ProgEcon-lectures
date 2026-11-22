"""Two farm households trading grain for cloth, following Lecture 12."""

from scipy import optimize


class HarvestEconomy:
    """An exchange economy with a separate grain endowment for each household."""

    def __init__(self, grain_A, grain_B):
        self.grain_A = grain_A
        self.grain_B = grain_B
        self.cloth_A = 0.30
        self.cloth_B = 0.70
        self.share_A = 1/3
        self.share_B = 2/3

    def demand_A(self, p):
        """Return household A's grain and cloth demands at grain price p."""
        income = p * self.grain_A + self.cloth_A
        return self.share_A * income / p, (1 - self.share_A) * income

    def demand_B(self, p):
        """Return household B's grain and cloth demands at grain price p."""
        # Part 2.1: use B's endowment and B's grain expenditure share.
        # Replace the raise line below with your code.
        raise NotImplementedError("Complete demand_B for Part 2.1.")

    def excess_demand(self, p):
        """Return grain and cloth excess demands (demand minus supply)."""
        # Part 2.1: call both demand methods and subtract the available quantities.
        # Replace the raise line below with your code.
        raise NotImplementedError("Complete excess_demand for Part 2.1.")

    def grain_gap(self, p):
        """Return excess demand for grain at price p."""
        return self.excess_demand(p)[0]

    def equilibrium_price(self):
        """Find the grain price at which the grain market clears."""
        result = optimize.root_scalar(self.grain_gap, bracket=[0.01, 10.0], method="brentq")
        if not result.converged:
            raise RuntimeError(result.flag)
        return result.root

    def utility_A(self, grain, cloth):
        """Return household A's utility from a bundle of grain and cloth."""
        # Part 2.4: replace the raise line below with your code.
        raise NotImplementedError("Complete utility_A for Part 2.4.")

    def utility_B(self, grain, cloth):
        """Return household B's utility from a bundle of grain and cloth."""
        # Part 2.4: replace the raise line below with your code.
        raise NotImplementedError("Complete utility_B for Part 2.4.")
