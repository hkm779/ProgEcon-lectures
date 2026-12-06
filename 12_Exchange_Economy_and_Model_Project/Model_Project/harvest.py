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
        income = p * self.grain_B + self.cloth_B
        grain = self.share_B * income / p
        cloth = (1 - self.share_B) * income
        return grain, cloth

    def excess_demand(self, p):
        """Return grain and cloth excess demands (demand minus supply)."""
        grain_A, cloth_A = self.demand_A(p)
        grain_B, cloth_B = self.demand_B(p)
        grain_supply = self.grain_A + self.grain_B
        cloth_supply = self.cloth_A + self.cloth_B
        return (grain_A + grain_B - grain_supply,
                cloth_A + cloth_B - cloth_supply)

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
        return grain**self.share_A * cloth**(1 - self.share_A)

    def utility_B(self, grain, cloth):
        """Return household B's utility from a bundle of grain and cloth."""
        return grain**self.share_B * cloth**(1 - self.share_B)
