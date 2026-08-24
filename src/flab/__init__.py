"""flab — a lab that takes apart the claim that federated learning is private.

Federated learning keeps raw data on the client and shares only gradients, and this
is routinely sold as "private by design". Two things are true that this lab makes
concrete:

  1. A gradient LEAKS its data. For the models people actually start with, a client's
     update can be inverted to reconstruct the very example it was computed on.
  2. The two headline threats need two DIFFERENT defenses, and each defense is blind
     to the other threat. Robust aggregation (median/trimmed-mean/Krum) neutralises a
     poisoning client but does NOTHING for gradient leakage. Differential privacy
     (clip + noise) suppresses leakage but does NOTHING for a poisoning client until
     the noise is large enough to also wreck the model.

The centrepiece is a threat-by-defense matrix that shows the diagonal blind spots:
picking the defense for one threat leaves you fully exposed to the other.
"""
__version__ = "1.0.0"
