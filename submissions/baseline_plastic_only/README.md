# Baseline: polymer only

Same greedy coverage as the no-input baseline, but computed over the training labels for
the sample's polymer.

Polymers with fewer than eight training labels fall back to the global order: a greedy
choice over a handful of labels reflects noise, and in v1.0 most polymers are rare (65%
of records are PET).

This is the more honest floor for any model that uses the polymer. In practice it sits
only a little above the no-input baseline, because the label distribution does not vary
much across polymers.
