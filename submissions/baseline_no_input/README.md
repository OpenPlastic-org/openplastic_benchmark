# Baseline: no input

Returns the same three temperatures for every sample: the grid points that cover the
most labels in the current training fold, selected greedily.

Greedy selection is the only subtlety. The three *individually* most common grid points
tend to be neighbours, and with a 5 °C tolerance on a 10 °C grid they largely cover the
same labels. Choosing each recommendation by how many *still-uncovered* labels it adds
produces three spread-out suggestions, which is the point of being allowed three
experiments.

This is the floor for the leaderboard. A model that cannot beat it has learned nothing
from the enzyme, the polymer or the assay conditions.
