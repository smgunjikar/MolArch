# Methodology summary

This release packages the NMA V6.6C embedded-mode rendering outputs and their corresponding per-complex JSON reports. The visualization is derived from docked ligand/protein coordinate inputs and the project's computational network construction and surface-rendering pipeline.

The release manifest records per-complex node/edge counts and available surface statistics directly from the rendering reports. The figure files are outputs of a visualization workflow; this package does not independently reproduce ligand docking, protein preparation, protonation, or upstream interaction classification. Those upstream steps must be documented from the project records before claiming end-to-end reproducibility.

The report's `lp`, `pp`, `core`, and `expanded` fields are retained as reported by the software. Consult the corresponding MolArch implementation and project methods documentation for exact algorithmic definitions before using these terms in a manuscript.
