"""Inference of the learned vessel annotators (annotators.py, annotate.py): the vessel tracker (tracknet, tracker,
trackgraph), the dense junction / crossing heat-map network (dense) and the diameter head (diameter), with the device
and weight loading they share (runtime). Ported for inference only; the weights are in models/ (models/README.md).
Everything here imports torch: nothing outside annotate.py imports this package."""
