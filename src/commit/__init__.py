"""Direction A: *when to commit* — early decisions on approaching traffic objects.

Each tracked object is observed frame by frame while it approaches the camera. At every
frame a policy decides to commit to a label now or to wait for the next, larger view.
The package is independent of the legacy two-view study in ``src/voi``; it only reuses the
LISA annotation parser from ``voi.lisa``.
"""

__all__ = ["sequences", "cache", "splits", "models", "policies", "evaluate", "run"]
