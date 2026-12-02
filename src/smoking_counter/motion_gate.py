"""Software motion gate.

Decides whether a frame contains enough motion to justify running landmark
inference. Planned approaches: frame differencing and MOG2 background
subtraction. Static scenes are skipped to save CPU.

Not implemented yet. See milestone "M2 – Detection Pipeline".
"""
