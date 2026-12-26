"""Exploratory class correction on detector boxes. Never uses GT or changes a box."""
CLASSES = ('capacitor', 'resistor', 'inductor', 'diode', 'transistor', 'ic')
RARE = frozenset(CLASSES[2:5])


def revise(detected, base, expanded):
    if not all(k in CLASSES for k in (detected, base, expanded)):
        raise ValueError("Unknown label")
    return base if base == expanded and base in RARE else detected
