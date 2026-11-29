"""Shared instruction-count measurements.

IrInstructionCountOz remains the training reward. Its installed definition
divides the raw instruction-count change by max(O0 count - Oz count, 1).
reduction_pct and improvement_vs_oz_pct are separate raw-count comparisons
and are not substitutes for that cumulative reward.
"""


def reduction_pct(initial_count, final_count):
    """Percent reduction from the original raw instruction count."""
    if initial_count is None or final_count is None:
        return None
    if initial_count <= 0:
        return None
    return 100.0 * (initial_count - final_count) / initial_count


def improvement_vs_reference_pct(reference_count, final_count):
    """Percent reduction relative to an O3 or Oz reference count."""
    if reference_count is None or final_count is None:
        return None
    if reference_count <= 0:
        return None
    return 100.0 * (reference_count - final_count) / reference_count


def format_optional(value, digits=6):
    """Format a measurement, leaving missing values blank instead of zero."""
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return value


def comparison_label(final_count, reference_count):
    """Return win, tie, or loss for a lower-is-better instruction count."""
    if final_count is None or reference_count is None:
        return ""
    if final_count < reference_count:
        return "win"
    if final_count == reference_count:
        return "tie"
    return "loss"
