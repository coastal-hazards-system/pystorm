"""run_report - one console format for what a batch run did and did not do.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Report processed and skipped inputs together at the end of a partial run.
"""

from typing import Dict, Iterable, List, Sequence, Tuple

_RULE = "-" * 74


def report_outcome(tag: str,
                   requested: Sequence[str],
                   processed: Iterable[str],
                   skipped: Sequence[Tuple[str, str]],
                   kept: Sequence[str] = ()) -> None:
    """Print what ran, what did not, and why not.

    Parameters
    ----------
    tag : str
        Module prefix for the console lines, for example "DWL".
    requested : sequence of str
        Every unit asked for, in request order. A unit is whatever the module
        loops over: a station, a station and datum, a target and datum.
    processed : iterable of str
        The units that produced output on this run.
    skipped : sequence of (unit, reason)
        The units that did not, each with the reason stated in the module's own
        terms. The reason is what makes this summary worth printing, so a
        module that cannot say why should say that rather than pass an empty
        string.
    kept : sequence of str, optional
        Units whose existing, up-to-date output was kept. Reported separately
        from processed so a run that did no work does not read as a run that
        produced nothing.

    Nothing is printed when every requested unit was processed or kept: a
    summary that always appears is one that stops being read.
    """
    processed = list(processed)
    kept = list(kept)
    if not skipped:
        return

    done = len(processed) + len(kept)
    print()
    print(_RULE)
    print(f"[{tag}] {done} of {len(requested)} requested unit(s) produced "
          f"output; {len(skipped)} did not")
    print(_RULE)
    for unit in requested:
        if unit in processed:
            print(f"  processed      {unit}")
        elif unit in kept:
            print(f"  kept current   {unit}")
    for unit, reason in skipped:
        print(f"  NOT processed  {unit}")
        for line in _wrap(str(reason or "no reason recorded")):
            print(f"                 {line}")
    print(_RULE)


def _wrap(text: str, width: int = 56) -> List[str]:
    """Fold a reason onto indented lines. ASCII output, no dependencies."""
    words, out, line = str(text).split(), [], ""
    for w in words:
        if line and len(line) + 1 + len(w) > width:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return out or [""]
