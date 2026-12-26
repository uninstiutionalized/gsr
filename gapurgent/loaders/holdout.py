"""Fixed GSR test assets. Match across D14 dataset mount points."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

LIST = Path(__file__).resolve().parents[1] / "splits/test_assets_v1.tsv"


@lru_cache(maxsize=1)
def reserved():
    with LIST.open() as f:
        if next(f).rstrip() != "kind\tsource\trelative_path":
            raise ValueError(f"Invalid header in {LIST}")
        rows = [tuple(line.rstrip("\n").split("\t")) for line in f]
    counts = Counter(kind for kind, source, path in rows)
    if counts != {"noise": 1000, "rir": 100} or len({p for _, _, p in rows}) != 1100:
        raise ValueError(f"Incomplete or duplicate test assets in {LIST}")
    return frozenset(rows)


@lru_cache(maxsize=1)
def _index():
    lookup = defaultdict(list)
    for kind, source, relative in reserved():
        lookup[kind, source, relative.rsplit("/", 1)[-1]].append("/" + relative)
    return dict(lookup)


def is_reserved(kind, source, path):
    # Check the full suffix: SLR26 repeats filenames across room sizes.
    path = "/" + str(path)
    suffixes = _index().get((kind, source, path.rsplit("/", 1)[-1]), ())
    return any(path.endswith(suffix) for suffix in suffixes)
