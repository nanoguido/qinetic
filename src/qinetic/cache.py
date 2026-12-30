"""
Results cache: one folder per calculation, named by a hash of what determines its numbers.

    results/cache/<hash>/            the entry: result files (.pkl, .npz, .json, figures, csv) of one calculation
    results/cache/<hash>/key.json    what was hashed (input, label, kind) and where/when it was computed
    results/cache/<hash>/done        written last: an entry without it does not exist

The key is the SHA-256 of the normalized input (the checked TOML as a dict with sorted keys, without the tables that
do not change numbers: [output] folder, [parallel], [scan]), the extra parameters of the calculation (e.g. the
temperature of one part), the package version, the git commit when run from a clone and a fingerprint of the source
files (any change of the code gives new keys: no stale results after an edit).

Writes are atomic and need no locks, so Slurm array tasks may write the same cache concurrently (also on a network
file system): an entry is written into a private temporary folder <root>/.tmp-<hash>-<host>-<pid>-<random>/, the
done marker is written there, and the folder is renamed to <root>/<hash>/ in one step.  If another task finished the
same entry first, the rename fails and the copy is discarded (both contain the same numbers).

Command line:  qkt cache ls            entries (hash, label, size, date)
               qkt cache clear         remove every entry (--older-than DAYS, --entry HASH prefix)
The root is results/cache of the working folder, or the environment variable QKT_CACHE_DIR.
"""
import datetime
import hashlib
import json
import os
import pickle
import shutil
import socket
import uuid

import numpy as np

DONE = "done"
KEY = "key.json"
_FINGERPRINT = {}


def root(path=None):
    """The cache folder: path, else $QKT_CACHE_DIR, else results/cache (relative to the working folder)."""
    return os.path.abspath(path or os.environ.get("QKT_CACHE_DIR") or os.path.join("results", "cache"))


def code_fingerprint():
    """SHA-256 of every .py file of the package (relative path and bytes), computed once per process."""
    if "src" not in _FINGERPRINT:
        base = os.path.dirname(os.path.abspath(__file__))
        h = hashlib.sha256()
        for d, dirs, files in os.walk(base):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for f in sorted(files):
                if f.endswith(".py"):
                    p = os.path.join(d, f)
                    h.update(os.path.relpath(p, base).encode())
                    with open(p, "rb") as fh:
                        h.update(fh.read())
        _FINGERPRINT["src"] = h.hexdigest()
    return _FINGERPRINT["src"]


def _commit():
    if "commit" not in _FINGERPRINT:
        try:
            from .analysis.provenance import _git
            _FINGERPRINT["commit"] = _git("rev-parse", "HEAD")
        except Exception:                                   # noqa: BLE001  (no git, no clone: the fingerprint decides)
            _FINGERPRINT["commit"] = None
    return _FINGERPRINT["commit"]


def _plain(x):
    """JSON form used for hashing: numpy arrays and scalars as lists and numbers, tuples as lists."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, complex):
        return [x.real, x.imag]
    if isinstance(x, float):
        return repr(x)                                       # exact (round-trip) text of the float
    return x


def normalize(cfg):
    """The input without what does not change numbers: [parallel], [scan] and [output] folder."""
    c = {k: v for k, v in cfg.items() if k not in ("parallel", "scan")}
    if "output" in c:
        c["output"] = {k: v for k, v in c["output"].items() if k != "folder"}
    return c


def key_of(cfg=None, **extra):
    """(hash, payload): the SHA-256 of the normalized input, the extra parameters and the code version."""
    from . import __version__
    payload = {"input": _plain(normalize(cfg or {})), "extra": _plain(extra), "version": __version__,
               "commit": _commit(), "code": code_fingerprint()}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest(), payload


def path(h, where=None):
    return os.path.join(root(where), h)


def exists(h, where=None):
    """True when the entry is complete (its done marker is there)."""
    return os.path.isfile(os.path.join(path(h, where), DONE))


class Writer:
    """Context manager that fills a private temporary folder and publishes it as the entry on success:

        with cache.Writer(h, payload) as tmp:
            ...write files into tmp...
        # now cache.exists(h); an exception inside the block leaves no entry (the temporary folder is removed)
    """

    def __init__(self, h, payload=None, where=None, label=None):
        self.h, self.payload, self.label, self.root = h, payload or {}, label, root(where)
        self.tmp = None
        self.published = False

    def __enter__(self):
        os.makedirs(self.root, exist_ok=True)
        self.tmp = os.path.join(self.root, f".tmp-{self.h[:16]}-{socket.gethostname()}-{os.getpid()}-"
                                           f"{uuid.uuid4().hex[:8]}")
        os.makedirs(self.tmp)
        self.t0 = datetime.datetime.now()
        return self.tmp

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            shutil.rmtree(self.tmp, ignore_errors=True)
            return False
        info = dict(self.payload, hash=self.h, label=self.label, host=socket.gethostname(),
                    slurm_job=os.environ.get("SLURM_JOB_ID"), slurm_array_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
                    started=self.t0.isoformat(timespec="seconds"),
                    finished=datetime.datetime.now().isoformat(timespec="seconds"),
                    seconds=(datetime.datetime.now() - self.t0).total_seconds())
        with open(os.path.join(self.tmp, KEY), "w") as f:
            json.dump(info, f, indent=1, default=str)
        with open(os.path.join(self.tmp, DONE), "w") as f:
            f.write(info["finished"] + "\n")
        dst = os.path.join(self.root, self.h)
        try:
            os.rename(self.tmp, dst)                           # atomic: the entry appears complete or not at all
            self.published = True
        except OSError:                                       # another task published the same entry first
            shutil.rmtree(self.tmp, ignore_errors=True)
            if not exists(self.h, self.root):
                raise RuntimeError(f"cache entry {dst} exists without its done marker (not written by this module?)")
        return False


def save(h, obj, payload=None, where=None, label=None, name="result.pkl"):
    """Store a Python object (pickle) as the entry h; returns the entry folder."""
    with Writer(h, payload, where, label) as tmp:
        with open(os.path.join(tmp, name), "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path(h, where)


def load(h, where=None, name="result.pkl"):
    with open(os.path.join(path(h, where), name), "rb") as f:
        return pickle.load(f)


def memo(fn, cfg=None, where=None, label=None, **extra):
    """fn() computed once: the result is stored under the key of (cfg, extra) and loaded on later calls.  For
    scripts (check.py): heavy = cache.memo(lambda: hc.process_matrix(st, T, 0.3), cfg, T=T, N=N)."""
    h, payload = key_of(cfg, **extra)
    if exists(h, where):
        return load(h, where)
    val = fn()
    save(h, val, payload, where, label)
    return val


# ---------------------------------------------------------------- listing and cleaning
def _size(p):
    n = 0
    for d, _, files in os.walk(p):
        for f in files:
            try:
                n += os.path.getsize(os.path.join(d, f))
            except OSError:
                pass
    return n


def entries(where=None):
    """Complete entries: list of dicts (hash, label, kind, size, finished, host, path), oldest first."""
    r = root(where)
    out = []
    if not os.path.isdir(r):
        return out
    for h in os.listdir(r):
        p = os.path.join(r, h)
        if h.startswith(".") or not os.path.isfile(os.path.join(p, DONE)):
            continue
        try:
            with open(os.path.join(p, KEY)) as f:
                info = json.load(f)
        except (OSError, ValueError):
            info = {}
        out.append(dict(hash=h, label=info.get("label"), kind=(info.get("extra") or {}).get("kind"),
                        size=_size(p), finished=info.get("finished"), host=info.get("host"),
                        seconds=info.get("seconds"), path=p))
    return sorted(out, key=lambda e: e["finished"] or "")


def clear(where=None, older_than_days=None, prefix=None):
    """Remove entries (all, those finished more than older_than_days ago, or those whose hash starts with prefix) and
    temporary folders of writers that died; returns the number of entries removed."""
    r = root(where)
    n = 0
    now = datetime.datetime.now()
    for e in entries(where):
        if prefix and not e["hash"].startswith(prefix):
            continue
        if older_than_days is not None and e["finished"]:
            if (now - datetime.datetime.fromisoformat(e["finished"])).total_seconds() < 86400 * older_than_days:
                continue
        shutil.rmtree(e["path"], ignore_errors=True)
        n += 1
    if os.path.isdir(r) and prefix is None:                 # leftovers of writers that died (a day old at least:
        for x in os.listdir(r):                              # a running task may be writing a .tmp folder now)
            p = os.path.join(r, x)
            if os.path.isdir(p) and not os.path.isfile(os.path.join(p, DONE)):
                if now.timestamp() - os.path.getmtime(p) > 86400 * max(older_than_days or 1, 1):
                    shutil.rmtree(p, ignore_errors=True)
    return n


def human(n):
    for u in ("B", "kB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def cli(action="ls", where=None, older_than_days=None, prefix=None, log=print):
    """qkt cache ls | clear."""
    if action in (None, "ls", "list"):
        es = entries(where)
        log(f"cache {root(where)}: {len(es)} entries, {human(sum(e['size'] for e in es))}")
        for e in es:
            log(f"  {e['hash'][:16]}  {e['finished'] or '?':19s}  {human(e['size']):>8s}  "
                f"{(e['seconds'] or 0):8.1f} s  {e['label'] or ''}")
        return 0
    if action == "clear":
        n = clear(where, older_than_days, prefix)
        log(f"cache {root(where)}: {n} entries removed")
        return 0
    raise ValueError(f"qkt cache: 'ls' or 'clear' (got {action!r})")
