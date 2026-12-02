"""Memory caps and file-cache release that work on Linux (the analysis machine) and degrade to no-ops on Windows
(the lab PC), plus the resident memory of a process tree for the step watchdog."""
import os, sys

LINUX = sys.platform.startswith("linux")


def vsz():
    """address space this process holds, bytes (Linux; 0 elsewhere)"""
    if not LINUX: return 0
    return int(open("/proc/self/statm").read().split()[0]) * os.sysconf("SC_PAGE_SIZE")


def cap(extra):
    """Stop this process (MemoryError) when its address space grows by more than `extra` bytes from now. Linux only:
    elsewhere the step watchdog of burst.run is the only limit."""
    if not LINUX: return
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (vsz() + int(extra), resource.getrlimit(resource.RLIMIT_AS)[1]))


def peak_gb():
    """peak resident memory of this process, GB"""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError:
        try:
            import psutil
            mi = psutil.Process().memory_info()
            return getattr(mi, "peak_wset", mi.rss) / 1e9
        except Exception:
            return float("nan")


def madvise_dontneed(mm):
    """let the pages of a memory-mapped numpy array go back to the file cache (no-op where unsupported)"""
    try:
        import mmap
        mm._mmap.madvise(getattr(mmap, "MADV_DONTNEED", 4))
    except (AttributeError, ValueError, OSError):
        pass


def release(mm):
    """write a mapped array's pages back and let go of them (they are the file's, not this process's, to keep)"""
    mm.flush(); madvise_dontneed(mm)


def tree_rss_gb(pid):
    """anonymous resident memory of a process and its children, GB (pages of mapped files are the file cache's and
    are given back on demand). Falls back to plain RSS through psutil where /proc is not there."""
    tot = 0
    if LINUX:
        import subprocess
        try:
            kids = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
            for q in [str(pid)] + kids:
                for ln in open(f"/proc/{q}/status"):
                    if ln.startswith("RssAnon:"): tot += int(ln.split()[1]) * 1024
        except (OSError, ValueError):
            pass
        return tot / 1e9
    try:
        import psutil
        p = psutil.Process(pid)
        for q in [p] + p.children(recursive=True):
            try: tot += q.memory_info().rss
            except psutil.Error: pass
    except Exception:
        pass
    return tot / 1e9
