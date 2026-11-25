"""Shim for the 3 rospy calls left in vendored mpl (env_base / graph_search / map_util): a wall clock only."""
import time as _t


class _Dur(float):
    def to_sec(self):
        return float(self)


class Time:
    def __init__(self, t):
        self.t = t

    @staticmethod
    def now():
        return Time(_t.perf_counter())

    def __sub__(self, o):
        return _Dur(self.t - o.t)

    def to_sec(self):
        return self.t


def loginfo(*a, **k):
    pass


logwarn = logerr = loginfo
