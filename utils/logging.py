"""Optional experiment logging.

The reference runs used SwanLab; anything exposing ``init``/``log`` works.
Logging is opt-in: without the package (or with ``FF_NO_LOG=1``) every call is a
no-op and training proceeds normally.
"""

import os


class _NullRun:
    def log(self, *args, **kwargs):
        pass

    def finish(self, *args, **kwargs):
        pass


def init(experiment_name, config, project="factor_forcing"):
    if os.environ.get("FF_NO_LOG") == "1":
        return _NullRun()
    try:
        import swanlab
    except Exception:
        return _NullRun()
    return swanlab.init(project=os.environ.get("FF_LOG_PROJECT", project),
                        experiment_name=experiment_name, config=config)


def video(path):
    """Uploadable video handle, or the path when the backend cannot encode."""
    try:
        import swanlab
        return swanlab.Video(str(path))
    except Exception:
        return str(path)
