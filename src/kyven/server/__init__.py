"""Authenticated local Kyven inference server."""

__all__ = ["KyvenServer", "ServerConfig"]


def __getattr__(name: str) -> type:
    # Importing server.bootstrap must work before NumPy or another native library loads.
    if name in __all__:
        from kyven.server.app import KyvenServer, ServerConfig

        return {"KyvenServer": KyvenServer, "ServerConfig": ServerConfig}[name]
    raise AttributeError(name)
