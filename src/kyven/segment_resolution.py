"""SAM 2 input sizes shared with the dependency-free Nuke adapter."""

from kyven.errors import ErrorCode, KyvenError

DEFAULT_RESOLUTION = 1024
RESOLUTIONS = (256, 512, 768, 1024, 1280, 1536, 2048)


def validate_resolution(value: int) -> None:
    if type(value) is not int or value not in RESOLUTIONS:
        raise KyvenError(
            ErrorCode.INVALID_REQUEST,
            "Segment Process Resolution must be one of " + ", ".join(map(str, RESOLUTIONS)) + ".",
        )
