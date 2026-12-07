import tyro

from ..browser import build


def main() -> None:
    tyro.cli(build)
