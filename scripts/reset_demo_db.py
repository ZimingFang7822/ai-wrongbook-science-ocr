from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/api"))

from src.db import models  # noqa: E402,F401
from src.db.session import Base, engine  # noqa: E402


def main() -> None:
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    print("demo database reset")


if __name__ == "__main__":
    main()
