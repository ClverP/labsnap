"""允许 `python -m labsnap` 直接运行（不装包也能用）。"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
