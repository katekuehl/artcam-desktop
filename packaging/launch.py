"""PyInstaller entry point.

PyInstaller runs its entry script as a top-level module, so the package's
__main__.py (which uses a relative import) can't be the entry point.
"""

import sys

from artcam.app import main

if __name__ == "__main__":
    sys.exit(main())
