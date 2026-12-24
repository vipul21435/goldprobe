"""Allow ``python -m goldprobe``."""

import sys

from .cli import main

sys.exit(main())
