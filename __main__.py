"""Allow ``python3 -m rm_phase4_ekf 1`` (same as ``ros2 run rm_phase4_ekf phase4 1``)."""
import sys

from .phase4 import main

sys.exit(main())
