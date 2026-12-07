"""DEV shadow replay of the frozen worker with only its detector replaced."""

from dualstar.f0_exact import detect_frame
import v4_f0_track_worker as frontend
import v4_1_full_dev_worker as original


if __name__ == '__main__':
    # Process-local injection is confined to this DEV equivalence harness;
    # the frozen production and prior DEV entry points are not modified.
    frontend.detect_frame = detect_frame
    original.main()
