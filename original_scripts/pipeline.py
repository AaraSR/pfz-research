import subprocess
import sys
import time

# ── Helper ────────────────────────────────────────────────────
def run(script):
    print(f"\n{'='*50}")
    print(f"  RUNNING: {script}")
    print(f"{'='*50}")
    start = time.time()

    result = subprocess.run(
        [sys.executable, script],
        capture_output=False   # prints output live to terminal
    )

    elapsed = round(time.time() - start, 1)

    if result.returncode != 0:
        print(f"\n❌  {script} FAILED after {elapsed}s — pipeline stopped.")
        sys.exit(1)

    print(f"\n✅  {script} completed in {elapsed}s")

# ── Pipeline ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀  Starting PFZ preprocessing pipeline...")
    total = time.time()

    run("config.py")
    # run("download_data.py")       #
    run("preprocess.py")
    run("prepare_sequences.py")

    print(f"\n{'='*50}")
    print(f"  PIPELINE COMPLETE in {round(time.time()-total, 1)}s")
    print(f"  Next step → open Jupyter and run notebooks 01 to 04")
    print(f"{'='*50}\n")