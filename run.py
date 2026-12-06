"""Quick-start script — run from the project root:

    python3 run.py
"""
import sys
from pathlib import Path

# Make sure the local src/ is on the path (no pip install needed)
sys.path.insert(0, str(Path(__file__).parent / "src"))

from lorenz.animate import render_animation

output = Path("output.gif")
print("Generating animation, please wait...")
render_animation(output, fps=15, steps_per_frame=25)
print(f"Done! Saved to: {output.resolve()}")
