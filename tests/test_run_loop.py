import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from autoNeuro.run_loop import main


def test_run_loop_integration():
    hist = main()
    assert len(hist) >= 5
    assert all(h in [-1.0, -0.5, 0.0, 0.5, 1.0] for h in hist)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo_output")
    assert any(f.startswith("decision_block") for f in os.listdir(out))
