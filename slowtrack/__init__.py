"""slowtrack: multi-person tracking for robots whose perception loop runs below camera rate."""
from .margins import MarginSchedule, margin_score
from .sort import Tracker
from .tracker import NowPrediction, SlowTracker, Track

__version__ = "2.0.0"
__all__ = ["SlowTracker", "Track", "NowPrediction", "MarginSchedule", "Tracker", "margin_score"]
