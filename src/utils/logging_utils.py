"""
Logging Utilities

Utilities for logging training progress and metrics.
"""

import logging
import os
from typing import Dict, Any, Optional
from datetime import datetime
import json


def setup_logger(
    name: str = "tunix_training",
    log_dir: str = "outputs/logs",
    level: int = logging.INFO
) -> logging.Logger:
    """Set up a logger with file and console handlers.
    
    Args:
        name: Logger name
        log_dir: Directory to save log files
        level: Logging level
        
    Returns:
        Configured logger
    """
    # Create log directory
    os.makedirs(log_dir, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    simple_formatter = logging.Formatter('%(levelname)s: %(message)s')
    
    # File handler
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_handler.setFormatter(detailed_formatter)
    logger.addHandler(file_handler)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)
    
    logger.info(f"Logger initialized. Logging to {log_file}")
    
    return logger


def log_metrics(
    metrics: Dict[str, Any],
    step: int,
    logger: Optional[logging.Logger] = None,
    log_file: Optional[str] = None
) -> None:
    """Log metrics to logger and/or file.
    
    Args:
        metrics: Dictionary of metrics to log
        step: Training step number
        logger: Optional logger instance
        log_file: Optional path to metrics file (JSONL format)
    """
    # Format metrics for logging
    metrics_str = ", ".join([f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" 
                             for k, v in metrics.items()])
    
    # Log to logger
    if logger:
        logger.info(f"Step {step}: {metrics_str}")
    
    # Log to file
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        log_entry = {
            "step": step,
            "timestamp": datetime.now().isoformat(),
            **metrics
        }
        
        with open(log_file, "a") as f:
            f.write(json.dumps(log_entry) + "\n")


class MetricsTracker:
    """Track and aggregate metrics during training."""
    
    def __init__(self, log_dir: str = "outputs/logs"):
        """Initialize metrics tracker.
        
        Args:
            log_dir: Directory to save metrics
        """
        self.log_dir = log_dir
        self.metrics_file = os.path.join(log_dir, "metrics.jsonl")
        self.history = []
        
        os.makedirs(log_dir, exist_ok=True)
    
    def log(self, step: int, metrics: Dict[str, Any]) -> None:
        """Log metrics for a step.
        
        Args:
            step: Training step
            metrics: Metrics dictionary
        """
        entry = {
            "step": step,
            "timestamp": datetime.now().isoformat(),
            **metrics
        }
        
        self.history.append(entry)
        
        # Write to file
        with open(self.metrics_file, "a") as f:
            f.write(json.dumps(entry) + "\n")
    
    def get_history(self, metric_name: Optional[str] = None):
        """Get metric history.
        
        Args:
            metric_name: Optional specific metric to retrieve
            
        Returns:
            List of metric values or full history
        """
        if metric_name:
            return [entry.get(metric_name) for entry in self.history 
                   if metric_name in entry]
        return self.history
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics of all metrics.
        
        Returns:
            Dictionary of summary statistics
        """
        if not self.history:
            return {}
        
        # Collect all metric names
        metric_names = set()
        for entry in self.history:
            metric_names.update(k for k in entry.keys() 
                              if k not in ['step', 'timestamp'])
        
        # Compute statistics
        summary = {}
        for metric in metric_names:
            values = [entry[metric] for entry in self.history if metric in entry]
            if values and isinstance(values[0], (int, float)):
                summary[metric] = {
                    'mean': sum(values) / len(values),
                    'min': min(values),
                    'max': max(values),
                    'last': values[-1],
                }
        
        return summary


# Example usage
if __name__ == "__main__":
    # Setup logger
    logger = setup_logger("test_logger")
    
    # Log some messages
    logger.info("Training started")
    logger.warning("This is a warning")
    
    # Log metrics
    metrics = {
        "loss": 0.5,
        "reward": 0.8,
        "format_compliance": 0.95
    }
    log_metrics(metrics, step=100, logger=logger)
    
    # Use metrics tracker
    tracker = MetricsTracker()
    for step in range(10):
        tracker.log(step, {"loss": 1.0 / (step + 1), "reward": step * 0.1})
    
    print("\nMetrics Summary:")
    print(tracker.get_summary())
