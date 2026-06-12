"""DataFlow Pipeline - End-to-end data analysis orchestration."""

import pandas as pd
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime

logger = logging.getLogger(__name__)


class DataPipeline:
    """Orchestrate the complete data analysis pipeline."""

    def __init__(self, name: str = "DataPipeline"):
        self.name = name
        self.data: Optional[pd.DataFrame] = None
        self.steps: List[Dict[str, Any]] = []
        self.results: Dict[str, Any] = {}
        self.start_time = None

    def add_step(self, step_name: str, description: str, func, **kwargs) -> "DataPipeline":
        """Add a pipeline step."""
        self.steps.append({
            "name": step_name,
            "description": description,
            "func": func,
            "kwargs": kwargs,
            "status": "pending",
        })
        logger.info(f"Added step: {step_name}")
        return self

    def execute(self, verbose: bool = True) -> "DataPipeline":
        """Execute all pipeline steps."""
        self.start_time = datetime.now()
        logger.info(f"Starting pipeline: {self.name}")

        if verbose:
            print(f"Running pipeline: {self.name}")
            print(f"{'=' * 50}")

        for i, step in enumerate(self.steps, 1):
            if verbose:
                print(f"[{i}/{len(self.steps)}] {step['name']}: {step['description']}")

            try:
                if step["func"].__name__ in ("collect", "get_data"):
                    result = step["func"]()
                else:
                    result = step["func"](self.data, **step["kwargs"])
                self.data = result
                step["status"] = "success"
                if verbose:
                    print(f"  -> Success: {self.data.shape}")
            except Exception as e:
                step["status"] = f"failed: {str(e)}"
                logger.error(f"Step {step['name']} failed: {e}")
                if verbose:
                    print(f"  -> Failed: {e}")
                raise

        self.results = self.generate_results()
        elapsed = (datetime.now() - self.start_time).total_seconds()
        logger.info(f"Pipeline completed in {elapsed:.2f}s")
        return self

    def generate_results(self) -> dict:
        """Generate pipeline results summary."""
        step_statuses = [s["status"] for s in self.steps]
        success_count = sum(1 for s in step_statuses if s == "success")
        return {
            "pipeline_name": self.name,
            "total_steps": len(self.steps),
            "successful_steps": success_count,
            "failed_steps": len(self.steps) - success_count,
            "final_shape": list(self.data.shape) if self.data is not None else None,
            "elapsed_seconds": (datetime.now() - self.start_time).total_seconds() if self.start_time else None,
        }

    def get_report(self) -> str:
        """Get pipeline execution report."""
        lines = [
            "=" * 50,
            f"Pipeline Report: {self.name}",
            "=" * 50,
            f"Final Data Shape: {self.data.shape if self.data is not None else 'N/A'}",
            "",
            "Steps:",
        ]
        for step in self.steps:
            lines.append(f"  - {step['name']}: {step['status']}")
        lines.append("")
        lines.append(f"Results: {self.results}")
        return "\n".join(lines)

    def export(self, filepath: str, fmt: str = "csv") -> str:
        """Export final data."""
        if self.data is None:
            raise ValueError("No data to export. Run execute() first.")
        fmt = fmt.lower()
        if fmt == "csv":
            filepath = filepath if filepath.endswith(".csv") else filepath + ".csv"
            self.data.to_csv(filepath, index=False)
        elif fmt == "parquet":
            filepath = filepath if filepath.endswith(".parquet") else filepath + ".parquet"
            self.data.to_parquet(filepath, index=False)
        elif fmt == "json":
            filepath = filepath if filepath.endswith(".json") else filepath + ".json"
            self.data.to_json(filepath, indent=2)
        logger.info(f"Exported data to {filepath}")
        return filepath
