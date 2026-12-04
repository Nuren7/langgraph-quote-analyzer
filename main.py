"""Run supplier quote evaluation and report workflow progress."""

import logging
import time

from src.agent import build_graph

NODE_LABELS = {
    "preprocess_and_score": "Data preprocessing and scoring",
    "analyze_terms": "Qualitative terms and risk analysis",
    "generate_report": "Executive report generation",
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logger = logging.getLogger(__name__)
    started_at = time.perf_counter()
    result: dict[str, object] = {}
    try:
        workflow = build_graph()
        print("Starting supplier quote evaluation...")
        for update in workflow.stream({}, stream_mode="updates"):
            for node_name, node_result in update.items():
                result.update(node_result)
                label = NODE_LABELS.get(node_name, node_name)
                print(f"[Done] {label}")
    finally:
        elapsed_seconds = time.perf_counter() - started_at
        logger.info("Total runtime: %.3f seconds", elapsed_seconds)

    print(f"\nRecommended supplier: {result['recommended_supplier']}")
    print(f"Report written to: {result['report_path']}")
    print(f"Total runtime: {elapsed_seconds:.3f} seconds")


if __name__ == "__main__":
    main()
