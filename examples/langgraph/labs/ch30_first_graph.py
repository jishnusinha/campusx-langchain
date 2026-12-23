"""Chapter 30 runnable lab. From examples/langgraph: python labs/ch30_first_graph.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from course.graphs_foundations import build_invoice_graph

if __name__ == "__main__":
    one = build_invoice_graph(two_node=False)
    print(one.invoke({"unit_price": 50, "quantity": 3}))
    two = build_invoice_graph(two_node=True)
    print(two.invoke({"unit_price": 50, "quantity": 3}))
    print(two.get_graph().draw_mermaid())
