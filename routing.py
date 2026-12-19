"""
LANDSAFE AI - Smart Route Recommendation using Dijkstra's Algorithm
Finds the lowest-cost path between corridor nodes while excluding closed roads.
Edge cost = distance_km * (1 + risk_weight * ai_risk_score)
"""
import heapq
import os
import pandas as pd


def load_graph(csv_path="data/road_network_segments.csv"):
    if not os.path.isabs(csv_path):
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), csv_path)
    df = pd.read_csv(csv_path)
    graph = {}
    for _, row in df.iterrows():
        u = row["from_node"]
        v = row["to_node"]
        edge = {
            "to": v,
            "segment_id": row["segment_id"],
            "highway_code": row["highway_code"],
            "distance_km": float(row["distance_km"]),
            "est_travel_min": float(row["est_travel_min"]),
            "ai_risk_score": float(row["ai_risk_score"]),
            "status": row["status"],
            "risk_category": row["risk_category"],
        }
        rev_edge = dict(edge, to=u)
        graph.setdefault(u, []).append(edge)
        graph.setdefault(v, []).append(rev_edge)
    return graph


def dijkstra_smart_route(graph, start, end, risk_weight=3.0, closed_nodes=None):
    if not isinstance(risk_weight, (int, float)) or not 0 <= risk_weight <= 20:
        raise ValueError("risk_weight must be between 0 and 20")
    closed_nodes = set(closed_nodes or [])
    if start in closed_nodes or end in closed_nodes:
        return None

    pq = [(0.0, 0.0, 0.0, 0.0, start, [start], [])]
    visited = set()

    while pq:
        cost, dist, mins, risk_sum, node, path, segs = heapq.heappop(pq)
        if node in visited:
            continue
        visited.add(node)

        if node == end:
            avg_risk = (risk_sum / dist) if dist > 0 else 0.0
            return {
                "path": path,
                "segments": segs,
                "total_distance_km": round(dist, 2),
                "total_time_min": round(mins, 1),
                "weighted_cost": round(cost, 2),
                "avg_ai_risk": round(avg_risk, 3),
            }

        for edge in graph.get(node, []):
            nxt = edge["to"]
            if nxt in visited or nxt in closed_nodes or edge["status"].lower() == "closed":
                continue
            edge_cost = edge["distance_km"] * (1.0 + risk_weight * edge["ai_risk_score"])
            heapq.heappush(
                pq,
                (
                    cost + edge_cost,
                    dist + edge["distance_km"],
                    mins + edge["est_travel_min"],
                    risk_sum + (edge["ai_risk_score"] * edge["distance_km"]),
                    nxt,
                    path + [nxt],
                    segs + [edge["segment_id"]],
                ),
            )
    return None


if __name__ == "__main__":
    g = load_graph()
    start_node = "Shillong (Polo Ground)"
    end_node = "Silchar (ISBT Approach)"

    print("1) Shortest Route (risk_weight=0):")
    print(dijkstra_smart_route(g, start_node, end_node, risk_weight=0.0))

    print("\n2) Safest Smart Route (risk_weight=3.0):")
    print(dijkstra_smart_route(g, start_node, end_node, risk_weight=3.0))

    print("\n3) Smart Route with Sonapur Slope Closed:")
    print(dijkstra_smart_route(g, start_node, end_node, risk_weight=3.0, closed_nodes=["Sonapur Slope Section"]))
