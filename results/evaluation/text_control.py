"""Table 5 adapter for the final reranker. This module makes no API calls."""
import base64


def annotated_text(blocks):
    lines = []
    for block in blocks:
        lines.extend(["", block["title"]])
        for row in block["rows"]:
            if row.get("gap"):
                lines.append(row["text"])
                continue
            kind = row.get("kind")
            if kind == "anchor":
                mark = "ANCHOR"
            elif kind in {"dependency", "signature"}:
                mark = "CONTEXT"
            else:
                mark = "PLAIN"
            lines.append(f"{row['line']:5} [{mark}] {row['text']}")
    return "\n".join(lines) + "\n"


def request(system, prompt, blocks, graph_png, *, java=False):
    """Build chat.completions.create arguments from the image condition's inputs."""
    system = system.replace("Yellow and blue highlighting locate source evidence.",
                            "[ANCHOR] and [CONTEXT] mark source evidence. [PLAIN] marks other displayed lines.")
    system = system.replace("centrality, color,", "centrality, line annotations,")
    if java:
        prompt = prompt.replace("CODE-IMAGE AND RELATION-GRAPH", "CODE-TEXT AND RELATION-GRAPH", 1)
        prompt = prompt.replace("source-context images and the nodes", "source excerpts and the nodes", 1)
        prompt = prompt.replace("in the cards, images, or relation list.",
                                "in the cards, source excerpts, graph, or relation list.", 1)
    else:
        prompt = prompt.replace("attached source panels and relation graph",
                                "annotated source excerpts and attached relation graph", 1)
        prompt = prompt.replace("across the source panels, graph", "across the source excerpts, graph", 1)
    graph_url = "data:image/png;base64," + base64.b64encode(graph_png).decode("ascii")
    content = [{"type": "text", "text": prompt},
               {"type": "image_url", "image_url": {"url": graph_url, "detail": "high"}},
               {"type": "text", "text": annotated_text(blocks)}]
    options = {"enable_thinking": False}
    if java:
        options["thinking_budget"] = 0
    return dict(model="qwen3.8-flash", temperature=0, max_completion_tokens=1024 if java else 1280,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
                response_format={"type": "json_object"}, extra_body=options,
                stream=True, stream_options={"include_usage": True})
