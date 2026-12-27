# OntoGate prototype and experiments

    pip install sqlglot networkx duckdb scikit-learn scipy mcp
    python study.py        # context, routing, fault injection, latency (about 2-4 minutes)
    python mcp_study.py    # MCP server exercised by a real client

- `world.py`: synthetic warehouse, ontology and questions
- `gateway.py`: linking, routing signals, context packet, gates
- `mcp_server.py`: the three-tool MCP server, and a raw SQL server for comparison
- `*_results.json`: the raw results reported in the paper

No language model and no real company data are used. This is research code, not a finished security control.
