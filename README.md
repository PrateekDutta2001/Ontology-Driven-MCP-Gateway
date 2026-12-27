# OntoGate prototype and experiments

AI agents now reach company databases through the Model Context Protocol (MCP), and many of the servers they meet simply hand over a schema and a run_sql tool. The agent must then guess what the business means by “active customer”, which join is approved and which column is the current one. When it guesses wrong the query still runs, so nobody notices. I present ONTOGATE, a gateway that sits between agents and the warehouse and uses one ontology for three jobs: it asks when a term is undefined or has several definitions, it routes each request to the cheapest tier that can answer it, and it proves every query against access, join, grain and formula rules before the warehouse sees it. Clarification uses the multi round-trip mechanism of the 2026-07-28 MCP revision, so the server stays stateless. We built a prototype and tested its model-free parts on a synthetic warehouse of 300 tables. Under new wording and new business domains, a text-only router answered 65.5% of ambiguous questions it should have queried; the ontology-based router answered 15.1%. Join-path context held every needed table for 96.0% of questions using about 168 tokens, against 15,842 for the whole schema. Of 2,004 injected faults that ran cleanly and returned a wrong result, a dry run caught none and the full gates caught 94.9%. We also show that a careless dry run can itself execute an attacker’s second statement. Code, data generator and results are released with the paper

Get Research Paper: https://doi.org/10.5281/zenodo.25686380

    pip install sqlglot networkx duckdb scikit-learn scipy mcp
    python study.py        # context, routing, fault injection, latency (about 2-4 minutes)
    python mcp_study.py    # MCP server exercised by a real client

- `world.py`: synthetic warehouse, ontology and questions
- `gateway.py`: linking, routing signals, context packet, gates
- `mcp_server.py`: the three-tool MCP server, and a raw SQL server for comparison
- `*_results.json`: the raw results reported in the paper

No language model and no real company data are used. This is research code, not a finished security control.
