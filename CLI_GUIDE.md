# QTroute local CLI

The CLI uses Python 3 and its standard library. Start the QTroute backend using
the setup in [README](README.md). The API and model credentials stay on the server.
The default API address is `http://127.0.0.1:18080`. For a host process running on
port 8080, pass `--url http://127.0.0.1:8080` or set `QTROUTE_URL`.

```bash
python3 qtroute_cli.py --list-datasets
python3 qtroute_cli.py --dataset mapqa --region Illinois --mode fast \
  "What amenity can be found at Auditorium Theatre?"
```

The terminal shows live execution events via SSE. Upon completion, the CLI prints
the answer and saves the full response to `query-results/<query_id>.json`.
Use `--output-dir ./runs` to choose a different directory. Use `--mode report`
for detailed output or `--answer-format ranked_pois` for ranked POI names.
See `python3 qtroute_cli.py --help` for all options.

The result JSON includes `short_term_memory` and the execution trace when running
a backend that supports these fields. To fetch the asynchronously saved notes:

```bash
python3 qtroute_cli.py --dataset mapqa --memory QUERY_ID
```

Use the dataset from the original request. If the history endpoint returns 404
immediately after an answer, retry after the background write completes. Each
question starts with its own memory.
